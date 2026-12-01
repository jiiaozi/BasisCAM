"""
BasisCAM: Signed eigen-image optimization for class-discriminative CNN explanations.

Minimal, self-contained PyTorch implementation of Algorithm 1 from:
"BasisCAM: Signed eigen-image optimization for class-discriminative CNN explanations"
(HaoJun Zhao, ZhanPeng Xiao, Kaichuan Kong, Mohd Halim Mohd Noor).

Supports:
  - BasisCAM-G  (default adaptive 8 -> 16 mode expansion with dual-sufficiency check)
  - BasisCAM-r  (full-rank eigen-image search, recommended for finer 14x14 / 28x28 layers)
  - BasisCAM-k  (fixed-rank search for any k)
  - Same-image multi-class explanation reusing one SVD spatial basis
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class EigenBasis:
    """Cached per-image spatial basis extracted from one forward pass."""
    x_raw: torch.Tensor          # [1, 3, H, W] in [0, 1]
    a_centered: torch.Tensor     # [n, C], n = h * w
    u_r: torch.Tensor            # [n, r]
    s_r: torch.Tensor            # [r]
    v_r: torch.Tensor            # [C, r]
    grid_hw: Tuple[int, int]     # (h, w)
    orig_logits: torch.Tensor    # [num_classes]
    pred_class: int


def minmax_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Differentiable min-max normalization s_eps(u) onto [0, 1]."""
    x_min = x.amin()
    x_max = x.amax()
    return (x - x_min) / (x_max - x_min + eps)


class BasisCAM:
    """
    Signed eigen-image optimization for class-discriminative CNN saliency maps.

    Args:
        model: Frozen PyTorch CNN classifier (eval mode).
        target_layer: Target nn.Module whose output activations [1, C, h, w] are decomposed.
        variant: One of {"G", "full", "fixed"}.
            - "G": adaptive BasisCAM-G (k0=8 -> k1=16 at step tg=12, lambda=0.002).
            - "full": full-rank BasisCAM-r (k=r, lambda=0.0).
            - "fixed": fixed-rank BasisCAM-k (k=k0, lambda=lambda_reg).
        k0: Initial active eigen-image rank (default: 8 for "G", or fixed k for "fixed").
        k1: Expanded rank after step-12 check for variant="G" (default: 16).
        max_iter: Iteration cap T (default: 50).
        lr: Adam learning rate eta (default: 0.1).
        gate_step: Checkpoint evaluation count t_g for variant="G" (default: 12).
        tau: Probability threshold tau for the step-12 check (default: 0.90).
        lambda_reg: Spectral penalty weight lambda (default: 0.002 for "G", 0.0 for "full").
        mean: Channel normalization mean (default: ImageNet RGB mean).
        std: Channel normalization std (default: ImageNet RGB std).
        device: Torch device (defaults to model's device).
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module,
        variant: str = "G",
        k0: int = 8,
        k1: int = 16,
        max_iter: int = 50,
        lr: float = 0.1,
        gate_step: int = 12,
        tau: float = 0.90,
        lambda_reg: Optional[float] = None,
        mean: Tuple[float, float, float] = IMAGENET_MEAN,
        std: Tuple[float, float, float] = IMAGENET_STD,
        device: Optional[torch.device] = None,
    ) -> None:
        if variant not in ("G", "full", "fixed"):
            raise ValueError(f"Unsupported variant '{variant}'. Choose from 'G', 'full', 'fixed'.")

        self.model = model.eval()
        self.target_layer = target_layer
        self.variant = variant
        self.k0 = k0
        self.k1 = k1
        self.max_iter = max_iter
        self.lr = lr
        self.gate_step = gate_step
        self.tau = tau
        self.lambda_reg = (0.0 if variant == "full" else 0.002) if lambda_reg is None else lambda_reg

        self.device = device or next(model.parameters()).device
        self.mean = torch.tensor(mean, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

        self._activations: Optional[torch.Tensor] = None
        self._hook = self.target_layer.register_forward_hook(self._save_activations)

    def _save_activations(self, _module: nn.Module, _inp, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def remove_hook(self) -> None:
        """Detach the forward hook when done."""
        if self._hook is not None:
            self._hook.remove()
            self._hook = None

    def normalize(self, x_raw: torch.Tensor) -> torch.Tensor:
        return (x_raw - self.mean) / self.std

    @torch.no_grad()
    def extract_basis(self, x_raw: torch.Tensor) -> EigenBasis:
        """
        Stage 1: Run one forward pass on x_raw in [0, 1] and compute thin SVD of centered activations.
        The returned EigenBasis can be reused across multiple target-class queries on the same image.
        """
        if x_raw.ndim == 3:
            x_raw = x_raw.unsqueeze(0)
        x_raw = x_raw.to(self.device, dtype=torch.float32).clamp(0.0, 1.0)

        logits = self.model(self.normalize(x_raw))[0]
        pred_class = int(logits.argmax().item())

        if self._activations is None:
            raise RuntimeError("Target layer hook did not capture activations.")
        act = self._activations[0]  # [C, h, w]
        c_dim, h, w = act.shape
        n = h * w

        # Reshape to [n, C] and subtract each channel's spatial mean
        a_mat = act.reshape(c_dim, n).transpose(0, 1).contiguous()  # [n, C]
        a_centered = a_mat - a_mat.mean(dim=0, keepdim=True)

        # Thin SVD of centered activations
        u_full, s_full, vh_full = torch.linalg.svd(a_centered, full_matrices=False)
        v_full = vh_full.transpose(0, 1)

        # Keep working rank r >= 1 with sigma_i > 1e-5 * (sigma_1 + 1e-12)
        thresh = 1e-5 * (s_full[0] + 1e-12)
        keep = s_full > thresh
        r = max(1, int(keep.sum().item()))

        u_r = u_full[:, :r].clone()
        s_r = s_full[:r].clone()
        v_r = v_full[:, :r].clone()

        # Deterministic sign convention: flip (u_i, v_i) whenever -min(u_i) > max(u_i)
        flip = (-u_r.amin(dim=0)) > u_r.amax(dim=0)
        if flip.any():
            u_r[:, flip] = -u_r[:, flip]
            v_r[:, flip] = -v_r[:, flip]

        return EigenBasis(
            x_raw=x_raw,
            a_centered=a_centered,
            u_r=u_r,
            s_r=s_r,
            v_r=v_r,
            grid_hw=(h, w),
            orig_logits=logits.detach(),
            pred_class=pred_class,
        )

    def _build_mask(
        self,
        basis: EigenBasis,
        alpha_parts: Tuple[torch.Tensor, ...],
        k: int,
    ) -> torch.Tensor:
        alpha = torch.cat(alpha_parts, dim=0) if len(alpha_parts) > 1 else alpha_parts[0]
        h, w = basis.grid_hw
        _, _, img_h, img_w = basis.x_raw.shape
        x_feat = (basis.a_centered @ (basis.v_r[:, :k] @ alpha)).view(1, 1, h, w)
        up = F.interpolate(x_feat, size=(img_h, img_w), mode="bilinear", align_corners=False)
        return minmax_norm(up, eps=1e-8)

    def explain_from_basis(
        self,
        basis: EigenBasis,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Stages 2 & 3: Optimize signed weights alpha on a fixed EigenBasis and return the highest-logit mask.
        """
        cls = basis.pred_class if target_class is None else int(target_class)
        z_orig = basis.orig_logits[cls].detach()
        orig_prob = float(F.softmax(basis.orig_logits, dim=0)[cls].item())

        r = int(basis.s_r.numel())
        omega = 1.0 - basis.s_r / (basis.s_r[0] + 1e-8)

        if self.variant == "full":
            k = r
            use_gate = False
        elif self.variant == "fixed":
            k = min(self.k0, r)
            use_gate = False
        else:
            k = min(self.k0, r)
            use_gate = True

        # Initialize alpha^(0) = e_1
        alpha_init = torch.zeros(k, dtype=torch.float32, device=self.device)
        alpha_init[0] = 1.0
        alpha_main = nn.Parameter(alpha_init)
        alpha_extra: Optional[nn.Parameter] = None

        optimizer = torch.optim.Adam([alpha_main], lr=self.lr)
        check_interval = max(1, self.max_iter // 10)

        l_best = float("inf")
        p_max = 0.0
        l_prev = float("inf")
        best_mask = torch.zeros(
            (1, 1, basis.x_raw.shape[2], basis.x_raw.shape[3]),
            dtype=torch.float32,
            device=self.device,
        )
        steps_run = 0

        # Freeze model parameters during search (gradients flow only to alpha)
        req_grad_state = [p.requires_grad for p in self.model.parameters()]
        for p in self.model.parameters():
            p.requires_grad_(False)

        try:
            for j in range(self.max_iter):
                steps_run = j + 1
                optimizer.zero_grad()

                parts = (alpha_main,) if alpha_extra is None else (alpha_main, alpha_extra)
                mask = self._build_mask(basis, parts, k)
                masked_input = self.normalize(basis.x_raw * mask)
                logits_j = self.model(masked_input)[0]

                l_fid = z_orig - logits_j[cls]
                p_j = float(F.softmax(logits_j.detach(), dim=0)[cls].item())
                p_max = max(p_max, p_j)

                l_fid_val = float(l_fid.item())
                if l_fid_val < l_best:
                    l_best = l_fid_val
                    best_mask = mask.detach().clone()

                if self.lambda_reg > 0.0:
                    alpha_cat = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
                    reg = self.lambda_reg * torch.sum(omega[:k] * (alpha_cat ** 2))
                    loss = l_fid + reg
                else:
                    loss = l_fid

                loss.backward()
                optimizer.step()

                # Step-12 dual-sufficiency rank expansion check (BasisCAM-G)
                k_target = min(self.k1, r)
                if use_gate and (j + 1 == self.gate_step) and (k < k_target):
                    if not (l_best <= 0.0 and p_max >= self.tau):
                        alpha_extra = nn.Parameter(
                            torch.zeros(k_target - k, dtype=torch.float32, device=self.device)
                        )
                        optimizer.add_param_group({"params": [alpha_extra], "lr": self.lr})
                        k = k_target
                        l_prev = float("inf")
                        continue

                # Periodic fidelity-loss early stopping (deferred until after t_g when gated)
                can_stop = (not use_gate) or (j + 1 > self.gate_step)
                if can_stop and (j % check_interval == 0):
                    if l_fid_val > l_prev:
                        break
                    l_prev = l_fid_val

            # Post-loop candidate evaluation on the final updated weights
            with torch.no_grad():
                parts = (alpha_main,) if alpha_extra is None else (alpha_main, alpha_extra)
                m_end = self._build_mask(basis, parts, k)
                logits_end = self.model(self.normalize(basis.x_raw * m_end))[0]
                l_end = float((z_orig - logits_end[cls]).item())
                if l_end < l_best:
                    l_best = l_end
                    best_mask = m_end.detach().clone()
        finally:
            for p, rg in zip(self.model.parameters(), req_grad_state):
                p.requires_grad_(rg)

        heatmap = best_mask[0, 0].cpu().numpy().astype(np.float32)
        info = {
            "target_class": cls,
            "orig_prob": orig_prob,
            "working_rank": r,
            "k_allocated": k,
            "steps_run": steps_run,
            "best_logit_drop": l_best,
        }
        return heatmap, info

    def __call__(
        self,
        x_raw: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Run full BasisCAM pipeline (Stage 1 -> 2 -> 3) on one RGB image tensor in [0, 1]."""
        basis = self.extract_basis(x_raw)
        return self.explain_from_basis(basis, target_class=target_class)


def overlay_heatmap(
    rgb_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a [H, W] heatmap in [0, 1] onto an [H, W, 3] RGB image in [0, 1]."""
    import matplotlib

    rgb = np.asarray(rgb_image, dtype=np.float32)
    if rgb.max() > 1.5:
        rgb = rgb / 255.0
    rgb = np.clip(rgb, 0.0, 1.0)

    sal = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
    cmap = matplotlib.colormaps["jet"]
    color_map = cmap(sal)[..., :3].astype(np.float32)
    blended = (1.0 - alpha) * rgb + alpha * color_map
    return np.clip(blended, 0.0, 1.0)

"""
BasisCAM — minimal reference implementation.

Idea
----
EigenCAM blindly takes the first principal component of the activation
tensor (class-agnostic: max-variance != class-relevant). BasisCAM instead
builds a fixed orthonormal basis from the top-k right singular vectors and
optimizes an unconstrained coefficient vector alpha in R^k so that the
resulting direction is class-aware.

Key points
----------
- SVD is computed once; the top-k basis Vk is fixed (no backward through SVD),
  so gradients flow only through alpha (a k-dim leaf) -- stable, no SVD
  numerical instability.
- alpha is unconstrained (no softmax): principal components are signed
  orthogonal directions; a non-negativity constraint would throw away half
  the solution space.
- alpha is initialized to e_1 = [1, 0, ..., 0], which recovers EigenCAM
  exactly -- a guaranteed lower bound.

This file is intentionally kept small. It is a faithful transcription of
Algorithm 1, not the full experimental code.
"""

import numpy as np
import torch
import torch.nn.functional as F


class BasisCAM:
    def __init__(self, model, target_layer, k=10, max_iter=50, lr=0.1, device=None):
        """
        model        : eval() model that takes [0, 1] images
        target_layer : the nn.Module to hook (e.g. resnet.layer4[-1])
        k            : number of principal components (basis size)
        max_iter     : Adam optimization steps
        lr           : Adam learning rate
        """
        self.model = model.eval()
        self.device = device or next(model.parameters()).device
        self.k = k
        self.max_iter = max_iter
        self.lr = lr

        self._activation = None
        target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inp, out):
        self._activation = out.detach()

    def _target_logit(self, x, label):
        return self.model(x)[:, label]

    @staticmethod
    def _normalize(sal):
        mn, mx = sal.min(), sal.max()
        return (sal - mn) / (mx - mn + 1e-8)

    @torch.no_grad()
    def _svd_basis(self, act):
        """act: (1, C, h, w) -> (centered (h*w, C), Vk (k, C))."""
        C = act.shape[1]
        A = act[0].reshape(C, -1).cpu().numpy().T        # (h*w, C)
        A = A - A.mean(axis=0, keepdims=True)            # center columns
        _, _, VT = np.linalg.svd(A, full_matrices=True)
        k = min(self.k, VT.shape[0])
        centered = torch.from_numpy(A).float().to(self.device)
        Vk = torch.from_numpy(VT[:k]).float().to(self.device)
        return centered, Vk

    def __call__(self, image, label):
        """
        image : (1, 3, H, W) in [0, 1]
        label : int, target class index
        return: saliency map (1, 1, H, W) in [0, 1]
        """
        image = image.to(self.device).detach()
        H, W = image.shape[-2:]

        # forward once to populate the activation via the hook
        self.model(image)
        act = self._activation.to(self.device)
        h, w = act.shape[-2:]

        centered, Vk = self._svd_basis(act)   # (h*w, C), (k, C)
        k = Vk.shape[0]

        # alpha = e_1  ==  EigenCAM initialization (lower-bound guarantee)
        alpha = torch.zeros(k, device=self.device, requires_grad=True)
        with torch.no_grad():
            alpha[0] = 1.0
        optimizer = torch.optim.Adam([alpha], lr=self.lr)

        f_orig = self._target_logit(image, label).detach()

        def saliency(a):
            direction = a @ Vk                # (C,) combined direction
            proj = centered @ direction       # (h*w,)
            s = proj.reshape(1, 1, h, w)
            s = F.interpolate(s, (H, W), mode="bilinear", align_corners=False)
            return self._normalize(s)         # no ReLU on the optimization mask

        for _ in range(self.max_iter):
            mask = saliency(alpha)
            masked_logit = self._target_logit(mask * image, label)
            loss = (f_orig - masked_logit).sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # final heatmap with the optimal alpha (ReLU per Algorithm 1)
        with torch.no_grad():
            proj = centered @ (alpha @ Vk)
            s = F.relu(proj.reshape(1, 1, h, w))
            s = F.interpolate(s, (H, W), mode="bilinear", align_corners=False)
            s = self._normalize(s)
        return s.detach()

"""
Minimal CLI demo to generate BasisCAM heatmaps and overlays for any input image.

Examples:
  # Default BasisCAM-G (8 -> 16) on ResNet-18 layer4
  python demo.py --image examples/sample_oystercatchers.jpg

  # Full-rank BasisCAM-r on VGG-16 conv4_3 (28x28)
  python demo.py --image examples/sample_oystercatchers.jpg --arch vgg16 --layer conv4_3 --variant full

  # Reuse one SVD basis for two class queries on the same image
  python demo.py --image examples/sample_oystercatchers.jpg --classes 627 663
"""

import argparse
from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

from basiscam import BasisCAM, overlay_heatmap


def load_model_and_layer(arch: str, layer_name: str, pretrained: bool = True) -> Tuple[nn.Module, nn.Module]:
    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights).eval()
        layers = {"layer4": model.layer4, "layer3": model.layer3}
    elif arch == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet50(weights=weights).eval()
        layers = {"layer4": model.layer4, "layer3": model.layer3}
    elif arch == "vgg16":
        weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.vgg16(weights=weights).eval()
        # Post-ReLU feature layers matching the paper
        layers = {"conv5_3": model.features[29], "conv4_3": model.features[22]}
    else:
        raise ValueError(f"Unsupported arch '{arch}'. Choose from resnet18, resnet50, vgg16.")

    if layer_name not in layers:
        raise ValueError(f"Layer '{layer_name}' not in {list(layers.keys())} for {arch}.")
    return model, layers[layer_name]


def load_rgb_tensor(image_path: Path) -> Tuple[torch.Tensor, np.ndarray]:
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),  # [3, 224, 224] in [0, 1]
    ])
    img = Image.open(image_path).convert("RGB")
    x_raw = preprocess(img)
    rgb_np = x_raw.permute(1, 2, 0).numpy()
    return x_raw, rgb_np


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate BasisCAM heatmaps.")
    parser.add_argument("--image", type=Path, default=Path("examples/sample_oystercatchers.jpg"))
    parser.add_argument("--arch", type=str, default="resnet18", choices=["resnet18", "resnet50", "vgg16"])
    parser.add_argument("--layer", type=str, default=None, help="e.g. layer4/layer3 (ResNet) or conv5_3/conv4_3 (VGG16)")
    parser.add_argument("--variant", type=str, default="G", choices=["G", "full", "fixed"])
    parser.add_argument("--k0", type=int, default=8)
    parser.add_argument("--k1", type=int, default=16)
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--classes", type=int, nargs="*", default=None, help="Target class ID(s); defaults to top-1.")
    parser.add_argument("--output", type=Path, default=Path("output_basiscam.png"))
    parser.add_argument("--no-pretrained", action="store_true", help="Use random weights (for offline smoke testing).")
    args = parser.parse_args()

    default_layer = "conv5_3" if args.arch == "vgg16" else "layer4"
    layer_name = args.layer or default_layer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, target_layer = load_model_and_layer(args.arch, layer_name, pretrained=not args.no_pretrained)
    model = model.to(device)

    x_raw, rgb_np = load_rgb_tensor(args.image)
    cam = BasisCAM(
        model=model,
        target_layer=target_layer,
        variant=args.variant,
        k0=args.k0,
        k1=args.k1,
        max_iter=args.max_iter,
        device=device,
    )

    # Extract the spatial basis once and reuse it for all queried classes
    basis = cam.extract_basis(x_raw)
    query_classes = args.classes if args.classes else [basis.pred_class]

    results = []
    for cls in query_classes:
        heatmap, info = cam.explain_from_basis(basis, target_class=cls)
        results.append((cls, heatmap, info))
        print(
            f"[BasisCAM-{args.variant}] class={cls} | orig_prob={info['orig_prob']:.3f} | "
            f"k={info['k_allocated']}/{info['working_rank']} | steps={info['steps_run']} | "
            f"best_logit_drop={info['best_logit_drop']:.3f}"
        )

    cam.remove_hook()

    # Save side-by-side visualization
    n_cols = 1 + len(results)
    fig, axes = plt.subplots(1, n_cols, figsize=(3.6 * n_cols, 3.6))
    if n_cols == 1:
        axes = [axes]
    axes[0].imshow(rgb_np)
    axes[0].set_title("Input")
    axes[0].axis("off")

    for ax, (cls, heatmap, info) in zip(axes[1:], results):
        ax.imshow(overlay_heatmap(rgb_np, heatmap, alpha=0.45))
        ax.set_title(f"Class {cls} (k={info['k_allocated']}, p={info['orig_prob']:.2f})")
        ax.axis("off")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved heatmap figure to: {args.output}")


if __name__ == "__main__":
    main()

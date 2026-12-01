# BasisCAM

Official PyTorch implementation of **BasisCAM: Signed eigen-image optimization for class-discriminative CNN explanations**.

BasisCAM extracts orthogonal spatial patterns (eigen-images) from centered convolutional feature maps via thin SVD and optimizes unconstrained signed weights to preserve the frozen CNN's target-class score under soft-mask occlusion. Switching the queried class on the same image reuses the fixed spatial basis and re-optimizes only the scalar weights.

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

Generate a saliency overlay with default **BasisCAM-G** ($8 \to 16$ adaptive rank) on ResNet-18 `layer4`:

```bash
python demo.py --image examples/sample_oystercatchers.jpg
```

Run full-rank **BasisCAM-$r$** on a finer convolutional grid (e.g., VGG-16 `conv4_3`, $28 \times 28$):

```bash
python demo.py --image examples/sample_oystercatchers.jpg --arch vgg16 --layer conv4_3 --variant full
```

Explain multiple classes on the same image while reusing one SVD spatial basis:

```bash
python demo.py --image examples/sample_oystercatchers.jpg --classes 143 139
```

## Python API

```python
import torch
from torchvision import models
from basiscam import BasisCAM

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).eval()
cam = BasisCAM(model=model, target_layer=model.layer4, variant="G")  # or variant="full"

# x_raw: [1, 3, 224, 224] RGB tensor in [0, 1]
basis = cam.extract_basis(x_raw)
heatmap_c1, info1 = cam.explain_from_basis(basis, target_class=basis.pred_class)
heatmap_c2, info2 = cam.explain_from_basis(basis, target_class=663)  # reuses the same basis
cam.remove_hook()
```

## Files

- `basiscam.py` — Self-contained implementation of Algorithm 1 (`BasisCAM-G`, `BasisCAM-r`, fixed-rank `BasisCAM-k`, and multi-class basis reuse).
- `demo.py` — Minimal command-line script to generate and save saliency overlays.
- `examples/sample_oystercatchers.jpg` — Sample image for quick verification.

## Citation

```bibtex
@article{zhao2026basiscam,
  title   = {BasisCAM: Signed eigen-image optimization for class-discriminative CNN explanations},
  author  = {Zhao, HaoJun and Xiao, ZhanPeng and Kong, Kaichuan and Noor, Mohd Halim Mohd},
  journal = {Expert Systems with Applications},
  year    = {2026}
}
```

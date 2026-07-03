# BasisCAM

A minimal, class-aware CAM that optimizes a coefficient vector in a fixed
SVD basis of the activation tensor.

## Idea

EigenCAM takes the first principal component of the last-layer activations.
That direction has maximum variance, but maximum variance is not the same as
class relevance. **BasisCAM** keeps the top-*k* right singular vectors as a
fixed orthonormal basis and optimizes an unconstrained coefficient vector
**α** ∈ ℝᵏ so the resulting direction is class-aware.

## Algorithm

1. Forward once, grab the activation `A ∈ ℝ^{C×h×w}` at the target layer.
2. Center and run SVD **once**; keep the top-*k* right singular vectors `Vₖ`
   as a fixed basis (no gradient flows through the SVD).
3. Optimize **α** with Adam so the masked image keeps the target-class logit.
   Initialize **α = e₁**, which recovers EigenCAM exactly (a lower bound).
4. Output the heatmap from the optimal **α*** (ReLU + min–max normalize).

Only **α** (a *k*-dim vector, `k ≈ 10`) is optimized — roughly 50× smaller
than optimizing in the full channel space.

## Usage

```python
from basiscam import BasisCAM

cam = BasisCAM(model, target_layer=model.layer4[-1], k=10)
saliency = cam(image, label)   # image: (1,3,H,W) in [0,1]; returns (1,1,H,W)
```

The model is expected to take images in `[0, 1]`; put any dataset
normalization (e.g. ImageNet mean/std) inside the model. See `demo.py`.

## Requirements

```
pip install -r requirements.txt
```

## Notes

This is a compact reference implementation of the core algorithm, meant to be
easy to read and reproduce. It does not include the full experimental
pipeline (baselines, metrics, ablations).

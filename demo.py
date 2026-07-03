"""Minimal BasisCAM demo on a torchvision ResNet-18."""

import torch
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image

from basiscam import BasisCAM

device = "cuda" if torch.cuda.is_available() else "cpu"

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).to(device)

# BasisCAM expects images in [0, 1]; do ImageNet normalization inside the model.
normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
model_with_norm = torch.nn.Sequential(normalize, model).eval().to(device)

cam = BasisCAM(model_with_norm, target_layer=model.layer4[-1], device=device)

# load an image, resize to 224x224, scale to [0, 1]
img = Image.open("example.jpg").convert("RGB")
x = T.Compose([T.Resize((224, 224)), T.ToTensor()])(img).unsqueeze(0).to(device)

label = model_with_norm(x).argmax(dim=1).item()   # predicted class
saliency = cam(x, label)                            # (1, 1, 224, 224) in [0, 1]

print("saliency shape:", saliency.shape, "range:",
      float(saliency.min()), "to", float(saliency.max()))

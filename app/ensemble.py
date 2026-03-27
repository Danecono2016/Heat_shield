from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import torch
from torchvision import transforms

from data import CIFAR10_MEAN, CIFAR10_STD
from models import build_resnet101_cbam_fca, build_vit_sinusoidal


def load_model(model_path: Path, builder, num_classes: int, device: torch.device) -> torch.nn.Module:
    model = builder(num_classes=num_classes).to(device)
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ensemble inference for heat-shield Pass/Fail.")
    parser.add_argument("--resnet-ckpt", type=Path, required=True)
    parser.add_argument("--vit-ckpt", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--resnet-weight", type=float, default=1.2)
    parser.add_argument("--vit-weight", type=float, default=0.9)
    parser.add_argument("--classes", nargs="+", default=["fail", "pass"], help="Ordered class names")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(args.classes)

    resnet = load_model(args.resnet_ckpt, lambda nc: build_resnet101_cbam_fca(num_classes=nc), num_classes, device)
    vit = load_model(
        args.vit_ckpt,
        lambda nc: build_vit_sinusoidal(image_size=224, patch_size=16, num_classes=nc),
        num_classes,
        device,
    )

    preprocess = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    from PIL import Image

    img = Image.open(args.image).convert("RGB")
    tensor = preprocess(img).unsqueeze(0).to(device)

    with torch.no_grad():
        resnet_logits = resnet(tensor) * args.resnet_weight
        vit_logits = vit(tensor) * args.vit_weight
        logits = resnet_logits + vit_logits
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        pred_name = args.classes[pred_idx]

    print(f"Prediction: {pred_name}  probs={probs.cpu().numpy()}")


if __name__ == "__main__":
    main()

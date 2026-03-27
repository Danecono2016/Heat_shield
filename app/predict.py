from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from data import CIFAR10_MEAN, CIFAR10_STD
from train import select_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict classes for local images.")
    parser.add_argument(
        "--model",
        choices=["resnet", "vit", "resnet101_cbam_fca", "vit_sinusoidal", "resnet_vit_hybrid"],
        required=True,
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, default=Path("images"))
    parser.add_argument("--classes", nargs="+", required=True, help="Class names in order of model outputs")
    parser.add_argument("--image-size", type=int, default=224)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = select_model(args.model, num_classes=len(args.classes), image_size=args.image_size).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.eval()

    transform = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    for image_path in sorted(args.image_dir.iterdir()):
        if image_path.is_dir():
            continue

        try:
            image = Image.open(image_path).convert("RGB")
            tensor = transform(image).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(tensor)
                prediction = logits.argmax(dim=1).item()
            print(f"{image_path.name} -> {args.classes[prediction]}")
        except Exception as exc:
            print(f"Skipping {image_path.name}: {exc}")


if __name__ == "__main__":
    main()

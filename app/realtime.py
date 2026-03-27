from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import cv2
import torch
from torchvision import transforms

from data import CIFAR10_MEAN, CIFAR10_STD
from models import build_resnet101_cbam_fca, build_vit_sinusoidal


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time ensemble inference (USB camera → Pass/Fail).")
    parser.add_argument("--resnet-ckpt", type=Path, required=True)
    parser.add_argument("--vit-ckpt", type=Path, required=True)
    parser.add_argument("--resnet-weight", type=float, default=1.2)
    parser.add_argument("--vit-weight", type=float, default=0.9)
    parser.add_argument("--classes", nargs="+", default=["fail", "pass"])
    parser.add_argument("--camera", type=int, default=0)
    return parser.parse_args()


def load_model(path: Path, builder: Callable[[int], torch.nn.Module], num_classes: int, device: torch.device) -> torch.nn.Module:
    model = builder(num_classes).to(device)
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = len(args.classes)

    resnet = load_model(args.resnet_ckpt, build_resnet101_cbam_fca, num_classes, device)
    vit = load_model(
        args.vit_ckpt,
        lambda nc: build_vit_sinusoidal(image_size=224, patch_size=16, num_classes=nc),
        num_classes,
        device,
    )

    preprocess = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Resize((224, 224)),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = preprocess(rgb).unsqueeze(0).to(device)

        with torch.no_grad():
            resnet_logits = resnet(tensor) * args.resnet_weight
            vit_logits = vit(tensor) * args.vit_weight
            logits = resnet_logits + vit_logits
            probs = torch.softmax(logits, dim=1)[0]
            pred_idx = int(torch.argmax(probs).item())
            pred_name = args.classes[pred_idx]
            conf = float(probs[pred_idx])

        # Overlay
        cv2.putText(frame, f"{pred_name} ({conf:.2f})", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        cv2.imshow("Heat Shield QA", frame)

        # TODO: integrate PLC/ERP hooks here

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

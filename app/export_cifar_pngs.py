from __future__ import annotations

import argparse
from pathlib import Path

from torchvision import datasets, transforms


def export_split(root: Path, split: str, out_dir: Path) -> None:
    dataset = datasets.CIFAR10(
        root=root,
        train=(split == "train"),
        download=False,
        transform=transforms.ToTensor(),
    )

    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, (tensor, label) in enumerate(dataset):
        # tensor is CxHxW in [0,1]; convert to PIL for saving
        img = transforms.ToPILImage()(tensor)
        filename = f"{split}_{idx:05d}_{dataset.classes[label]}.png"
        img.save(out_dir / filename)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export CIFAR-10 batches to individual PNG files.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/cifar10_png"))
    args = parser.parse_args()

    export_split(args.data_dir, "train", args.out_dir / "train")
    export_split(args.data_dir, "test", args.out_dir / "test")

    print(f"Saved PNGs under {args.out_dir}")


if __name__ == "__main__":
    main()

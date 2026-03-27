from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Tuple
import csv

import torch
from torch import nn
from torch.optim import lr_scheduler

from data import create_dataloaders
from models import (
    CIFARResNet,
    VisionTransformer,
    ResNet101CBAMFCA,
    VisionTransformerSinusoidal,
    ResNetViTHybrid,
    build_resnet101_cbam_fca,
    build_vit_sinusoidal,
    build_resnet_vit_hybrid,
)
from trainer import run_epoch, save_checkpoint


def build_model(name: str) -> nn.Module:
    raise ValueError(f"Unsupported model factory for {name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ResNet or ViT on CIFAR-10.")
    parser.add_argument(
        "--model",
        choices=["resnet", "vit", "resnet101_cbam_fca", "vit_sinusoidal", "resnet_vit_hybrid"],
        required=True,
    )
    parser.add_argument("--dataset", choices=["cifar10", "cifar100", "custom"], default="cifar10")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--save-dir", type=str, default="models")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--load-checkpoint", type=str, default=None, help="Path to checkpoint to resume/fine-tune")
    parser.add_argument("--log-csv", type=str, default=None, help="Optional path to write training log CSV")
    return parser.parse_args()


def select_model(name: str, num_classes: int, image_size: int) -> nn.Module:
    if name == "resnet":
        return CIFARResNet(num_classes=num_classes)
    if name == "vit":
        return VisionTransformer(num_classes=num_classes)
    if name == "resnet101_cbam_fca":
        return build_resnet101_cbam_fca(num_classes=num_classes)
    if name == "vit_sinusoidal":
        patch = 16 if image_size >= 64 else 4
        return build_vit_sinusoidal(
            image_size=image_size,
            patch_size=patch,
            num_classes=num_classes,
            embed_dim=384 if image_size >= 64 else 256,
            depth=8,
            num_heads=6,
        )
    if name == "resnet_vit_hybrid":
        return build_resnet_vit_hybrid(num_classes=num_classes, image_size=image_size)
    raise ValueError(f"Unsupported model: {name}")


def build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int) -> lr_scheduler._LRScheduler | None:
    if warmup_steps <= 0:
        return None

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_scheduler.LambdaLR(optimizer, lr_lambda)


def maybe_load_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, path: str | None) -> Tuple[float, int]:
    best_acc = 0.0
    start_epoch = 0
    if path is None:
        return best_acc, start_epoch
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    best_acc = ckpt.get("best_accuracy", 0.0)
    start_epoch = ckpt.get("epoch", 0)
    return best_acc, start_epoch


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, test_loader, classes = create_dataloaders(
        dataset=args.dataset,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
    )

    num_classes = len(classes)
    model = select_model(args.model, num_classes=num_classes, image_size=args.image_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    total_steps = args.epochs * len(train_loader)
    scheduler = build_scheduler(optimizer, total_steps=total_steps, warmup_steps=args.warmup_steps)

    best_accuracy, start_epoch = maybe_load_checkpoint(model, optimizer, args.load_checkpoint)
    checkpoint_path = Path(args.save_dir) / f"{args.model}_best.pt"
    csv_writer = None
    if args.log_csv:
        log_path = Path(args.log_csv)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        csv_file = log_path.open("w", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"])

    for epoch in range(start_epoch + 1, args.epochs + 1):
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            device=device,
            optimizer=optimizer,
            scheduler=scheduler,
            max_batches=args.max_train_batches,
        )

        eval_metrics = run_epoch(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            max_batches=args.max_val_batches,
        )

        if eval_metrics.accuracy > best_accuracy:
            best_accuracy = eval_metrics.accuracy
            save_checkpoint(
                path=checkpoint_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_accuracy=best_accuracy,
            )

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_metrics.loss:.4f} train_acc={train_metrics.accuracy:.4f} | "
            f"val_loss={eval_metrics.loss:.4f} val_acc={eval_metrics.accuracy:.4f}"
        )
        if csv_writer is not None:
            current_lr = optimizer.param_groups[0]["lr"]
            csv_writer.writerow(
                [
                    epoch,
                    f"{train_metrics.loss:.6f}",
                    f"{train_metrics.accuracy:.6f}",
                    f"{eval_metrics.loss:.6f}",
                    f"{eval_metrics.accuracy:.6f}",
                    f"{current_lr:.8f}",
                ]
            )
            csv_file.flush()

    print(f"Best validation accuracy: {best_accuracy:.4f}")
    print(f"Checkpoint saved to: {checkpoint_path}")
    if csv_writer is not None:
        csv_file.close()


if __name__ == "__main__":
    main()

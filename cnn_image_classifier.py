"""
CNN Image Classifier with ResNet Architecture
Based on "Deep Residual Learning for Image Recognition" by He et al.

This module implements:
1. Basic CNN classifier
2. ResNet (18, 34, 50, 101, 152 layer variants)
3. Training and evaluation utilities
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, datasets
import numpy as np
from typing import List, Tuple, Optional, Type, Union
import os


# =============================================================================
# Basic CNN Classifier
# =============================================================================

class BasicCNN(nn.Module):
    """
    A simple CNN classifier for image classification.
    Suitable for small datasets like CIFAR-10.
    """
    
    def __init__(self, num_classes: int = 10, in_channels: int = 3):
        super(BasicCNN, self).__init__()
        
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


# =============================================================================
# ResNet Building Blocks
# =============================================================================

class BasicBlock(nn.Module):
    """
    Basic residual block for ResNet-18 and ResNet-34.
    
    Architecture:
        x -> Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN -> (+x) -> ReLU
    """
    expansion = 1
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None
    ):
        super(BasicBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.downsample = downsample
        self.stride = stride
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Shortcut connection
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity  # Residual connection: F(x) + x
        out = self.relu(out)
        
        return out


class Bottleneck(nn.Module):
    """
    Bottleneck residual block for ResNet-50, ResNet-101, and ResNet-152.
    
    Architecture:
        x -> Conv1x1 -> BN -> ReLU -> Conv3x3 -> BN -> ReLU -> Conv1x1 -> BN -> (+x) -> ReLU
    
    The 1x1 layers reduce and then restore dimensions, making the 3x3 layer
    a bottleneck with smaller input/output dimensions.
    """
    expansion = 4
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None
    ):
        super(Bottleneck, self).__init__()
        
        # 1x1 conv to reduce dimensions
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        # 3x3 conv (bottleneck layer)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # 1x1 conv to restore dimensions
        self.conv3 = nn.Conv2d(
            out_channels, out_channels * self.expansion,
            kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity  # Residual connection
        out = self.relu(out)
        
        return out


# =============================================================================
# ResNet Architecture
# =============================================================================

class ResNet(nn.Module):
    """
    ResNet architecture for image classification.
    
    Based on "Deep Residual Learning for Image Recognition" (He et al., 2015)
    
    The key insight is using shortcut connections that perform identity mapping,
    allowing gradients to flow directly through the network and enabling training
    of very deep networks (100+ layers).
    
    Args:
        block: Type of residual block (BasicBlock or Bottleneck)
        layers: Number of blocks in each of the 4 stages
        num_classes: Number of output classes
        in_channels: Number of input channels (3 for RGB images)
        zero_init_residual: If True, zero-initialize the last BN in each block
    """
    
    def __init__(
        self,
        block: Type[Union[BasicBlock, Bottleneck]],
        layers: List[int],
        num_classes: int = 1000,
        in_channels: int = 3,
        zero_init_residual: bool = False
    ):
        super(ResNet, self).__init__()
        
        self.in_planes = 64
        
        # Initial convolution layer (conv1 in the paper)
        # For ImageNet: 7x7, stride 2
        self.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=7,
            stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Residual layers (conv2_x, conv3_x, conv4_x, conv5_x in the paper)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        
        # Global average pooling and classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)
        
        # Weight initialization
        self._initialize_weights(zero_init_residual)
    
    def _make_layer(
        self,
        block: Type[Union[BasicBlock, Bottleneck]],
        planes: int,
        num_blocks: int,
        stride: int = 1
    ) -> nn.Sequential:
        """
        Create a residual layer consisting of multiple blocks.
        
        Args:
            block: Block type (BasicBlock or Bottleneck)
            planes: Number of output channels for the block
            num_blocks: Number of blocks in this layer
            stride: Stride for the first block (for downsampling)
        """
        downsample = None
        
        # Create downsample layer if needed (dimension mismatch)
        if stride != 1 or self.in_planes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_planes, planes * block.expansion,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(planes * block.expansion),
            )
        
        layers = []
        # First block may have stride > 1 and needs downsample
        layers.append(block(self.in_planes, planes, stride, downsample))
        self.in_planes = planes * block.expansion
        
        # Remaining blocks
        for _ in range(1, num_blocks):
            layers.append(block(self.in_planes, planes))
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self, zero_init_residual: bool):
        """Initialize weights using Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        
        # Zero-initialize the last BN in each residual branch
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Initial conv
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # Residual layers
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # Classifier
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x


class ResNetCIFAR(nn.Module):
    """
    ResNet variant for CIFAR-10/CIFAR-100 (32x32 images).
    
    Uses smaller initial conv (3x3 instead of 7x7) and no max pooling,
    as described in the paper for CIFAR experiments.
    """
    
    def __init__(
        self,
        block: Type[Union[BasicBlock, Bottleneck]],
        layers: List[int],
        num_classes: int = 10,
        in_channels: int = 3
    ):
        super(ResNetCIFAR, self).__init__()
        
        self.in_planes = 16
        
        # Initial conv for CIFAR: 3x3, stride 1
        self.conv1 = nn.Conv2d(
            in_channels, 16, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        
        # Residual layers for 32x32 -> 16x16 -> 8x8
        self.layer1 = self._make_layer(block, 16, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 32, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 64, layers[2], stride=2)
        
        # Classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64 * block.expansion, num_classes)
        
        # Initialize weights
        self._initialize_weights()
    
    def _make_layer(self, block, planes, num_blocks, stride):
        downsample = None
        if stride != 1 or self.in_planes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_planes, planes * block.expansion,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(planes * block.expansion),
            )
        
        layers = []
        layers.append(block(self.in_planes, planes, stride, downsample))
        self.in_planes = planes * block.expansion
        
        for _ in range(1, num_blocks):
            layers.append(block(self.in_planes, planes))
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x


# =============================================================================
# Model Factory Functions
# =============================================================================

def resnet18(num_classes: int = 1000, **kwargs) -> ResNet:
    """ResNet-18 model (2+2+2+2 = 8 blocks, 18 layers total)"""
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, **kwargs)


def resnet34(num_classes: int = 1000, **kwargs) -> ResNet:
    """ResNet-34 model (3+4+6+3 = 16 blocks, 34 layers total)"""
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes, **kwargs)


def resnet50(num_classes: int = 1000, **kwargs) -> ResNet:
    """ResNet-50 model with bottleneck blocks (3+4+6+3 blocks, 50 layers total)"""
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes=num_classes, **kwargs)


def resnet101(num_classes: int = 1000, **kwargs) -> ResNet:
    """ResNet-101 model with bottleneck blocks (3+4+23+3 blocks, 101 layers total)"""
    return ResNet(Bottleneck, [3, 4, 23, 3], num_classes=num_classes, **kwargs)


def resnet152(num_classes: int = 1000, **kwargs) -> ResNet:
    """ResNet-152 model with bottleneck blocks (3+8+36+3 blocks, 152 layers total)"""
    return ResNet(Bottleneck, [3, 8, 36, 3], num_classes=num_classes, **kwargs)


def resnet_cifar(depth: int, num_classes: int = 10, **kwargs) -> ResNetCIFAR:
    """
    Create a ResNet for CIFAR-10/100.
    
    Args:
        depth: Total number of layers (20, 32, 44, 56, 110, etc.)
               Must satisfy: depth = 6n + 2
    """
    assert (depth - 2) % 6 == 0, "Depth must be 6n + 2"
    n = (depth - 2) // 6
    return ResNetCIFAR(BasicBlock, [n, n, n], num_classes=num_classes, **kwargs)


# =============================================================================
# Training Utilities
# =============================================================================

class Trainer:
    """
    Training utility class for CNN models.
    
    Implements training loop with learning rate scheduling as described
    in the ResNet paper.
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        learning_rate: float = 0.1,
        momentum: float = 0.9,
        weight_decay: float = 0.0001
    ):
        self.model = model.to(device)
        self.device = device
        
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.SGD(
            model.parameters(),
            lr=learning_rate,
            momentum=momentum,
            weight_decay=weight_decay
        )
        
        self.train_losses = []
        self.train_accs = []
        self.val_losses = []
        self.val_accs = []
    
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100. * correct / total
        return avg_loss, accuracy
    
    @torch.no_grad()
    def evaluate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """Evaluate the model."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
        
        avg_loss = total_loss / len(val_loader)
        accuracy = 100. * correct / total
        return avg_loss, accuracy
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 100,
        lr_schedule: Optional[List[int]] = None,
        lr_decay: float = 0.1,
        save_path: Optional[str] = None
    ) -> dict:
        """
        Full training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of training epochs
            lr_schedule: Epochs at which to decay learning rate
            lr_decay: Factor by which to decay learning rate
            save_path: Path to save best model
        """
        if lr_schedule is None:
            lr_schedule = [epochs // 2, 3 * epochs // 4]
        
        best_acc = 0.0
        
        for epoch in range(epochs):
            # Adjust learning rate
            if epoch in lr_schedule:
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] *= lr_decay
                    print(f"Learning rate adjusted to {param_group['lr']}")
            
            # Train and evaluate
            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc = self.evaluate(val_loader)
            
            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)
            
            print(f"Epoch {epoch+1}/{epochs}: "
                  f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
                  f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            
            # Save best model
            if val_acc > best_acc and save_path:
                best_acc = val_acc
                torch.save(self.model.state_dict(), save_path)
                print(f"  -> Best model saved with accuracy {best_acc:.2f}%")
        
        return {
            'train_losses': self.train_losses,
            'train_accs': self.train_accs,
            'val_losses': self.val_losses,
            'val_accs': self.val_accs,
            'best_acc': best_acc
        }


# =============================================================================
# Data Loading Utilities
# =============================================================================

def get_cifar10_loaders(
    batch_size: int = 128,
    data_dir: str = './data',
    num_workers: int = 2
) -> Tuple[DataLoader, DataLoader]:
    """
    Get CIFAR-10 data loaders with standard augmentation.
    
    Training augmentation (as in ResNet paper):
    - 4 pixels padding on each side
    - Random 32x32 crop
    - Random horizontal flip
    """
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    train_dataset = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform_train
    )
    test_dataset = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform_test
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    
    return train_loader, test_loader


def get_imagenet_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Get ImageNet transforms as described in the ResNet paper.
    
    Training: Scale augmentation [256, 480], random 224x224 crop, horizontal flip
    Testing: Resize to 256, center crop 224x224
    """
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
        transforms.ToTensor(),
        normalize,
    ])
    
    transform_test = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])
    
    return transform_train, transform_test


# =============================================================================
# Model Summary Utility
# =============================================================================

def count_parameters(model: nn.Module) -> int:
    """Count the number of trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model: nn.Module, input_size: Tuple[int, ...] = (3, 224, 224)):
    """Print a summary of the model architecture."""
    print(f"\n{'='*60}")
    print(f"Model: {model.__class__.__name__}")
    print(f"{'='*60}")
    
    total_params = count_parameters(model)
    print(f"Total trainable parameters: {total_params:,}")
    print(f"Approximate size: {total_params * 4 / 1024 / 1024:.2f} MB (float32)")
    
    # Test forward pass
    device = next(model.parameters()).device
    x = torch.randn(1, *input_size).to(device)
    
    print(f"\nInput shape: {x.shape}")
    with torch.no_grad():
        output = model(x)
    print(f"Output shape: {output.shape}")
    print(f"{'='*60}\n")


# =============================================================================
# Example Usage
# =============================================================================

if __name__ == "__main__":
    print("CNN Image Classifier - ResNet Implementation")
    print("Based on 'Deep Residual Learning for Image Recognition'\n")
    
    # Check device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")
    
    # Create different models and show summaries
    print("Available models:\n")
    
    # Basic CNN
    basic_cnn = BasicCNN(num_classes=10)
    print("1. BasicCNN (for CIFAR-10):")
    model_summary(basic_cnn, input_size=(3, 32, 32))
    
    # ResNet variants for ImageNet
    print("2. ResNet-18 (for ImageNet):")
    model = resnet18(num_classes=1000)
    model_summary(model, input_size=(3, 224, 224))
    
    print("3. ResNet-34 (for ImageNet):")
    model = resnet34(num_classes=1000)
    model_summary(model, input_size=(3, 224, 224))
    
    print("4. ResNet-50 (for ImageNet):")
    model = resnet50(num_classes=1000)
    model_summary(model, input_size=(3, 224, 224))
    
    # ResNet for CIFAR
    print("5. ResNet-20 (for CIFAR-10):")
    model = resnet_cifar(depth=20, num_classes=10)
    model_summary(model, input_size=(3, 32, 32))
    
    print("6. ResNet-56 (for CIFAR-10):")
    model = resnet_cifar(depth=56, num_classes=10)
    model_summary(model, input_size=(3, 32, 32))
    
    print("7. ResNet-110 (for CIFAR-10):")
    model = resnet_cifar(depth=110, num_classes=10)
    model_summary(model, input_size=(3, 32, 32))
    
    print("\n" + "="*60)
    print("Example training code:")
    print("="*60)
    print("""
# Training a ResNet-20 on CIFAR-10:

from cnn_image_classifier import resnet_cifar, Trainer, get_cifar10_loaders

# Create model
model = resnet_cifar(depth=20, num_classes=10)

# Get data loaders
train_loader, test_loader = get_cifar10_loaders(batch_size=128)

# Create trainer and train
trainer = Trainer(model, learning_rate=0.1)
results = trainer.train(
    train_loader, test_loader,
    epochs=164,
    lr_schedule=[82, 123],  # Divide LR by 10 at epochs 82 and 123
    save_path='best_resnet20.pth'
)
""")

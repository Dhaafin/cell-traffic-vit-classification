"""
Parameter-Matched 2D-CNN Baseline (~58.3K parameters) for Native 7x24 Matrices.
Designed with a parameter budget matching DayViT (58.8K parameters) to isolate
the architectural benefit of Day-as-Token Self-Attention over local 2D spatial convolutions.
"""
import torch
import torch.nn as nn


class Compact2DCNN(nn.Module):
    """
    3-Stage 2D Convolutional Neural Network operating directly on (B, 7, 24) matrices.
    Total Parameters: 58,276 (vs DayViT: 58,804).
    """
    def __init__(self, num_classes: int = 4, dropout: float = 0.05):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)  # (B, 1, 7, 24)
        feat = self.features(x)
        return self.classifier(feat)

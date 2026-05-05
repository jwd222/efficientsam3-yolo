import torch
import torch.nn as nn


class DecoupledHead(nn.Module):
    def __init__(self, in_channels, num_classes, reg_max=16):
        super().__init__()
        hidden = max(in_channels, 256)
        self.cls_branch = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, num_classes, 1),
        )
        self.reg_branch = nn.Sequential(
            nn.Conv2d(in_channels, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 4 * reg_max, 1),
        )
        self.reg_max = reg_max

    def forward(self, x):
        return {
            "cls": self.cls_branch(x),
            "reg": self.reg_branch(x),
        }


class YOLODetectionHead(nn.Module):
    """
    3-scale anchor-free detection head.

    Per scale output:
        cls: (B, num_classes, H, W)
        reg: (B, 4 * reg_max, H, W)
    """

    def __init__(self, num_classes=10, fpn_channels=256, reg_max=16, num_scales=3):
        super().__init__()
        self.num_classes = num_classes
        self.reg_max = reg_max
        self.num_scales = num_scales
        self.heads = nn.ModuleList([
            DecoupledHead(fpn_channels, num_classes, reg_max)
            for _ in range(num_scales)
        ])

    def forward(self, fpn_features):
        predictions = []
        for head, feat in zip(self.heads, fpn_features):
            predictions.append(head(feat))
        return predictions

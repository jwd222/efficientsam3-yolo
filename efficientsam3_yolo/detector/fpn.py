import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None, groups=1):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class PANFPN(nn.Module):
    """
    PAN-FPN for multi-scale feature fusion.

    Input:  [P3(96ch), P4(192ch), P5(384ch)]
    Output: [N3(256ch), N4(256ch), N5(256ch)]

    Architecture:
    1. Lateral convs to unify channels
    2. Top-down path (P5 -> upsample + P4 -> upsample + P3)
    3. Bottom-up path (N3 -> downsample + N4 -> downsample + N5)
    """

    def __init__(self, in_channels_list=None, out_channels=256):
        super().__init__()
        if in_channels_list is None:
            in_channels_list = [96, 192, 384]

        self.lateral_convs = nn.ModuleList([
            ConvBNAct(c, out_channels, 1) for c in in_channels_list
        ])

        self.top_down_blocks = nn.ModuleList([
            ConvBNAct(out_channels, out_channels, 3) for _ in range(len(in_channels_list) - 1)
        ])

        self.downsample_convs = nn.ModuleList([
            ConvBNAct(out_channels, out_channels, 3, stride=2) for _ in range(len(in_channels_list) - 1)
        ])

        self.bottom_up_blocks = nn.ModuleList([
            ConvBNAct(out_channels, out_channels, 3) for _ in range(len(in_channels_list) - 1)
        ])

    def forward(self, features):
        """
        Args:
            features: list of 3 tensors [P3, P4, P5]
        Returns:
            list of 3 tensors [N3, N4, N5], each with out_channels channels
        """
        laterals = [conv(f) for conv, f in zip(self.lateral_convs, features)]

        top_down = [laterals[-1]]
        for i in range(len(laterals) - 2, -1, -1):
            up = F.interpolate(top_down[-1], size=laterals[i].shape[2:], mode="nearest")
            top_down.insert(0, self.top_down_blocks[len(laterals) - 2 - i](up + laterals[i]))

        bottom_up = [top_down[0]]
        for i in range(1, len(top_down)):
            down = self.downsample_convs[i - 1](bottom_up[-1])
            if down.shape[2:] != top_down[i].shape[2:]:
                down = F.adaptive_avg_pool2d(down, top_down[i].shape[2:])
            bottom_up.append(self.bottom_up_blocks[i - 1](down + top_down[i]))

        return bottom_up

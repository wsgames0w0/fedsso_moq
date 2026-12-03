"""SVHN 用標準 CIFAR 型 ResNet-20 モデル (GroupNorm 版, d = 272,474)。"""

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlockGN(nn.Module):
    """GroupNorm を用いた Basic Residual Block (バッチ統計非依存・連合学習対応)。"""

    def __init__(self, in_c: int, out_c: int, stride: int = 1, groups: int = 4):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(groups, out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups, out_c)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(groups, out_c),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet20GN(nn.Module):
    """
    He et al. (2016) の CIFAR 型標準 ResNet-20 (n=3, チャネル幅 16-32-64, d = 272,474)。
    BatchNorm を GroupNorm(4) に置換し、Non-IID 連合学習で擬似勾配整合性を維持する。
    """

    def __init__(self, in_ch: int = 3, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(4, 16)
        self.layer1 = self._make_stage(16, 16, num_blocks=3, stride=1)
        self.layer2 = self._make_stage(16, 32, num_blocks=3, stride=2)
        self.layer3 = self._make_stage(32, 64, num_blocks=3, stride=2)
        self.fc = nn.Linear(64, num_classes)

    @staticmethod
    def _make_stage(in_c: int, out_c: int, num_blocks: int, stride: int) -> nn.Sequential:
        layers = [ResBlockGN(in_c, out_c, stride=stride, groups=4)]
        for _ in range(1, num_blocks):
            layers.append(ResBlockGN(out_c, out_c, stride=1, groups=4))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.gn1(self.conv1(x)))
        h = self.layer3(self.layer2(self.layer1(h)))
        h = F.adaptive_avg_pool2d(h, 1).flatten(1)
        return self.fc(h)


def get_flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.data.view(-1) for p in model.parameters()])


def set_flat_params(model: nn.Module, flat_params: torch.Tensor) -> None:
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(flat_params[offset : offset + numel].view_as(p))
        offset += numel


def verify_model_param_count() -> Tuple[int, float]:
    m = ResNet20GN()
    d = sum(p.numel() for p in m.parameters())
    h_gb = (d * d * 4) / (1024 ** 3)
    return d, h_gb

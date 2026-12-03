"""Fashion-MNIST 用 GPU VRAM 限界規模 ResNet モデル (GroupNorm 版, d = 60,182)。"""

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


class FashionLimitResNetGN(nn.Module):
    """
    RTX 4080 (15.99 GB VRAM) のフル逆ヘッセ行列 BFGS 限界規模 (d = 56,250, H_k = 11.79 GB)
    に設定した Fashion-MNIST (1x28x28) 用 3 ステージ GroupNorm ResNet。
    """

    def __init__(self, in_ch: int = 1, c1: int = 16, c2: int = 32, c3: int = 48, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, c1, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(4, c1)
        self.layer1 = ResBlockGN(c1, c1, stride=1, groups=4)
        self.layer2 = ResBlockGN(c1, c2, stride=2, groups=4)
        self.layer3 = ResBlockGN(c2, c3, stride=2, groups=4)
        self.fc = nn.Linear(c3, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.view(-1, 1, 28, 28)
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
    m = FashionLimitResNetGN()
    d = sum(p.numel() for p in m.parameters())
    h_gb = (d * d * 4) / (1024 ** 3)
    return d, h_gb

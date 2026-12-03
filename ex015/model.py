"""CIFAR-100 用超大規模標準 ResNet-18 モデル (GroupNorm 版, d = 11,220,132)。"""

from typing import Tuple
import torch
import torch.nn as nn
import torchvision.models as tv_models


def _replace_bn_with_gn(module: nn.Module) -> None:
    """モデル内の全 BatchNorm2d を GroupNorm(8 or 4) に再帰置換する。"""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            g = 8 if child.num_features % 8 == 0 else (4 if child.num_features % 4 == 0 else 1)
            setattr(module, name, nn.GroupNorm(g, child.num_features))
        else:
            _replace_bn_with_gn(child)


class ResNet18GN(nn.Module):
    """
    torchvision 標準 ResNet-18 (d = 11,220,132) の CIFAR-100 (32x32, 100クラス) 向け適応版。
    3x3 stride=1 stem + MaxPool除去 + BatchNorm->GroupNorm 置換により高解像度特徴を保持する。
    """

    def __init__(self, num_classes: int = 100):
        super().__init__()
        backbone = tv_models.resnet18(num_classes=num_classes)
        _replace_bn_with_gn(backbone)
        backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        backbone.maxpool = nn.Identity()
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def get_flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.data.view(-1) for p in model.parameters()])


def set_flat_params(model: nn.Module, flat_params: torch.Tensor) -> None:
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(flat_params[offset : offset + numel].view_as(p))
        offset += numel


def verify_model_param_count() -> Tuple[int, float]:
    m = ResNet18GN()
    d = sum(p.numel() for p in m.parameters())
    h_tb = (d * d * 4) / (1024 ** 4)
    return d, h_tb

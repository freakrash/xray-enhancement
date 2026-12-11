"""Two restoration networks. Both are fully convolutional (any image size the
architecture's stride divides), take the degraded image (N,1,H,W) in [0,1]
and return the restored image, computed as input + learned correction.

The last convolution starts at zero, so an untrained model returns its input
unchanged: training starts from "do no harm" rather than from noise.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

ARCHITECTURES = ("dncnn", "unet")


def _zero_init(conv: nn.Conv2d) -> nn.Conv2d:
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


class DnCNN(nn.Module):
    """Plain stack of 3x3 convolutions at full resolution (after Zhang et al.
    2017, without batch norm). Small receptive field: 2*depth+1 pixels."""

    def __init__(self, depth: int, width: int):
        super().__init__()
        assert depth >= 3
        layers = [nn.Conv2d(1, width, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True)]
        self.body = nn.Sequential(*layers)
        self.out = _zero_init(nn.Conv2d(width, 1, 3, padding=1))

    def forward(self, x):
        return x + self.out(self.body(x))


def _block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(inplace=True),
                         nn.Conv2d(c_out, c_out, 3, padding=1), nn.ReLU(inplace=True))


class SmallUNet(nn.Module):
    """Two downsamplings with skip connections. Sees a much wider context than
    DnCNN for a similar cost. Height and width must be divisible by 4."""

    def __init__(self, base_width: int):
        super().__init__()
        b = base_width
        self.enc1, self.enc2, self.mid = _block(1, b), _block(b, 2 * b), _block(2 * b, 4 * b)
        self.dec2, self.dec1 = _block(4 * b + 2 * b, 2 * b), _block(2 * b + b, b)
        self.out = _zero_init(nn.Conv2d(b, 1, 1))

    def forward(self, x):
        assert x.shape[2] % 4 == 0 and x.shape[3] % 4 == 0, f"size {tuple(x.shape[2:])} not divisible by 4"
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        m = self.mid(F.avg_pool2d(e2, 2))
        d2 = self.dec2(torch.cat([F.interpolate(m, scale_factor=2, mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False), e1], dim=1))
        return x + self.out(d1)


def build_model(architecture: str, model_cfg: dict) -> nn.Module:
    if architecture == "dncnn":
        return DnCNN(model_cfg["dncnn"]["depth"], model_cfg["dncnn"]["width"])
    if architecture == "unet":
        return SmallUNet(model_cfg["unet"]["base_width"])
    raise ValueError(f"unknown architecture {architecture!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

"""Neural FDIR model tanımları (Sözleşme C, TIDL uyumlu).

Yalnızca Conv2d + BatchNorm2d + ReLU + residual Add + GlobalAveragePool kullanılır.
Tüm konvolüsyonlar stride=(1,1), kernel=(1,3), dilation=(1,1/2/4/8). Tensör düzeni (N, C, 1, T=128).
"""
import torch
import torch.nn as nn

WINDOW = 128
N_IN_A = 10           # Sözleşme B kanalları
N_IN_B = 13           # 10 kanal + [mask_acc, mask_gyro, mask_mag]
N_CLASSES = 4         # 0 Normal, 1 İvme, 2 Jiroskop, 3 Manyetometre arızası
N_OUT_B = 9           # ax, ay, az, gx, gy, gz, mx_norm, my_norm, mz_norm
DILATIONS = (1, 2, 4, 8)


def conv_bn_relu(cin, cout, dilation=1, relu=True):
    layers = [
        nn.Conv2d(cin, cout, kernel_size=(1, 3), stride=(1, 1),
                  padding=(0, dilation), dilation=(1, dilation), bias=False),
        nn.BatchNorm2d(cout),
    ]
    if relu:
        layers.append(nn.ReLU(inplace=False))
    return nn.Sequential(*layers)


class DilatedResBlock(nn.Module):
    def __init__(self, ch, dilation):
        super().__init__()
        self.c1 = conv_bn_relu(ch, ch, dilation)
        self.c2 = conv_bn_relu(ch, ch, dilation, relu=False)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x):
        return self.act(x + self.c2(self.c1(x)))   # residual Add


class Backbone(nn.Module):
    def __init__(self, cin, width=32, dilations=DILATIONS):
        super().__init__()
        self.stem = conv_bn_relu(cin, width, 1)
        self.blocks = nn.Sequential(*[DilatedResBlock(width, d) for d in dilations])

    def forward(self, x):
        return self.blocks(self.stem(x))


class ModelA(nn.Module):
    """Arıza tespiti ve izolasyonu: x_in (1,10,1,128) -> logits (1,4)."""
    def __init__(self, width=32):
        super().__init__()
        self.backbone = Backbone(N_IN_A, width)
        self.gap = nn.AdaptiveAvgPool2d(1)               # ONNX: GlobalAveragePool (düzlem 1x128)
        self.head = nn.Conv2d(width, N_CLASSES, kernel_size=1)  # Gemm yerine 1x1 Conv

    def forward(self, x):
        y = self.head(self.gap(self.backbone(x)))        # (1,4,1,1)
        return torch.flatten(y, 1)                       # (1,4), statik Flatten


class ModelB(nn.Module):
    """Maskeli sanal sensör: x_masked (1,13,1,128) -> y_recon (1,9,1,128)."""
    def __init__(self, width=32):
        super().__init__()
        self.backbone = Backbone(N_IN_B, width)
        self.head = nn.Conv2d(width, N_OUT_B, kernel_size=1)

    def forward(self, x):
        return self.head(self.backbone(x))

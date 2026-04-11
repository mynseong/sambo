import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict

class BasicUnit(nn.Module):
    def __init__(self, channels: int, dropout: float):
        super(BasicUnit, self).__init__()
        self.block = nn.Sequential(OrderedDict([
            ("0_normalization", nn.BatchNorm2d(channels)),
            ("1_activation", nn.ReLU(inplace=True)),
            ("2_convolution", nn.Conv2d(channels, channels, (3, 3), stride=1, padding=1, bias=False)),
            ("3_normalization", nn.BatchNorm2d(channels)),
            ("4_activation", nn.ReLU(inplace=True)),
            ("5_dropout", nn.Dropout(dropout, inplace=True)),
            ("6_convolution", nn.Conv2d(channels, channels, (3, 3), stride=1, padding=1, bias=False)),
        ]))

    def forward(self, x):
        return x + self.block(x)

class DownsampleUnit(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, dropout: float):
        super(DownsampleUnit, self).__init__()
        self.norm_act = nn.Sequential(OrderedDict([
            ("0_normalization", nn.BatchNorm2d(in_channels)),
            ("1_activation", nn.ReLU(inplace=True)),
        ]))
        self.block = nn.Sequential(OrderedDict([
            ("0_convolution", nn.Conv2d(in_channels, out_channels, (3, 3), stride=stride, padding=1, bias=False)),
            ("1_normalization", nn.BatchNorm2d(out_channels)),
            ("2_activation", nn.ReLU(inplace=True)),
            ("3_dropout", nn.Dropout(dropout, inplace=True)),
            ("4_convolution", nn.Conv2d(out_channels, out_channels, (3, 3), stride=1, padding=1, bias=False)),
        ]))
        self.downsample = nn.Conv2d(in_channels, out_channels, (1, 1), stride=stride, padding=0, bias=False)

    def forward(self, x):
        x = self.norm_act(x)
        return self.block(x) + self.downsample(x)

class Block(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, depth: int, dropout: float):
        super(Block, self).__init__()
        self.block = nn.Sequential(
            DownsampleUnit(in_channels, out_channels, stride, dropout),
            *(BasicUnit(out_channels, dropout) for _ in range(depth))
        )

    def forward(self, x):
        return self.block(x)

class WideResNet(nn.Module):
    def __init__(self, depth: int, width_factor: int, dropout: float, in_channels: int, num_classes: int, imagenet: bool = False, tiny_imagenet: bool = False):
        super(WideResNet, self).__init__()

        self.filters = [16, 16 * width_factor, 32 * width_factor, 64 * width_factor]
        self.block_depth = (depth - 4) // 6

        if imagenet:
            self.init_conv = nn.Sequential(
                nn.Conv2d(in_channels, self.filters[0], kernel_size=7, stride=2, padding=3, bias=False),
                nn.BatchNorm2d(self.filters[0]),
                nn.ReLU(inplace=True)
            )
            self.init_maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        elif tiny_imagenet:
            self.init_conv = nn.Conv2d(in_channels, self.filters[0], (3, 3), stride=1, padding=1, bias=False)
            self.init_maxpool = nn.Identity()
        else: 
            self.init_conv = nn.Conv2d(in_channels, self.filters[0], (3, 3), stride=1, padding=1, bias=False)
            self.init_maxpool = nn.Identity()

        self.layer1 = Block(self.filters[0], self.filters[1], 1, self.block_depth, dropout)
        self.layer2 = Block(self.filters[1], self.filters[2], 2, self.block_depth, dropout)
        self.layer3 = Block(self.filters[2], self.filters[3], 2, self.block_depth, dropout)
        
        self.bn_final = nn.BatchNorm2d(self.filters[3])
        self.relu_final = nn.ReLU(inplace=True)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(self.filters[3], num_classes)

        self._initialize()

    def _initialize(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.init_conv(x)
        x = self.init_maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.relu_final(self.bn_final(x))
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

class wrn28_2:
    base = WideResNet
    kwargs = {'depth': 28, 'width_factor': 2, 'dropout': 0.0, 'in_channels': 3}

class wrn28_10:
    base = WideResNet
    kwargs = {'depth': 28, 'width_factor': 10, 'dropout': 0.3, 'in_channels': 3}

class wrn16_8:
    base = WideResNet
    kwargs = {'depth': 16, 'width_factor': 8, 'dropout': 0.0, 'in_channels': 3}
import torch
import torch.nn as nn
import math

__all__ = ['PyramidNet', 'PyramidNet110']

def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)

class BasicBlock(nn.Module):
    outchannel_ratio = 1
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.bn1 = nn.BatchNorm2d(inplanes)
        self.conv1 = conv3x3(inplanes, planes, stride)        
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes)
        self.bn3 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        out = self.bn1(x)
        out = self.conv1(out)        
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn3(out)
       
        shortcut = self.downsample(x) if self.downsample is not None else x

        if out.size(1) != shortcut.size(1):
            padding = torch.zeros(shortcut.size(0), out.size(1) - shortcut.size(1), 
                                  shortcut.size(2), shortcut.size(3), device=shortcut.device)
            out += torch.cat((shortcut, padding), 1)
        else:
            out += shortcut 
        return out

class Bottleneck(nn.Module):
    outchannel_ratio = 4
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.bn1 = nn.BatchNorm2d(inplanes)
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.outchannel_ratio, kernel_size=1, bias=False)
        self.bn4 = nn.BatchNorm2d(planes * self.outchannel_ratio)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        out = self.bn1(x)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn3(out)
        out = self.relu(out)
        out = self.conv3(out)
        out = self.bn4(out)

        shortcut = self.downsample(x) if self.downsample is not None else x

        if out.size(1) != shortcut.size(1):
            padding = torch.zeros(shortcut.size(0), out.size(1) - shortcut.size(1), 
                                  shortcut.size(2), shortcut.size(3), device=shortcut.device)
            out += torch.cat((shortcut, padding), 1)
        else:
            out += shortcut 
        return out

class PyramidNet(nn.Module):
    def __init__(self, depth, alpha, num_classes, bottleneck=True, imagenet=False, tiny_imagenet=False):
        super(PyramidNet, self).__init__()

        self.imagenet = imagenet
        self.tiny_imagenet = tiny_imagenet
        block = Bottleneck if bottleneck else BasicBlock

        if imagenet:
            self.inplanes = 64
            n = int((depth - 2) / 9) if bottleneck else int((depth - 2) / 6)
            self.layers_cfg = [n, n, n, n]
            self.addrate = alpha / (4 * n * 1.0)
            self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
            self.bn1 = nn.BatchNorm2d(self.inplanes)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        elif tiny_imagenet:
            self.inplanes = 16
            n = int((depth - 2) / 9) if bottleneck else int((depth - 2) / 6)
            self.layers_cfg = [n, n, n, n]
            self.addrate = alpha / (4 * n * 1.0)
            self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(self.inplanes)
        else:
            self.inplanes = 16
            n = int((depth - 2) / 9) if bottleneck else int((depth - 2) / 6)
            self.layers_cfg = [n, n, n]
            self.addrate = alpha / (3 * n * 1.0)
            self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(self.inplanes)

        self.input_featuremap_dim = self.inplanes
        self.featuremap_dim = self.input_featuremap_dim

        self.layer1 = self.pyramidal_make_layer(block, self.layers_cfg[0])
        self.layer2 = self.pyramidal_make_layer(block, self.layers_cfg[1], stride=2)
        self.layer3 = self.pyramidal_make_layer(block, self.layers_cfg[2], stride=2)

        if imagenet or tiny_imagenet:
            self.layer4 = self.pyramidal_make_layer(block, self.layers_cfg[3], stride=2)

        self.final_featuremap_dim = int(round(self.featuremap_dim)) * block.outchannel_ratio
        self.bn_final = nn.BatchNorm2d(self.final_featuremap_dim)
        self.relu_final = nn.ReLU(inplace=True)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)) # Adaptive Pooling
        self.fc = nn.Linear(self.final_featuremap_dim, num_classes)

        self._initialize_weights()

    def pyramidal_make_layer(self, block, block_depth, stride=1):
        downsample = nn.AvgPool2d((2, 2), stride=(2, 2), ceil_mode=True) if stride != 1 else None
        layers = []
        self.featuremap_dim = self.featuremap_dim + self.addrate
        layers.append(block(self.input_featuremap_dim, int(round(self.featuremap_dim)), stride, downsample))
        for _ in range(1, block_depth):
            temp_featuremap_dim = self.featuremap_dim + self.addrate
            layers.append(block(int(round(self.featuremap_dim)) * block.outchannel_ratio, int(round(temp_featuremap_dim)), 1))
            self.featuremap_dim = temp_featuremap_dim
        self.input_featuremap_dim = int(round(self.featuremap_dim)) * block.outchannel_ratio
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        if self.imagenet:
            x = self.relu(x)
            x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        if self.imagenet or self.tiny_imagenet:
            x = self.layer4(x)

        x = self.bn_final(x)
        x = self.relu_final(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

class PyramidNet110:
    base = PyramidNet
    kwargs = {'depth': 110, 'alpha': 270, 'bottleneck': True}
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import torch.nn.functional as F

class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResidualBlock1D, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class ResNet1D(nn.Module):
    def __init__(self, block, layers, input_channels, num_classes=10):
        super(ResNet1D, self).__init__()
        self.in_channels = 64  # 初始通道数
        self.conv1 = nn.Conv1d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # 定义残差块层
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # 全局平均池化和全连接层
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(self.in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(block(out_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        # 输入 x 的形状: [batch, num_measurements, channels]
        # 转换为 PyTorch 的 Conv1d 输入格式: [batch, channels, num_measurements]


        # 初始卷积层
        print(f'x.shape {x.shape}')
        x = self.conv1(x)
        print(f'x.shape {x.shape}')
        x = self.bn1(x)
        x = self.relu(x)
        print(f'x.shape {x.shape}')
        x = self.maxpool(x)
        print(f'x.shape {x.shape}')
        # 残差块层
        x = self.layer1(x)
        print(f'x.shape {x.shape}')
        x = self.layer2(x)
        print(f'x.shape {x.shape}')
        x = self.layer3(x)
        print(f'x.shape {x.shape}')
        x = self.layer4(x)  # output.shape = [batch, numclass,

        print(f'x.shape {x.shape}')
        # 全局平均池化
        x = self.avgpool(x)
        print(f'x.shape {x.shape}')
        x = torch.flatten(x, 1)  # 展平为 [batch, 512]
        print(f'x.shape {x.shape}')
        # 全连接层
        x = self.fc(x)

        return x

# 示例：定义一个18层的1D ResNet
def resnet18_1d(input_channels, num_classes=10):
    return ResNet1D(ResidualBlock1D, [1, 1, 1, 1], input_channels=input_channels, num_classes=num_classes)


if __name__=="__main__":
    batch_size = 20
    in_channels = 12
    x = torch.randn(size=[batch_size,1,in_channels])
    print('-----------------test ResBlock-------------------')
    ResiBlock = ResidualBlock1D(in_channels=1,out_channels=1)
    output_y = ResiBlock(x)
    print(f'output_y.shape: {output_y.shape}')

    print('------------------test ResNet-------------------------')
    # 使用示例
    input_channels = 1  # 输入数据的通道数
    num_class = 2  # 输出通道的维度
    model = resnet18_1d(input_channels=input_channels, num_classes=num_class)
    # print(model)

    batch_size = 20
    x = torch.randn(size=[batch_size,1,100])
    y = torch.randn(size=[batch_size,1,25])

    output_y = model(x)
    print(f'output_y.shape: {output_y.shape}')
    # 假设你已经定义了一个模型
    # model = ...


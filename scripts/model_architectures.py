import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class ResNet50(nn.Module):
    def __init__(self, num_classes=100):
        super().__init__()
        # 使用torchvision的ResNet-50，不加载预训练权重
        self.model = models.resnet50(weights=None)
        
        # 修改第一层卷积以适应CIFAR-100图像（32x32）
        # 原版: kernel_size=7, stride=2, padding=3 → 修改为: kernel_size=3, stride=1, padding=1
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        
        # 移除最大池化层以保持空间分辨率
        self.model.maxpool = nn.Identity()

        # 修改全连接层，添加Dropout防止过拟合（针对CIFAR-100）
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(p=0.1),  # Dropout正则化
            nn.Linear(num_ftrs, num_classes)
        )

    def forward(self, x):
        return self.model(x)


def create_model(num_classes=100, device='cuda'):
    """创建并初始化ResNet-50模型，专门用于CIFAR-100"""
    model = ResNet50(num_classes=num_classes)
    model = model.to(device)
    return model
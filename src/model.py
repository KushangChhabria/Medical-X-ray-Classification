from typing import Optional
import torch
import torch.nn as nn
from torchvision import models

def build_model(arch: str = 'resnet50', num_classes: int = 2, pretrained: bool = True):
    arch = arch.lower()
    if arch == 'resnet50':
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        in_feats = m.fc.in_features
        m.fc = nn.Linear(in_feats, num_classes)
        return m
    elif arch == 'resnet18':
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        in_feats = m.fc.in_features
        m.fc = nn.Linear(in_feats, num_classes)
        return m
    elif arch == 'vit_b_16':
        m = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None)
        in_feats = m.heads.head.in_features
        m.heads.head = nn.Linear(in_feats, num_classes)
        return m
    else:
        raise ValueError(f'Unknown arch: {arch}')

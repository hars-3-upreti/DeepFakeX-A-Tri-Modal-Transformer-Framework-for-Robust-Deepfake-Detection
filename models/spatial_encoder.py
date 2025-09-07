import torch.nn as nn
from torchvision import models

class SpatialEncoder(nn.Module):
    def __init__(self, output_dim=512):
        super(SpatialEncoder, self).__init__()
        backbone = models.efficientnet_b0(pretrained=True)
        self.encoder = nn.Sequential(*list(backbone.features.children()))
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.project = nn.Linear(1280, output_dim)

    def forward(self, x):
        x = self.encoder(x)
        x = self.pool(x).squeeze(-1).squeeze(-1)
        return self.project(x)
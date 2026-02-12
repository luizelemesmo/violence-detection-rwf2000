"""
Modelo ResNet18 adaptado para vídeos.
Extrai features de cada frame e faz a média (late fusion).
"""

import torch
import torch.nn as nn
from torchvision import models


class ViolenceDetector(nn.Module):
    def __init__(self, num_classes: int = 2, pretrained: bool = True, dropout: float = 0.5):
        super().__init__()
        
        # Carrega ResNet18 do ImageNet
        if pretrained:
            try:
                self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
            except AttributeError:
                self.backbone = models.resnet18(pretrained=True)
        else:
            self.backbone = models.resnet18(weights=None)
        
        # Troca a última camada por Identity pra pegar as features (512)
        self.feature_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        
        # Camada de classificação simples
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, num_classes)
        )
        
        self.num_classes = num_classes
    
    def forward(self, x):
        # x: [batch, num_frames, 3, 224, 224]
        batch_size, num_frames, C, H, W = x.shape
        
        # Junta batch e frames pra passar tudo de uma vez na ResNet
        x = x.view(batch_size * num_frames, C, H, W)
        
        features = self.backbone(x)
        logits = self.classifier(features)
        
        # Separa de volta e faz a média
        logits = logits.view(batch_size, num_frames, self.num_classes)
        logits = logits.mean(dim=1)
        
        return logits


def get_model(num_classes: int = 2, dropout: float = 0.5) -> ViolenceDetector:
    return ViolenceDetector(num_classes=num_classes, pretrained=True, dropout=dropout)

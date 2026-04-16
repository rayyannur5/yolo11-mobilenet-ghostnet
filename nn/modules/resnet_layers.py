import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

# ... (Pastikan get_resnet50() ada di sini) ...
_resnet50_pretrained = None

def get_resnet50():
    """Mengambil atau memuat model resnet50 pretrained."""
    global _resnet50_pretrained
    if _resnet50_pretrained is None:
        print("--- [DEBUG] Loading PRETRAINED ResNet50 ---")
        weights = ResNet50_Weights.DEFAULT
        _resnet50_pretrained = resnet50(weights=weights)
        _resnet50_pretrained.avgpool = nn.Identity()
        _resnet50_pretrained.fc = nn.Identity()
    return _resnet50_pretrained

class ResNetInitial(nn.Module):
    """Modul untuk layer awal ResNet50 (conv1, bn1, relu, maxpool)."""
    def __init__(self):
        super().__init__()
        resnet = get_resnet50()
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        # Channel output setelah maxpool adalah 64
        self.ch = 64 

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        return x

class ResNetStage(nn.Module):
    """Modul untuk mengambil stage (layer) spesifik dari ResNet50."""
    def __init__(self, stage_name):
        super().__init__()
        self.stage_name = stage_name # Simpan nama untuk debugging
        resnet = get_resnet50()
        self.stage = getattr(resnet, stage_name)
        
        # Menentukan channel output berdasarkan stage
        if stage_name == 'layer1':
            self.ch = 256
        elif stage_name == 'layer2':
            self.ch = 512
        elif stage_name == 'layer3':
            self.ch = 1024
        elif stage_name == 'layer4':
            self.ch = 2048
        else:
            raise ValueError(f"Unknown stage name: {stage_name}")

    def forward(self, x):
        x = self.stage(x)
        return x
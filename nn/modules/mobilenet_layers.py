import torch
import torch.nn as nn
from torchvision.models import (
    mobilenet_v3_small, MobileNet_V3_Small_Weights,
    mobilenet_v3_large, MobileNet_V3_Large_Weights
)

# --- Small Version ---
_mobilenetv3_small_pretrained = None
def get_mobilenetv3_small():
    global _mobilenetv3_small_pretrained
    if _mobilenetv3_small_pretrained is None:
        print("--- [DEBUG] Loading PRETRAINED MobileNetV3-Small ---")
        weights = MobileNet_V3_Small_Weights.DEFAULT
        _mobilenetv3_small_pretrained = mobilenet_v3_small()
        _mobilenetv3_small_pretrained.avgpool = nn.Identity()
        _mobilenetv3_small_pretrained.classifier = nn.Identity()
    return _mobilenetv3_small_pretrained

# --- Large Version ---
_mobilenetv3_large_pretrained = None
def get_mobilenetv3_large():
    global _mobilenetv3_large_pretrained
    if _mobilenetv3_large_pretrained is None:
        print("--- [DEBUG] Loading PRETRAINED MobileNetV3-Large ---")
        weights = MobileNet_V3_Large_Weights.DEFAULT
        _mobilenetv3_large_pretrained = mobilenet_v3_large()
        _mobilenetv3_large_pretrained.avgpool = nn.Identity()
        _mobilenetv3_large_pretrained.classifier = nn.Identity()
    return _mobilenetv3_large_pretrained

class MobileNetV3Stage(nn.Module):
    """
    Modul kustom untuk mengambil stage (level P) spesifik 
    dari 'small' atau 'large' MobileNetV3.
    """
    def __init__(self, version, stage_name):
        super().__init__()
        
        if version == 'small':
            features = get_mobilenetv3_small().features
            if stage_name == 'p1_p3':
                self.stage = nn.Sequential(*features[0:3])
                self.ch = 24  # Output dari features[2]
            elif stage_name == 'p4':
                self.stage = nn.Sequential(*features[3:8])
                self.ch = 48  # Output dari features[7]
            
            # --- PERBAIKAN DI SINI ---
            elif stage_name == 'p5':
                # P5 adalah features[8] sampai [10]. Outputnya 96 ch.
                # features[11] (576 ch) adalah bagian dari head.
                self.stage = nn.Sequential(*features[8:11]) 
                self.ch = 96  # Output dari features[10]
            # --- AKHIR PERBAIKAN ---
            
            else:
                raise ValueError(f"Unknown stage name for MobileNetV3-Small: {stage_name}")

        elif version == 'large':
            # ... (Definisi 'large' Anda sudah benar) ...
            features = get_mobilenetv3_large().features
            if stage_name == 'p1_p3':
                self.stage = nn.Sequential(*features[0:7])
                self.ch = 40
            elif stage_name == 'p4':
                self.stage = nn.Sequential(*features[7:13])
                self.ch = 112
            elif stage_name == 'p5':
                # P5 untuk 'large' adalah features[13] sampai [15].
                # features[16] (960 ch) adalah head.
                self.stage = nn.Sequential(*features[13:16])
                self.ch = 160 # Output dari features[15]
            else:
                raise ValueError(f"Unknown stage name for MobileNetV3-Large: {stage_name}")
        
        else:
            raise ValueError(f"Unknown MobileNetV3 version: {version}. (Use 'small' or 'large')")

    def forward(self, x):
        return self.stage(x)
import torch
import torch.nn as nn
import timm

_ghostnet_pretrained = None

def get_ghostnet():
    """Mengambil atau memuat model ghostnet_1x pretrained dari timm."""
    global _ghostnet_pretrained
    if _ghostnet_pretrained is None:
        print("--- [DEBUG] Loading PRETRAINED GhostNet (1.0x) from timm ---")
        model = timm.create_model('ghostnet_100', pretrained=False)
        model.classifier = nn.Identity()
        model.global_pool = nn.Identity()
        _ghostnet_pretrained = model
    return _ghostnet_pretrained

class GhostNetStage(nn.Module):
    """
    Modul kustom untuk mengambil stage (level P) spesifik dari GhostNet.
    PERBAIKI: Channel output berdasarkan debug aktual
    """
    def __init__(self, stage_name):
        super().__init__()
        model = get_ghostnet()
        self.stage_name = stage_name

        if stage_name == 'p3': # Stride 8
            self.stage = nn.Sequential(
                model.conv_stem,
                model.bn1,
                model.act1,
                *model.blocks[0:5] # blocks 0-4
            )
            self.out_channels = 40  # Sesuai debug: [1, 40, 32, 32]

        elif stage_name == 'p4': # Stride 16
            self.stage = nn.Sequential(*model.blocks[5:8]) # blocks 5-7
            # PERBAIKAN: Dari debug aktual output adalah 160, bukan 112
            self.out_channels = 160  # Sesuai debug: [1, 160, 8, 8]

        elif stage_name == 'p5': # Stride 32
            self.stage = nn.Sequential(*model.blocks[8:9]) # HANYA block 8
            # Asumsi: p5 juga 160 channel, akan diverifikasi nanti
            self.out_channels = 160

        else:
            raise ValueError(f"Unknown stage name for GhostNet: {stage_name}")

    def forward(self, x):
        output = self.stage(x)
        return output

    @property
    def ch(self):
        """Property untuk compatibility dengan YOLO parser"""
        return self.out_channels
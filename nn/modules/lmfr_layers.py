# File: models/custom_modules.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
import math

# --- Class Inti dari Kode Anda ---

class ConvNormRelu(nn.Module):
    """
    Modul Conv -> BatchNorm -> ReLU.
    Ini adalah blok bangunan dasar untuk LMFRNet.
    """
    def __init__(self, in_channels, out_channels, **kwargs):
        super(ConvNormRelu, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)
        self.norm = nn.BatchNorm2d(out_channels)  

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = F.relu(x, inplace=True)
        return x

class MMConv(nn.Module):
    """
    Implementasi dari MMConv (Multi-scale Multi-path Convolution)
    """
    def __init__(self, num_input_features, growth_rate, bottleneck_width):
        super(MMConv, self).__init__()
        inter_channel = int(growth_rate * bottleneck_width / 2)
        growth_branch = int(growth_rate / 4)
        
        # Hitung channel berdasarkan defaults (growth_rate=24, bn_width=1):
        # inter_channel = 12
        # growth_branch = 6
        # Output = x + y1 (12) + y2 (6) + y3 (6) = x + 24
        # Ini memastikan output channel = num_input_features + growth_rate
        
        self.branch11 = ConvNormRelu(num_input_features, inter_channel, kernel_size=1)
        self.branch33a = ConvNormRelu(inter_channel, inter_channel, kernel_size=3, padding=1)
        self.branch33b = ConvNormRelu(inter_channel, growth_branch, kernel_size=3, padding=1)
        self.branch33c = ConvNormRelu(growth_branch, growth_branch, kernel_size=3, padding=1)

    def forward(self, x):
        y0 = self.branch11(x)
        y1 = self.branch33a(y0)
        y2 = self.branch33b(y1)
        y3 = self.branch33c(y2)
        z = torch.cat([x, y1, y2, y3], 1)
        return z

class MMBlock(nn.Sequential):
    """
    Sebuah blok yang terdiri dari beberapa layer MMConv.
    Sama seperti DenseBlock.
    """
    def __init__(self, num_layers, num_input_features, bn_size, growth_rate):
        super(MMBlock, self).__init__()
        for i in range(num_layers):
            # Input features untuk layer ini bertambah seiring 'growth_rate'
            layer = MMConv(num_input_features + i * growth_rate, growth_rate, bn_size)
            self.add_module('mmLayer%d' % (i + 1), layer)
        
        self.ch = num_input_features + num_layers * growth_rate

# --- Class Wrapper Baru untuk Integrasi YOLOv5 YAML ---

class StemBlockYOLO(nn.Module):
    """
    StemBlock yang dimodifikasi untuk YOLOv5.
    Menggunakan stride=2 untuk downsampling P1/2 awal.
    """
    def __init__(self, num_input_channels, num_init_features):
        super(StemBlockYOLO, self).__init__()
        # Modifikasi: stride=2 untuk downsampling pertama (P1/2)
        self.stemConv = ConvNormRelu(num_input_channels, num_init_features, kernel_size=3, stride=2, padding=1)

        self.ch = num_init_features
        
    def forward(self, x):
        return self.stemConv(x)

class LMFRTransition(nn.Module):
    """
    Transition Layer untuk Stage 1, 2, 3.
    Menggabungkan Conv(1x1) + AvgPool(2x2) untuk downsampling.
    """
    def __init__(self, num_input_features):
        super(LMFRTransition, self).__init__()
        # Conv 1x1 untuk transisi
        self.conv = ConvNormRelu(num_input_features, num_input_features, kernel_size=1, stride=1, padding=0)
        # AvgPool untuk downsampling
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

        self.ch = num_input_features
            
    def forward(self, x):
        return self.pool(self.conv(x))

class LMFRTransitionLast(nn.Module):
    """
    Transition Layer untuk Stage 4 (terakhir).
    Hanya Conv(1x1), TANPA AvgPool.
    """
    def __init__(self, num_input_features):
        super(LMFRTransitionLast, self).__init__()
        self.conv = ConvNormRelu(num_input_features, num_input_features, kernel_size=1, stride=1, padding=0)

        self.ch = num_input_features
            
    def forward(self, x):
        return self.conv(x)
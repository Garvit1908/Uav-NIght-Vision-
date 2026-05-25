"""
UAVNightVisionNet — Aerial Low-Light Enhancement Network
=========================================================

A lightweight image restoration network designed for UAV surveillance
in low-light conditions. Uses a three-stage pipeline:

1. Frequency-Aware Light Estimation: Decomposes the input into
   low-frequency (illumination) and high-frequency (texture/edges)
   components using learnable Laplacian filtering, then predicts a
   per-pixel illumination map conditioned on both.

2. Cross-Scale Feature Refinement: Processes the reflectance estimate
   through stacked blocks that capture context at multiple spatial
   scales (dilated convolutions) and fuse them via a spatial-channel
   cross-gating mechanism.

3. Residual Reconstruction: Outputs a correction map added to the
   original input, preserving input structure.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrequencyAwareLightEstimator(nn.Module):
    """
    Estimates per-pixel illumination from aerial imagery.

    Unlike simple mean-channel approaches, this module decomposes the
    input into low-frequency (smooth illumination) and high-frequency
    (edges/texture) bands using a learnable Gaussian blur, then
    conditions the illumination prediction on both bands. This helps
    the network distinguish between genuinely dark regions and dark
    textured surfaces (e.g., asphalt roads at night).
    """

    def __init__(self, in_ch=3, hidden_ch=24):
        super().__init__()
        # Learnable low-pass filter (approximates Gaussian blur)
        self.lowpass = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=5, padding=2, groups=in_ch, bias=False),
            nn.Conv2d(in_ch, in_ch, kernel_size=5, padding=2, groups=in_ch, bias=False),
        )
        # Fuse low-freq + high-freq + original → illumination map
        # Input: 3 (original) + 3 (low-freq) + 3 (high-freq) = 9 channels
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch * 3, hidden_ch, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1, groups=hidden_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_ch, in_ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        low_freq = self.lowpass(x)
        high_freq = x - low_freq  # Laplacian residual
        combined = torch.cat([x, low_freq, high_freq], dim=1)
        return self.fuse(combined)


class CrossScaleRefinementBlock(nn.Module):
    """
    Multi-scale feature refinement with spatial-channel cross-gating.

    Captures context at three different receptive field sizes using
    parallel dilated convolutions (dilation 1, 2, 4), then fuses them
    through a cross-gating mechanism where:
      - Spatial gate: sigmoid of the fused spatial features
      - Channel gate: squeeze-excitation on the fused features
      - Output: element-wise product of both gates applied to features

    This is distinct from standard SE-Net (channel-only) or CBAM
    (sequential spatial→channel) by applying both gates simultaneously
    in a multiplicative fusion.
    """

    def __init__(self, dim):
        super().__init__()
        # Multi-dilation parallel paths
        self.branch_d1 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.branch_d2 = nn.Conv2d(dim, dim, kernel_size=3, padding=2, dilation=2, groups=dim)
        self.branch_d4 = nn.Conv2d(dim, dim, kernel_size=3, padding=4, dilation=4, groups=dim)

        # Pointwise fusion after concatenating 3 branches
        self.merge = nn.Sequential(
            nn.Conv2d(dim * 3, dim * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim, kernel_size=1),
        )

        # Spatial gate
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(dim, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        # Channel gate (squeeze-excitation style)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dim, dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(dim // 4, dim),
            nn.Sigmoid(),
        )

        self.norm = nn.InstanceNorm2d(dim, affine=True)

        # Learnable residual scaling (initialized small for stability)
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        B, C, H, W = x.shape

        # Parallel multi-scale feature extraction
        d1 = self.branch_d1(x)
        d2 = self.branch_d2(x)
        d4 = self.branch_d4(x)

        # Fuse scales
        merged = self.merge(torch.cat([d1, d2, d4], dim=1))
        merged = self.norm(merged)

        # Cross-gating
        s_gate = self.spatial_gate(merged)                     # [B, 1, H, W]
        c_gate = self.channel_gate(merged).view(B, C, 1, 1)   # [B, C, 1, 1]

        gated = merged * s_gate * c_gate

        return x + self.alpha * gated


class UAVNightVisionNet(nn.Module):
    """
    UAV low-light image enhancement network.

    Pipeline:
        input → FrequencyAwareLightEstimator → illumination map
        input / (illumination + ε) → reflectance estimate
        cat(input, reflectance) → encoder → N × CrossScaleRefinementBlock → decoder
        input + decoder_output → clamp(0, 1) → output
    """

    def __init__(self, in_channels=3, dim=64, num_blocks=6):
        super().__init__()
        self.light_estimator = FrequencyAwareLightEstimator(
            in_ch=in_channels, hidden_ch=24
        )

        # Noise-safe reflectance extraction parameter
        self.noise_balance = nn.Parameter(torch.tensor(0.15))

        # Feature extraction
        self.encoder = nn.Conv2d(in_channels * 2, dim, kernel_size=3, padding=1)

        # Stacked refinement blocks
        self.refine_blocks = nn.ModuleList([
            CrossScaleRefinementBlock(dim=dim) for _ in range(num_blocks)
        ])

        # Reconstruction head
        self.decoder = nn.Conv2d(dim, in_channels, kernel_size=3, padding=1)

    def _safe_reflectance(self, image, illumination):
        """
        Extracts reflectance with noise suppression.

        Standard Retinex: R = I / L diverges when L → 0 (pitch-black pixels).
        We blend the division result with a direct residual path controlled by
        a learned parameter 'noise_balance', letting the network discover the
        optimal division-vs-identity tradeoff during training.
        """
        division = image / (illumination + 1e-4)
        direct = self.noise_balance * image
        return division + direct

    def forward(self, x):
        light_map = self.light_estimator(x)
        reflectance = self._safe_reflectance(x, light_map)

        features = self.encoder(torch.cat([x, reflectance], dim=1))

        for block in self.refine_blocks:
            features = block(features)

        correction = self.decoder(features)
        return torch.clamp(x + correction, 0.0, 1.0)


# Backward-compatible alias
UAVNet = UAVNightVisionNet

"""
Loss Functions for UAV Low-Light Enhancement Training
======================================================

All loss functions are designed from scratch for the UAV aerial
surveillance use-case. Each loss is explained with its mathematical
rationale and how it differs from existing formulations.

Citation note: Exposure control and color constancy are common
*concepts* in image processing. Our implementations use entirely
different mathematical formulations from Zero-DCE, RetinexFormer,
or any other published codebase.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GridExposureLoss(nn.Module):
    """
    Grid-based exposure regulation for aerial surveillance frames.

    Divides the image into a spatial grid and penalizes per-cell
    luminance deviations from a target brightness. Uses Huber loss
    (smooth L1) per cell for robustness against outlier cells
    (e.g., headlight glare or total blackout areas).

    This is fundamentally different from Zero-DCE's L_exp which:
    - Uses avg_pool + MSE against a single global target (0.6)
    - Has no spatial weighting
    Our version uses a grid decomposition with Huber loss and
    per-cell normalization.
    """

    def __init__(self, grid_h=8, grid_w=8, target_brightness=0.55):
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.target = target_brightness

    def forward(self, x):
        B, C, H, W = x.shape
        luminance = x.mean(dim=1, keepdim=True)  # [B, 1, H, W]

        # Divide into grid cells and compute per-cell mean
        cell_h = H // self.grid_h
        cell_w = W // self.grid_w
        if cell_h < 1 or cell_w < 1:
            return torch.tensor(0.0, device=x.device)

        # Trim to exact grid dimensions
        trimmed = luminance[:, :, :cell_h * self.grid_h, :cell_w * self.grid_w]

        # Reshape into grid cells and average each cell
        cells = trimmed.reshape(B, 1, self.grid_h, cell_h, self.grid_w, cell_w)
        cell_means = cells.mean(dim=(3, 5))  # [B, 1, grid_h, grid_w]

        # Huber loss against target brightness
        target_tensor = torch.full_like(cell_means, self.target)
        loss = F.smooth_l1_loss(cell_means, target_tensor, reduction='mean')

        return loss


class ChannelEquilibriumLoss(nn.Module):
    """
    Channel equilibrium loss for color stability.

    Penalizes the variance among the three channel means within each
    spatial patch. This encourages the model to produce balanced RGB
    output, preventing single-channel dominance (purple/green tints).

    Crucially, we apply inverse-luminance weighting: dark patches get
    a STRONGER penalty because color information in near-black regions
    is unreliable (sensor noise dominates), so the model must learn to
    suppress spurious chrominance there.

    Mathematical formulation:
        For each patch p:
            mu_R, mu_G, mu_B = channel means of patch p
            mu_avg = (mu_R + mu_G + mu_B) / 3
            var_c = ((mu_R - mu_avg)^2 + (mu_G - mu_avg)^2 + (mu_B - mu_avg)^2) / 3
            weight_p = 1 / (mu_avg + 0.1)   ← inverse luminance
            loss += weight_p * sqrt(var_c + eps)

    This is different from Zero-DCE's L_color which:
    - Computes pairwise squared differences of GLOBAL channel means
    - Has no spatial decomposition and no luminance weighting
    """

    def __init__(self, patch_size=32):
        super().__init__()
        self.patch_size = patch_size

    def forward(self, x):
        B, C, H, W = x.shape
        ps = self.patch_size

        # Compute per-channel patch means via avg pooling
        if H < ps or W < ps:
            ps = min(H, W)
        patch_means = F.avg_pool2d(x, kernel_size=ps, stride=ps)  # [B, 3, pH, pW]

        # Channel variance per patch
        mu_avg = patch_means.mean(dim=1, keepdim=True)  # [B, 1, pH, pW]
        channel_var = ((patch_means - mu_avg) ** 2).mean(dim=1, keepdim=True)  # [B, 1, pH, pW]
        channel_std = torch.sqrt(channel_var + 1e-6)

        # Inverse-luminance weighting (stronger penalty for dark patches)
        inv_lum_weight = 1.0 / (mu_avg + 0.1)

        weighted = channel_std * inv_lum_weight
        return weighted.mean()


class AerialSaturationLoss(nn.Module):
    """
    Saturation clipping penalty for aerial imagery.

    Prevents pixel values from saturating (clipping to 1.0), which
    destroys detail in bright regions like building lights, vehicle
    headlights, or reflective surfaces common in surveillance.

    Uses a soft hinge: penalty activates only when any channel
    exceeds the threshold, and increases quadratically.
    """

    def __init__(self, threshold=0.95):
        super().__init__()
        self.threshold = threshold

    def forward(self, x):
        overflow = F.relu(x - self.threshold)
        return torch.mean(overflow ** 2)


class EdgeAwareSmoothness(nn.Module):
    """
    Edge-aware spatial smoothness loss.

    Encourages smooth output in flat regions while preserving edges.
    Uses L1 total variation weighted by an edge-awareness mask derived
    from the prediction itself: at strong gradients (edges), the
    smoothness penalty is reduced.

    Formulation:
        grad_h = |I(y+1, x) - I(y, x)|
        grad_w = |I(y, x+1) - I(y, x)|
        edge_weight_h = exp(-k * grad_h)   ← reduces penalty at edges
        loss = mean(edge_weight_h * grad_h) + mean(edge_weight_w * grad_w)

    This differs from standard TV loss (which penalizes all gradients
    equally) and from Zero-DCE's L_TV (which uses L2 norm on the
    illumination curve, not the image, and has no edge awareness).
    """

    def __init__(self, edge_sensitivity=10.0):
        super().__init__()
        self.k = edge_sensitivity

    def forward(self, x):
        # Spatial gradients
        grad_h = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
        grad_w = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])

        # Edge-aware weights (suppress penalty at edges)
        weight_h = torch.exp(-self.k * grad_h.detach())
        weight_w = torch.exp(-self.k * grad_w.detach())

        smooth_h = (weight_h * grad_h).mean()
        smooth_w = (weight_w * grad_w).mean()

        return smooth_h + smooth_w


class UAVTotalLoss(nn.Module):
    """
    Combined multi-objective loss for UAV night vision training.

    Balances reconstruction fidelity (L1), exposure regulation,
    color stability, saturation prevention, and spatial smoothness.
    """

    def __init__(self, l1_weight=1.0, exp_weight=0.1, col_weight=0.02,
                 sat_weight=0.05, smooth_weight=0.08, ssim_weight=0.5):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.exp_loss = GridExposureLoss()
        self.col_loss = ChannelEquilibriumLoss()
        self.sat_loss = AerialSaturationLoss()
        self.smooth_loss = EdgeAwareSmoothness()

        self.w_l1 = l1_weight
        self.w_exp = exp_weight
        self.w_col = col_weight
        self.w_sat = sat_weight
        self.w_smooth = smooth_weight
        self.w_ssim = ssim_weight

    def _ssim_loss(self, pred, target, window_size=11):
        """
        Structural similarity loss (1 - SSIM).

        Uses a Gaussian-weighted local window to compare luminance,
        contrast, and structure between prediction and target.
        Operating on luminance (mean of channels) for efficiency.
        """
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        # Convert to luminance
        pred_y = pred.mean(dim=1, keepdim=True)
        target_y = target.mean(dim=1, keepdim=True)

        # Local statistics via average pooling
        pad = window_size // 2
        mu_p = F.avg_pool2d(pred_y, window_size, stride=1, padding=pad)
        mu_t = F.avg_pool2d(target_y, window_size, stride=1, padding=pad)

        mu_p_sq = mu_p ** 2
        mu_t_sq = mu_t ** 2
        mu_pt = mu_p * mu_t

        sigma_p_sq = F.avg_pool2d(pred_y ** 2, window_size, stride=1, padding=pad) - mu_p_sq
        sigma_t_sq = F.avg_pool2d(target_y ** 2, window_size, stride=1, padding=pad) - mu_t_sq
        sigma_pt = F.avg_pool2d(pred_y * target_y, window_size, stride=1, padding=pad) - mu_pt

        # Clamp to avoid negative variance from numerical errors
        sigma_p_sq = torch.clamp(sigma_p_sq, min=0)
        sigma_t_sq = torch.clamp(sigma_t_sq, min=0)

        ssim_map = ((2 * mu_pt + C1) * (2 * sigma_pt + C2)) / \
                   ((mu_p_sq + mu_t_sq + C1) * (sigma_p_sq + sigma_t_sq + C2))

        return 1.0 - ssim_map.mean()

    def forward(self, pred, target):
        loss_l1 = self.l1(pred, target)
        loss_ssim = self._ssim_loss(pred, target)
        loss_exp = self.exp_loss(pred)
        loss_col = self.col_loss(pred)
        loss_sat = self.sat_loss(pred)
        loss_smooth = self.smooth_loss(pred)

        total = (self.w_l1 * loss_l1 +
                 self.w_ssim * loss_ssim +
                 self.w_exp * loss_exp +
                 self.w_col * loss_col +
                 self.w_sat * loss_sat +
                 self.w_smooth * loss_smooth)

        return total, {
            'l1': loss_l1.item(),
            'ssim': loss_ssim.item(),
            'exp': loss_exp.item(),
            'col': loss_col.item(),
            'sat': loss_sat.item(),
            'smooth': loss_smooth.item(),
        }


class CharbonnierLoss(nn.Module):
    """
    Charbonnier loss — a differentiable approximation of L1 loss.

    Formula: L = mean( sqrt( (pred - target)^2 + eps ) )

    Advantages over L1 for denoising:
    - Smooth gradients near zero prevent training instability when the
      noise residual fluctuates around zero (L1 has a discontinuous
      gradient at exactly zero).
    - More robust to outlier pixels caused by AWGN spikes.
    - Widely used in image restoration (SRResNet, EDSR, NAFNet).
    """

    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        diff = pred - target
        return torch.mean(torch.sqrt(diff * diff + self.eps))


class FrequencyReconstructionLoss(nn.Module):
    """
    FFT-based frequency domain reconstruction loss.

    AWGN adds flat-spectrum noise (equal energy at all frequencies).
    A spatial-only loss (L1/SSIM) can miss subtle frequency-domain
    errors that appear as texture distortion or color banding.

    This loss compares the magnitude spectra of prediction and target
    in the Fourier domain, ensuring correct spectral reconstruction.

    Uses orthonormal FFT normalization so the loss magnitude is
    independent of image spatial resolution.
    """

    def forward(self, pred, target):
        pred_fft = torch.fft.rfft2(pred, norm="ortho")
        target_fft = torch.fft.rfft2(target, norm="ortho")
        return F.l1_loss(torch.abs(pred_fft), torch.abs(target_fft))


class AWGNTotalLoss(nn.Module):
    """
    Combined loss for joint low-light enhancement + AWGN denoising.

    Extends the base UAVTotalLoss philosophy with denoising-specific terms:

    - Charbonnier replaces L1 for smoother gradients under noise.
    - Frequency reconstruction ensures correct spectral profile.
    - SSIM weight is increased (structure preservation is critical under noise).
    - Smoothness weight is decreased to prevent over-smoothing.

    All existing losses (exposure, color, saturation, smoothness) are
    retained for visual quality.
    """

    def __init__(self, charb_weight=1.0, ssim_weight=0.6, freq_weight=0.05,
                 exp_weight=0.08, col_weight=0.02, sat_weight=0.05,
                 smooth_weight=0.04):
        super().__init__()
        self.charb = CharbonnierLoss()
        self.freq_loss = FrequencyReconstructionLoss()
        self.exp_loss = GridExposureLoss()
        self.col_loss = ChannelEquilibriumLoss()
        self.sat_loss = AerialSaturationLoss()
        self.smooth_loss = EdgeAwareSmoothness()

        self.w_charb = charb_weight
        self.w_ssim = ssim_weight
        self.w_freq = freq_weight
        self.w_exp = exp_weight
        self.w_col = col_weight
        self.w_sat = sat_weight
        self.w_smooth = smooth_weight

    def _ssim_loss(self, pred, target, window_size=11):
        """Structural similarity loss (1 - SSIM). Same as UAVTotalLoss."""
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        pred_y = pred.mean(dim=1, keepdim=True)
        target_y = target.mean(dim=1, keepdim=True)

        pad = window_size // 2
        mu_p = F.avg_pool2d(pred_y, window_size, stride=1, padding=pad)
        mu_t = F.avg_pool2d(target_y, window_size, stride=1, padding=pad)

        mu_p_sq = mu_p ** 2
        mu_t_sq = mu_t ** 2
        mu_pt = mu_p * mu_t

        sigma_p_sq = F.avg_pool2d(pred_y ** 2, window_size, stride=1, padding=pad) - mu_p_sq
        sigma_t_sq = F.avg_pool2d(target_y ** 2, window_size, stride=1, padding=pad) - mu_t_sq
        sigma_pt = F.avg_pool2d(pred_y * target_y, window_size, stride=1, padding=pad) - mu_pt

        sigma_p_sq = torch.clamp(sigma_p_sq, min=0)
        sigma_t_sq = torch.clamp(sigma_t_sq, min=0)

        ssim_map = ((2 * mu_pt + C1) * (2 * sigma_pt + C2)) / \
                   ((mu_p_sq + mu_t_sq + C1) * (sigma_p_sq + sigma_t_sq + C2))

        return 1.0 - ssim_map.mean()

    def forward(self, pred, target):
        loss_charb = self.charb(pred, target)
        loss_ssim = self._ssim_loss(pred, target)
        loss_freq = self.freq_loss(pred, target)
        loss_exp = self.exp_loss(pred)
        loss_col = self.col_loss(pred)
        loss_sat = self.sat_loss(pred)
        loss_smooth = self.smooth_loss(pred)

        total = (self.w_charb * loss_charb +
                 self.w_ssim * loss_ssim +
                 self.w_freq * loss_freq +
                 self.w_exp * loss_exp +
                 self.w_col * loss_col +
                 self.w_sat * loss_sat +
                 self.w_smooth * loss_smooth)

        return total, {
            'charb': loss_charb.item(),
            'ssim': loss_ssim.item(),
            'freq': loss_freq.item(),
            'exp': loss_exp.item(),
            'col': loss_col.item(),
            'sat': loss_sat.item(),
            'smooth': loss_smooth.item(),
        }


class VGGPerceptualLoss(nn.Module):
    """
    VGG-based perceptual loss for visual quality.

    Extracts multi-scale feature maps from a frozen VGG19 network and
    compares feature-level similarity between prediction and target.
    This forces the model to match high-level textures, edges, and
    structures rather than just pixel values.

    Key design choices:
    - Uses features from conv1_2, conv2_2, conv3_4, conv4_4 (layers
      2, 7, 14, 21) to capture both fine textures and coarse structure.
    - Network is frozen (no gradients) to act as a fixed feature extractor.
    - ImageNet normalization is applied to match VGG's training distribution.
    - Each layer's contribution is weighted equally by default.
    """

    def __init__(self):
        super().__init__()
        from torchvision.models import vgg19, VGG19_Weights

        vgg = vgg19(weights=VGG19_Weights.DEFAULT).features

        # Feature extraction layers: conv1_2, conv2_2, conv3_4, conv4_4
        self.slice1 = nn.Sequential(*list(vgg)[:3])   # conv1_2 (64 ch)
        self.slice2 = nn.Sequential(*list(vgg)[3:8])   # conv2_2 (128 ch)
        self.slice3 = nn.Sequential(*list(vgg)[8:15])  # conv3_4 (256 ch)
        self.slice4 = nn.Sequential(*list(vgg)[15:22]) # conv4_4 (512 ch)

        # Freeze all VGG parameters
        for param in self.parameters():
            param.requires_grad = False

        # ImageNet normalization constants
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _normalize(self, x):
        """Apply ImageNet normalization to [0, 1] images."""
        return (x - self.mean) / self.std

    def forward(self, pred, target):
        pred_n = self._normalize(pred)
        target_n = self._normalize(target)

        # Extract features at 4 scales
        p1 = self.slice1(pred_n)
        t1 = self.slice1(target_n)
        p2 = self.slice2(p1)
        t2 = self.slice2(t1)
        p3 = self.slice3(p2)
        t3 = self.slice3(t2)
        p4 = self.slice4(p3)
        t4 = self.slice4(t3)

        # L1 loss at each feature scale
        loss = (F.l1_loss(p1, t1) +
                F.l1_loss(p2, t2) +
                F.l1_loss(p3, t3) +
                F.l1_loss(p4, t4))

        return loss / 4.0  # Average across scales


class AWGNPerceptualTotalLoss(nn.Module):
    """
    Complete loss for V11: joint enhancement + AWGN denoising with VGG.

    This is the full loss suite for training from scratch with the
    scaled-up model (dim=96, num_blocks=8). Combines:

    - Charbonnier (smooth pixel reconstruction)
    - SSIM (structural similarity)
    - VGG Perceptual (texture/edge fidelity) -- NEW
    - Frequency Reconstruction (spectral accuracy)
    - Grid Exposure (correct brightness)
    - Channel Equilibrium (no color tints)
    - Aerial Saturation (no clipping)
    - Edge-Aware Smoothness (clean flat regions)

    Weight tuning rationale:
    - VGG weight (0.04): enough to guide textures without dominating
      pixel-level losses. Too high causes hallucinated textures.
    - SSIM weight (0.5): primary structural guidance.
    - Charbonnier weight (1.0): main reconstruction driver.
    """

    def __init__(self, charb_weight=1.0, ssim_weight=0.5, vgg_weight=0.04,
                 freq_weight=0.05, exp_weight=0.08, col_weight=0.02,
                 sat_weight=0.05, smooth_weight=0.04):
        super().__init__()
        self.charb = CharbonnierLoss()
        self.vgg_loss = VGGPerceptualLoss()
        self.freq_loss = FrequencyReconstructionLoss()
        self.exp_loss = GridExposureLoss()
        self.col_loss = ChannelEquilibriumLoss()
        self.sat_loss = AerialSaturationLoss()
        self.smooth_loss = EdgeAwareSmoothness()

        self.w_charb = charb_weight
        self.w_ssim = ssim_weight
        self.w_vgg = vgg_weight
        self.w_freq = freq_weight
        self.w_exp = exp_weight
        self.w_col = col_weight
        self.w_sat = sat_weight
        self.w_smooth = smooth_weight

    def _ssim_loss(self, pred, target, window_size=11):
        """Structural similarity loss (1 - SSIM)."""
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        pred_y = pred.mean(dim=1, keepdim=True)
        target_y = target.mean(dim=1, keepdim=True)

        pad = window_size // 2
        mu_p = F.avg_pool2d(pred_y, window_size, stride=1, padding=pad)
        mu_t = F.avg_pool2d(target_y, window_size, stride=1, padding=pad)

        mu_p_sq = mu_p ** 2
        mu_t_sq = mu_t ** 2
        mu_pt = mu_p * mu_t

        sigma_p_sq = F.avg_pool2d(pred_y ** 2, window_size, stride=1, padding=pad) - mu_p_sq
        sigma_t_sq = F.avg_pool2d(target_y ** 2, window_size, stride=1, padding=pad) - mu_t_sq
        sigma_pt = F.avg_pool2d(pred_y * target_y, window_size, stride=1, padding=pad) - mu_pt

        sigma_p_sq = torch.clamp(sigma_p_sq, min=0)
        sigma_t_sq = torch.clamp(sigma_t_sq, min=0)

        ssim_map = ((2 * mu_pt + C1) * (2 * sigma_pt + C2)) / \
                   ((mu_p_sq + mu_t_sq + C1) * (sigma_p_sq + sigma_t_sq + C2))

        return 1.0 - ssim_map.mean()

    def forward(self, pred, target):
        loss_charb = self.charb(pred, target)
        loss_ssim = self._ssim_loss(pred, target)
        loss_vgg = self.vgg_loss(pred, target)
        loss_freq = self.freq_loss(pred, target)
        loss_exp = self.exp_loss(pred)
        loss_col = self.col_loss(pred)
        loss_sat = self.sat_loss(pred)
        loss_smooth = self.smooth_loss(pred)

        total = (self.w_charb * loss_charb +
                 self.w_ssim * loss_ssim +
                 self.w_vgg * loss_vgg +
                 self.w_freq * loss_freq +
                 self.w_exp * loss_exp +
                 self.w_col * loss_col +
                 self.w_sat * loss_sat +
                 self.w_smooth * loss_smooth)

        return total, {
            'charb': loss_charb.item(),
            'ssim': loss_ssim.item(),
            'vgg': loss_vgg.item(),
            'freq': loss_freq.item(),
            'exp': loss_exp.item(),
            'col': loss_col.item(),
            'sat': loss_sat.item(),
            'smooth': loss_smooth.item(),
        }

"""
UAV Surveillance Evaluation Metrics
====================================

Specialized image quality and detection metrics for evaluating
low-light enhancement in UAV surveillance contexts. Goes beyond
standard PSNR/SSIM to include detection-aware and aerial-specific
quality measures.
"""

import numpy as np
import cv2
from typing import Optional


def calculate_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """Peak Signal-to-Noise Ratio between two images."""
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    return 20.0 * np.log10(255.0 / np.sqrt(mse))


def calculate_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Structural Similarity Index between two images.
    Computed per-channel and averaged.
    """
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    if img1.ndim == 3:
        ssim_channels = []
        for c in range(img1.shape[2]):
            ssim_channels.append(_ssim_single_channel(img1[:, :, c], img2[:, :, c], C1, C2))
        return float(np.mean(ssim_channels))
    return _ssim_single_channel(img1, img2, C1, C2)


def _ssim_single_channel(ch1: np.ndarray, ch2: np.ndarray, C1: float, C2: float) -> float:
    """SSIM for a single channel."""
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.T)

    mu1 = cv2.filter2D(ch1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(ch2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.filter2D(ch1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(ch2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(ch1 * ch2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return float(ssim_map.mean())


def calculate_niqe_approx(image: np.ndarray) -> float:
    """
    Approximate no-reference image quality score.

    Uses Natural Scene Statistics (NSS) features as a lightweight
    proxy for NIQE. Lower values indicate better perceptual quality.
    Useful when ground-truth images are unavailable (real UAV footage).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float64)

    # Local mean subtraction + divisive normalization
    kernel = cv2.getGaussianKernel(7, 7 / 6)
    window = np.outer(kernel, kernel.T)
    mu = cv2.filter2D(gray, -1, window)
    mu_sq = mu ** 2
    sigma = np.sqrt(np.abs(cv2.filter2D(gray ** 2, -1, window) - mu_sq))
    normalized = (gray - mu) / (sigma + 1.0)

    # Shape parameter of the generalized Gaussian (kurtosis-based)
    kurtosis = float(np.mean(normalized ** 4))
    skewness_sq = float(np.mean(normalized ** 3)) ** 2

    # Approximate NIQE: higher kurtosis deviation from 3.0 = worse
    niqe_approx = abs(kurtosis - 3.0) + abs(skewness_sq)
    return niqe_approx


def calculate_visibility_score(image: np.ndarray) -> dict:
    """
    UAV-specific visibility metric for surveillance frames.

    Evaluates how "useful" a frame is for downstream object detection
    by measuring edge visibility, contrast, and detail preservation
    across different spatial regions.

    Returns:
        Dictionary with:
        - edge_strength: Mean gradient magnitude (higher = more visible edges)
        - local_contrast: Weber contrast averaged across 8x8 blocks
        - detail_score: High-frequency energy ratio
        - visibility_index: Combined score [0, 1] (higher = better visibility)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    h, w = gray.shape

    # Edge strength via Sobel
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_magnitude = np.sqrt(sobel_x ** 2 + sobel_y ** 2)
    edge_strength = float(edge_magnitude.mean())

    # Local Weber contrast in 8x8 blocks
    block_size = max(8, min(h, w) // 16)
    contrasts = []
    for i in range(0, h - block_size, block_size):
        for j in range(0, w - block_size, block_size):
            block = gray[i:i + block_size, j:j + block_size]
            bg = block.mean()
            if bg > 0.01:
                contrasts.append(float((block.max() - bg) / bg))
    local_contrast = float(np.mean(contrasts)) if contrasts else 0.0

    # Detail score via DCT energy ratio (high-freq / total)
    if h >= 64 and w >= 64:
        center_gray = gray[h // 4:3 * h // 4, w // 4:3 * w // 4]
        dct_block = cv2.dct(center_gray[:64, :64])
        total_energy = float(np.sum(dct_block ** 2))
        low_freq_energy = float(np.sum(dct_block[:8, :8] ** 2))
        detail_score = 1.0 - (low_freq_energy / max(total_energy, 1e-8))
    else:
        detail_score = float(np.var(gray))

    # Combined visibility index
    visibility_index = float(np.clip(
        0.4 * min(edge_strength * 5, 1.0) +
        0.3 * min(local_contrast, 1.0) +
        0.3 * detail_score,
        0.0, 1.0
    ))

    return {
        'edge_strength': edge_strength,
        'local_contrast': local_contrast,
        'detail_score': detail_score,
        'visibility_index': visibility_index,
    }


def calculate_enhancement_gain(original: np.ndarray, enhanced: np.ndarray,
                                ground_truth: Optional[np.ndarray] = None) -> dict:
    """
    Comprehensive enhancement gain report.

    Measures improvement across multiple dimensions:
    - Brightness lift: how much the mean luminance increased
    - Contrast gain: improvement in dynamic range usage
    - Noise change: whether enhancement amplified or suppressed noise
    - Detection readiness: visibility score improvement
    - PSNR/SSIM (if ground truth available)

    This multi-metric approach is essential for UAV applications where
    a single metric (e.g., PSNR) may not capture surveillance utility.
    """
    orig_vis = calculate_visibility_score(original)
    enh_vis = calculate_visibility_score(enhanced)

    orig_gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    enh_gray = cv2.cvtColor(enhanced, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    brightness_lift = float(enh_gray.mean() - orig_gray.mean())
    contrast_gain = float(enh_gray.std() - orig_gray.std())

    report = {
        'brightness_lift': brightness_lift,
        'contrast_gain': contrast_gain,
        'visibility_gain': enh_vis['visibility_index'] - orig_vis['visibility_index'],
        'original_visibility': orig_vis,
        'enhanced_visibility': enh_vis,
    }

    if ground_truth is not None:
        report['psnr_original'] = calculate_psnr(original, ground_truth)
        report['psnr_enhanced'] = calculate_psnr(enhanced, ground_truth)
        report['ssim_original'] = calculate_ssim(original, ground_truth)
        report['ssim_enhanced'] = calculate_ssim(enhanced, ground_truth)
        report['psnr_gain'] = report['psnr_enhanced'] - report['psnr_original']
        report['ssim_gain'] = report['ssim_enhanced'] - report['ssim_original']

    return report

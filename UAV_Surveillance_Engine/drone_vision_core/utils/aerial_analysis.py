"""
UAV-Specific Aerial Image Analysis Utilities
=============================================

Domain-specific preprocessing and analysis tools designed for drone
surveillance imagery. Handles altitude-aware gamma correction,
aerial noise profiling, and region-of-interest extraction based on
typical UAV camera geometry.
"""

import numpy as np
import cv2
import torch
import torch.nn.functional as F


def estimate_scene_darkness(image_rgb: np.ndarray) -> dict:
    """
    Profiles the darkness distribution of a UAV-captured frame.

    Returns a dictionary of aerial-specific illumination statistics:
    - mean_luminance: overall brightness [0, 1]
    - dark_ratio: fraction of near-black pixels (< 0.05)
    - twilight_ratio: fraction of dim but visible pixels (0.05 - 0.25)
    - lit_ratio: fraction of adequately lit pixels (> 0.25)
    - spatial_variance: illumination uniformity across the frame
    - estimated_altitude_class: 'low' | 'mid' | 'high' based on texture density

    These statistics drive adaptive enhancement decisions for different
    flight conditions (e.g., low-altitude urban vs high-altitude rural).
    """
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    h, w = gray.shape

    mean_lum = float(gray.mean())
    dark_ratio = float((gray < 0.05).mean())
    twilight_ratio = float(((gray >= 0.05) & (gray < 0.25)).mean())
    lit_ratio = float((gray >= 0.25).mean())

    # Spatial variance: divide into 4x4 grid, compute variance of block means
    block_h, block_w = h // 4, w // 4
    block_means = []
    for i in range(4):
        for j in range(4):
            block = gray[i * block_h:(i + 1) * block_h, j * block_w:(j + 1) * block_w]
            block_means.append(block.mean())
    spatial_variance = float(np.var(block_means))

    # Altitude estimation via texture density (Laplacian energy)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    texture_energy = float(np.mean(laplacian ** 2))
    if texture_energy > 0.01:
        altitude_class = 'low'      # Close to ground, high texture detail
    elif texture_energy > 0.003:
        altitude_class = 'mid'      # Medium altitude
    else:
        altitude_class = 'high'     # High altitude, smooth terrain appearance

    return {
        'mean_luminance': mean_lum,
        'dark_ratio': dark_ratio,
        'twilight_ratio': twilight_ratio,
        'lit_ratio': lit_ratio,
        'spatial_variance': spatial_variance,
        'texture_energy': texture_energy,
        'estimated_altitude_class': altitude_class,
    }


def adaptive_gamma_preprocess(image_rgb: np.ndarray, target_mean: float = 0.35) -> np.ndarray:
    """
    Applies altitude-adaptive gamma correction as a preprocessing step.

    For UAV footage, the optimal gamma depends on the flight altitude and
    scene composition. Low-altitude urban scenes need mild correction,
    while high-altitude rural scenes (smoother, darker) need stronger
    correction to reveal terrain structure before the neural network stage.

    Args:
        image_rgb: Input RGB image [H, W, 3], uint8
        target_mean: Desired mean luminance after correction

    Returns:
        Gamma-corrected image, uint8
    """
    img_float = image_rgb.astype(np.float32) / 255.0
    current_mean = img_float.mean()

    if current_mean < 0.01:
        # Near-total darkness: aggressive gamma
        gamma = 0.3
    elif current_mean < target_mean:
        # Solve: current_mean^gamma ≈ target_mean
        gamma = np.log(target_mean + 1e-6) / np.log(current_mean + 1e-6)
        gamma = np.clip(gamma, 0.3, 2.5)
    else:
        gamma = 1.0  # Already bright enough

    corrected = np.power(np.clip(img_float, 0.0, 1.0), gamma)
    return (corrected * 255.0 + 0.5).astype(np.uint8)


def extract_center_roi(image: np.ndarray, ratio: float = 0.6) -> tuple:
    """
    Extracts the center region-of-interest from a UAV frame.

    In surveillance scenarios, the drone operator typically keeps the
    target of interest near the frame center. This function extracts
    the central region for focused analysis or quality assessment.

    Args:
        image: Input image [H, W, C]
        ratio: Fraction of the image to keep (0.6 = central 60%)

    Returns:
        (roi_image, (y1, y2, x1, x2)) - cropped region and its coordinates
    """
    h, w = image.shape[:2]
    margin_h = int(h * (1 - ratio) / 2)
    margin_w = int(w * (1 - ratio) / 2)
    y1, y2 = margin_h, h - margin_h
    x1, x2 = margin_w, w - margin_w
    return image[y1:y2, x1:x2], (y1, y2, x1, x2)




def generate_flight_quality_report(image_rgb: np.ndarray) -> dict:
    """
    Generates a comprehensive quality report for a single UAV frame.

    Combines darkness analysis and texture assessment
    into a single report suitable for batch quality auditing of drone
    footage before and after enhancement.
    """
    darkness = estimate_scene_darkness(image_rgb)

    # Enhancement difficulty score (0-1, higher = harder to enhance)
    difficulty = (
        0.5 * darkness['dark_ratio'] +
        0.3 * (1.0 - darkness['spatial_variance'] * 100) +  # Uniform darkness is harder
        0.2 * (1.0 if darkness['estimated_altitude_class'] == 'high' else 0.0)
    )
    difficulty = float(np.clip(difficulty, 0.0, 1.0))

    return {
        'darkness_profile': darkness,
        'enhancement_difficulty': difficulty,
        'recommendation': _enhancement_recommendation(difficulty, darkness),
    }


def _enhancement_recommendation(difficulty: float, darkness: dict) -> str:
    """Internal helper to generate human-readable enhancement advice."""
    if difficulty > 0.8:
        return "EXTREME: Frame is near-total darkness with high noise. Enhancement will be severely limited."
    elif difficulty > 0.5:
        return "HARD: Significant dark regions. Neural enhancement recommended over traditional methods."
    elif difficulty > 0.3:
        return "MODERATE: Mixed illumination. Neural enhancement should produce good results."
    else:
        return "EASY: Frame has adequate lighting. Enhancement may provide marginal improvement."


class UAVFrameStabilizer:
    """
    Temporal consistency buffer for sequential UAV frame enhancement.

    When enhancing video from a drone, frame-to-frame flickering can occur
    because the enhancement model processes each frame independently. This
    class maintains a running exponential average of the enhancement output
    to smooth temporal transitions.

    Usage:
        stabilizer = UAVFrameStabilizer(momentum=0.85)
        for frame in video_frames:
            enhanced = model(frame)
            stable_output = stabilizer.smooth(enhanced)
    """

    def __init__(self, momentum: float = 0.85):
        """
        Args:
            momentum: Weight of the previous frame (0.0 = no smoothing,
                      1.0 = frozen output). 0.85 works well for 30fps drone video.
        """
        self.momentum = momentum
        self._buffer = None

    def smooth(self, frame: np.ndarray) -> np.ndarray:
        """Apply temporal smoothing to an enhanced frame."""
        frame_float = frame.astype(np.float32)
        if self._buffer is None:
            self._buffer = frame_float.copy()
        else:
            self._buffer = self.momentum * self._buffer + (1 - self.momentum) * frame_float
        return np.clip(self._buffer, 0, 255).astype(np.uint8)

    def reset(self):
        """Reset the buffer (e.g., on scene cut detection)."""
        self._buffer = None


def detect_scene_cut(prev_frame: np.ndarray, curr_frame: np.ndarray,
                     threshold: float = 0.35) -> bool:
    """
    Detects abrupt scene changes in UAV video.

    Uses histogram correlation between consecutive frames. A sharp drop
    indicates the drone's camera has panned to a new scene (or a cut
    in recorded footage), at which point temporal smoothing should reset.

    Args:
        prev_frame: Previous frame (RGB, uint8)
        curr_frame: Current frame (RGB, uint8)
        threshold: Correlation threshold below which a cut is detected

    Returns:
        True if a scene cut is detected
    """
    hist_prev = cv2.calcHist([prev_frame], [0, 1, 2], None,
                             [8, 8, 8], [0, 256, 0, 256, 0, 256])
    hist_curr = cv2.calcHist([curr_frame], [0, 1, 2], None,
                             [8, 8, 8], [0, 256, 0, 256, 0, 256])

    cv2.normalize(hist_prev, hist_prev)
    cv2.normalize(hist_curr, hist_curr)

    correlation = cv2.compareHist(hist_prev, hist_curr, cv2.HISTCMP_CORREL)
    return correlation < threshold

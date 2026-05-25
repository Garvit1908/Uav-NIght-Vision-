"""
AWGN (Additive White Gaussian Noise) Simulation for Wireless Channel Degradation
=================================================================================

Simulates wireless communication channel degradation by adding Gaussian noise
to images. Used to train the UAVNightVisionNet to jointly perform low-light
enhancement AND channel noise removal in a single forward pass.

The noise level σ is randomly sampled per-image during training, making the
model "noise-blind" — it learns to handle any noise level in the configured
range without knowing the exact σ at inference time.
"""

import random
import torch
from torch.utils.data import Dataset


class AWGNSimulator:
    """
    Additive White Gaussian Noise simulator for image tensors.

    Adds zero-mean Gaussian noise with standard deviation σ/255 to
    float32 [0, 1] image tensors. σ is randomly sampled from a
    configurable range each time noise is applied.

    Args:
        sigma_range: Tuple (σ_min, σ_max) in [0, 255] scale.
                     Default (15, 50) covers mild to severe channel noise.
    """

    def __init__(self, sigma_range=(15, 50)):
        self.sigma_min = sigma_range[0]
        self.sigma_max = sigma_range[1]

    def __call__(self, image_tensor):
        """
        Add AWGN to a float32 [0, 1] image tensor.

        Args:
            image_tensor: Tensor of shape [C, H, W] in range [0, 1].

        Returns:
            Noisy tensor clamped to [0, 1], and the sigma used.
        """
        sigma = random.uniform(self.sigma_min, self.sigma_max) / 255.0
        noise = torch.randn_like(image_tensor) * sigma
        noisy = torch.clamp(image_tensor + noise, 0.0, 1.0)
        return noisy, sigma

    def apply_fixed(self, image_tensor, sigma):
        """
        Add AWGN with a specific σ (for validation / demo).

        Args:
            image_tensor: Tensor of shape [C, H, W] in range [0, 1].
            sigma: Noise level in [0, 255] scale.

        Returns:
            Noisy tensor clamped to [0, 1].
        """
        sigma_norm = sigma / 255.0
        noise = torch.randn_like(image_tensor) * sigma_norm
        return torch.clamp(image_tensor + noise, 0.0, 1.0)


class AWGNDataset(Dataset):
    """
    Wrapper that adds AWGN channel noise to any paired image dataset.

    Wraps an existing UAVImageDataset (or any dataset returning (low, high)
    pairs) and applies random AWGN to the low-light input. The ground truth
    target remains the clean, well-lit image.

    This simulates: Drone captures low-light → transmits over noisy wireless
    channel → ground station receives degraded image → model restores it.

    Args:
        base_dataset: Any Dataset returning (low_tensor, high_tensor) pairs.
        sigma_range: Tuple (σ_min, σ_max) for random noise level sampling.
        apply_noise: If False, passes through without adding noise (for
                     clean validation track).
    """

    def __init__(self, base_dataset, sigma_range=(15, 50), apply_noise=True):
        self.base = base_dataset
        self.awgn = AWGNSimulator(sigma_range=sigma_range)
        self.apply_noise = apply_noise

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        low, high = self.base[idx]

        if self.apply_noise:
            low, _ = self.awgn(low)  # Add noise to low-light input

        return low, high

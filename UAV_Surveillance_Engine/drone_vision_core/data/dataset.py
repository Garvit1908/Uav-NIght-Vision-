import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as T
import random


class UAVImageDataset(Dataset):
    """
    Paired low-light / normal-light image dataset for training.
    Loads image pairs where each low-light image has a corresponding
    ground-truth normal-light image with the same filename.
    """

    def __init__(self, low_dir, high_dir, patch_size=256, is_train=True):
        self.low_dir = low_dir
        self.high_dir = high_dir
        self.is_train = is_train
        self.patch_size = patch_size

        if os.path.exists(low_dir):
            valid_ext = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
            self.image_names = sorted([
                f for f in os.listdir(low_dir)
                if f.lower().endswith(valid_ext)
            ])
        else:
            self.image_names = []

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        name = self.image_names[idx]
        try:
            low_img = Image.open(os.path.join(self.low_dir, name)).convert('RGB')
            high_img = Image.open(os.path.join(self.high_dir, name)).convert('RGB')
        except Exception as e:
            print(f"\nWARNING: Skipping corrupted image {name} ({e})")
            return self.__getitem__((idx + 1) % len(self.image_names))

        if self.is_train:
            low_img, high_img = self._train_augment(low_img, high_img)

        to_tensor = T.ToTensor()
        return to_tensor(low_img), to_tensor(high_img)

    def _train_augment(self, low_img, high_img):
        """Apply synchronized random cropping and flipping to both images."""
        ps = self.patch_size
        w, h = low_img.size  # PIL returns (width, height)

        # Ensure image is large enough for cropping
        if w < ps or h < ps:
            scale = max(ps / w, ps / h) + 0.01
            new_w, new_h = int(w * scale), int(h * scale)
            low_img = low_img.resize((new_w, new_h), Image.BILINEAR)
            high_img = high_img.resize((new_w, new_h), Image.BILINEAR)
            w, h = new_w, new_h

        # Random crop (synchronized for both images)
        top = random.randint(0, h - ps)
        left = random.randint(0, w - ps)
        low_img = T.functional.crop(low_img, top, left, ps, ps)
        high_img = T.functional.crop(high_img, top, left, ps, ps)

        # Random horizontal flip
        if random.random() > 0.5:
            low_img = T.functional.hflip(low_img)
            high_img = T.functional.hflip(high_img)

        # Random vertical flip
        if random.random() > 0.5:
            low_img = T.functional.vflip(low_img)
            high_img = T.functional.vflip(high_img)

        return low_img, high_img


class MixedWeightedDataset(Dataset):
    """
    Multi-dataset weighted sampling for mixed training.

    During training on multiple datasets (e.g., LOLv1 + LOLv2), this
    dataset probabilistically samples from each sub-dataset according
    to the given weights, preventing catastrophic forgetting of the
    primary dataset when fine-tuning on a secondary one.
    """

    def __init__(self, datasets, weights):
        """
        Args:
            datasets: List of Dataset objects
            weights: List of sampling probabilities (should sum to 1.0)
        """
        self.datasets = datasets
        self.weights = weights
        self.total_len = sum(len(d) for d in datasets)

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):
        # Probabilistic dataset selection
        chosen = random.choices(range(len(self.datasets)), weights=self.weights)[0]
        dataset = self.datasets[chosen]

        if len(dataset) > 0:
            sample_idx = random.randint(0, len(dataset) - 1)
            return dataset[sample_idx]
        else:
            return torch.zeros(3, 256, 256), torch.zeros(3, 256, 256)

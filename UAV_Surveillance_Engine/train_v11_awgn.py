"""
Training script for UAVNightVisionNet V11 - AWGN + Perceptual Loss.

Train from scratch with scaled-up model (dim=96, num_blocks=8) using
mixed clean + noisy data and VGG perceptual loss for best visual quality.

Pipeline:
  50% clean pairs: LOLv1/LOLv2 low-light -> model -> compare vs clean GT
  50% noisy pairs: LOLv1/LOLv2 + AWGN(sigma in [15,50]) -> model -> compare vs clean GT

Usage:
    python train_v11_awgn.py
    python train_v11_awgn.py --epochs 600 --batch_size 4
"""

import os
import argparse
import torch
from torch.utils.data import DataLoader
from drone_vision_core import (
    UAVNightVisionNet, UAVImageDataset, UAVTrainer,
    AWGNDataset, AWGNPerceptualTotalLoss,
)
from drone_vision_core.data.dataset import MixedWeightedDataset


class MixedCleanNoisyDataset(torch.utils.data.Dataset):
    """
    50/50 mixed clean + noisy training dataset.

    On each sample access, randomly decides whether to return the
    original low-light image (clean path) or the AWGN-degraded version
    (noisy path). The ground truth target is always the clean well-lit image.

    This prevents catastrophic forgetting: the model sees clean inputs
    50% of the time, so it never forgets how to enhance without denoising.
    """

    def __init__(self, base_dataset, sigma_range=(15, 50), clean_ratio=0.5):
        self.base = base_dataset
        self.awgn_dataset = AWGNDataset(base_dataset, sigma_range=sigma_range,
                                         apply_noise=True)
        self.clean_ratio = clean_ratio

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        import random
        if random.random() < self.clean_ratio:
            # Clean path - original low-light, no AWGN
            return self.base[idx]
        else:
            # Noisy path - low-light + AWGN
            return self.awgn_dataset[idx]


def main():
    parser = argparse.ArgumentParser(description="Train UAV Night Vision V11 (AWGN + Perceptual)")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min_lr", type=float, default=1e-7)
    parser.add_argument("--dim", type=int, default=96)
    parser.add_argument("--num_blocks", type=int, default=8)
    parser.add_argument("--sigma_min", type=float, default=15)
    parser.add_argument("--sigma_max", type=float, default=50)
    parser.add_argument("--val_sigma", type=float, default=25,
                        help="Fixed sigma for noisy validation track")
    parser.add_argument("--clean_ratio", type=float, default=0.5,
                        help="Ratio of clean vs noisy training samples (0.5 = 50/50)")
    parser.add_argument("--save_dir", type=str, default="experiments/uav_v11_perceptual")
    parser.add_argument("--val_freq", type=int, default=10)
    parser.add_argument("--save_freq", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # -- Directories --
    os.makedirs(args.save_dir, exist_ok=True)

    # -- Datasets --
    lol1_train = UAVImageDataset(
        low_dir="data/LOLv1/Train/input",
        high_dir="data/LOLv1/Train/target",
        patch_size=args.patch_size, is_train=True
    )
    lol1_val = UAVImageDataset(
        low_dir="data/LOLv1/Test/input",
        high_dir="data/LOLv1/Test/target",
        patch_size=args.patch_size, is_train=False
    )
    lol2_train = UAVImageDataset(
        low_dir="data/LOLv2/Real_captured/train/low",
        high_dir="data/LOLv2/Real_captured/train/high",
        patch_size=args.patch_size, is_train=True
    )
    lol2_val = UAVImageDataset(
        low_dir="data/LOLv2/Real_captured/test/low",
        high_dir="data/LOLv2/Real_captured/test/high",
        patch_size=args.patch_size, is_train=False
    )

    print(f"LOLv1 Train: {len(lol1_train)} | LOLv1 Val: {len(lol1_val)}")
    print(f"LOLv2 Train: {len(lol2_train)} | LOLv2 Val: {len(lol2_val)}")

    # -- Mixed training dataset (60% LOLv1 + 40% LOLv2) --
    mixed_base = MixedWeightedDataset(
        datasets=[lol1_train, lol2_train],
        weights=[0.6, 0.4]
    )

    # -- Wrap with 50/50 clean+noisy --
    sigma_range = (args.sigma_min, args.sigma_max)
    mixed_train = MixedCleanNoisyDataset(
        mixed_base, sigma_range=sigma_range, clean_ratio=args.clean_ratio
    )

    # Validation Track A: Noisy input (fixed sigma)
    val_noisy = AWGNDataset(lol1_val, sigma_range=(args.val_sigma, args.val_sigma),
                            apply_noise=True)
    # Validation Track B: Clean input (regression check)
    val_clean = AWGNDataset(lol1_val, sigma_range=(0, 0), apply_noise=False)

    print(f"\nModel: dim={args.dim}, num_blocks={args.num_blocks}")
    print(f"AWGN sigma range: [{args.sigma_min}, {args.sigma_max}]")
    print(f"Clean/Noisy ratio: {args.clean_ratio:.0%} / {1-args.clean_ratio:.0%}")
    print(f"Total training images: {len(mixed_train)}")
    print(f"Validation sigma (Track A): {args.val_sigma}\n")

    train_loader = DataLoader(mixed_train, batch_size=args.batch_size,
                              shuffle=True, num_workers=4)
    val_noisy_loader = DataLoader(val_noisy, batch_size=1,
                                  shuffle=False, num_workers=2)
    val_clean_loader = DataLoader(val_clean, batch_size=1,
                                  shuffle=False, num_workers=2)

    # -- Model (scaled up) --
    model = UAVNightVisionNet(in_channels=3, dim=args.dim, num_blocks=args.num_blocks)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    # -- Loss function with VGG perceptual --
    criterion = AWGNPerceptualTotalLoss()
    print("Loss: AWGNPerceptualTotalLoss (Charbonnier + SSIM + VGG + Freq + Exp + Col + Sat + Smooth)")

    # -- Training --
    print("\n" + "=" * 60)
    print(f"  V11 Training from Scratch")
    print(f"  Epochs: {args.epochs} | LR: {args.lr} | Batch: {args.batch_size}")
    print("=" * 60)

    trainer = UAVTrainer(
        model=model,
        train_loader=train_loader,
        val_loader_1=val_noisy_loader,
        val_loader_2=val_clean_loader,
        device=device,
        lr=args.lr,
        min_lr=args.min_lr,
        epochs=args.epochs,
        save_dir=args.save_dir,
        log_file=os.path.join(args.save_dir, "training_logs.txt"),
        val_freq=args.val_freq,
        save_freq=args.save_freq,
        criterion=criterion,
    )
    trainer.fit()

    print("\n" + "=" * 60)
    print("  V11 PERCEPTUAL TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()

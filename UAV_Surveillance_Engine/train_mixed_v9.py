"""
Training script for UAVNightVisionNet on LOLv1 + LOLv2 combined.

Usage:
    python train_mixed_v9.py
"""

import os
import argparse
import torch
from torch.utils.data import DataLoader
from drone_vision_core import UAVNightVisionNet, UAVImageDataset, UAVTrainer
from drone_vision_core.data.dataset import MixedWeightedDataset


def main():
    parser = argparse.ArgumentParser(description="Train UAV Night Vision (Mixed LOLv1+LOLv2)")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--num_epochs", type=int, default=600)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--save_dir", type=str, default="experiments/uav_v9_mixed")
    parser.add_argument("--val_freq", type=int, default=10)
    parser.add_argument("--save_freq", type=int, default=50)
    args = parser.parse_args()

    log_file = os.path.join(args.save_dir, "training_logs.txt")
    os.makedirs(args.save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize model (fresh weights — col_weight is now fixed at 0.02)
    model = UAVNightVisionNet(in_channels=3, dim=64, num_blocks=6)

    # Auto-resume if previous training was interrupted
    emergency_path = os.path.join(args.save_dir, "emergency_backup_powercut.pth")
    best_path = os.path.join(args.save_dir, "best_uav_net.pth")

    if os.path.exists(emergency_path):
        print(f"POWER CUT RECOVERY: Resuming from {emergency_path}")
        model.load_state_dict(torch.load(emergency_path, map_location=device))
    elif os.path.exists(best_path):
        print(f"Resuming from {best_path}")
        model.load_state_dict(torch.load(best_path, map_location=device))
    else:
        print("Starting fresh training from random initialization.")

    # ── LOLv1 Dataset ──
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

    # ── LOLv2 Dataset ──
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

    # ── Mixed training dataset (60% LOLv1 + 40% LOLv2) ──
    # LOLv1 gets slightly higher weight since it's the primary benchmark
    mixed_train = MixedWeightedDataset(
        datasets=[lol1_train, lol2_train],
        weights=[0.6, 0.4]
    )
    print(f"Mixed Train total: {len(mixed_train)} images")

    train_loader = DataLoader(mixed_train, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader_1 = DataLoader(lol1_val, batch_size=1, shuffle=False, num_workers=2)
    val_loader_2 = DataLoader(lol2_val, batch_size=1, shuffle=False, num_workers=2)

    trainer = UAVTrainer(
        model=model,
        train_loader=train_loader,
        val_loader_1=val_loader_1,
        val_loader_2=val_loader_2,
        device=device,
        lr=args.lr,
        min_lr=args.min_lr,
        epochs=args.num_epochs,
        save_dir=args.save_dir,
        log_file=log_file,
        val_freq=args.val_freq,
        save_freq=args.save_freq,
    )

    trainer.fit()


if __name__ == "__main__":
    main()

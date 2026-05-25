"""
Training script for UAVNightVisionNet.

Usage:
    python train_uav.py --save_dir experiments/uav_v8_fixed
"""

import os
import argparse
import torch
from torch.utils.data import DataLoader
from drone_vision_core import UAVNightVisionNet, UAVImageDataset, UAVTrainer


def main():
    parser = argparse.ArgumentParser(description="Train UAV Night Vision Model")
    parser.add_argument("--data_dir", type=str, default="./data/LOLv1/Train")
    parser.add_argument("--val_dir", type=str, default="./data/LOLv1/Test")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--num_epochs", type=int, default=600)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--min_lr", type=float, default=1e-6)
    parser.add_argument("--save_dir", type=str, default="experiments/uav_v8_fixed")
    parser.add_argument("--val_freq", type=int, default=10)
    parser.add_argument("--save_freq", type=int, default=50)
    args = parser.parse_args()

    log_file = os.path.join(args.save_dir, "training_logs.txt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize model (fresh weights — new architecture)
    model = UAVNightVisionNet(in_channels=3, dim=64, num_blocks=6)

    # Auto-resume from previous checkpoint if it exists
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

    # Data paths
    train_low = os.path.join(args.data_dir, "input")
    train_high = os.path.join(args.data_dir, "target")
    val_low = os.path.join(args.val_dir, "input")
    val_high = os.path.join(args.val_dir, "target")

    os.makedirs(args.save_dir, exist_ok=True)

    train_dataset = UAVImageDataset(train_low, train_high, patch_size=args.patch_size, is_train=True)
    val_dataset = UAVImageDataset(val_low, val_high, patch_size=args.patch_size, is_train=False)

    print(f"Train: {len(train_dataset)} images | Val: {len(val_dataset)} images")

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=2)

    trainer = UAVTrainer(
        model=model,
        train_loader=train_loader,
        val_loader_1=val_loader,
        val_loader_2=None,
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

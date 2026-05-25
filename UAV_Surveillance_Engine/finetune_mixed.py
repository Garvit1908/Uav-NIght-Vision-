"""
Safe Fine-Tuning Script — LOLv1 + LOLv2 Mixed Training

Loads existing best checkpoint and fine-tunes on both datasets
simultaneously using MixedWeightedDataset. Uses low learning rate
and dual-validation to ensure NO degradation on LOLv1.
"""
import os
import shutil
import argparse
import torch
from torch.utils.data import DataLoader
from drone_vision_core import UAVNightVisionNet, UAVImageDataset, UAVTrainer
from drone_vision_core.data.dataset import MixedWeightedDataset


def main():
    parser = argparse.ArgumentParser(description="Safe Fine-Tune: LOLv1 + LOLv2 Mixed")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--num_epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=5e-5,
                        help="Low LR for fine-tuning (1/4 of original)")
    parser.add_argument("--min_lr", type=float, default=1e-7)
    parser.add_argument("--lolv1_weight", type=float, default=0.5,
                        help="Sampling weight for LOLv1 (0.5 = equal)")
    parser.add_argument("--lolv2_weight", type=float, default=0.5,
                        help="Sampling weight for LOLv2 (0.5 = equal)")
    parser.add_argument("--save_dir", type=str, default="experiments/uav_v8_mixed")
    parser.add_argument("--val_freq", type=int, default=5)
    parser.add_argument("--save_freq", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    #Initialize Model with EXISTING weights 
    model = UAVNightVisionNet(in_channels=3, dim=64, num_blocks=6)

    # Load the best checkpoint from previous training
    prev_best = "experiments/uav_v8_fixed/best_uav_net.pth"
    if os.path.exists(prev_best):
        model.load_state_dict(torch.load(prev_best, map_location=device))
        print(f"[OK] Loaded existing best model from {prev_best}")
    else:
        print("WARNING: No previous checkpoint found! Starting fresh to avoid corrupted weights.")

    # ─── Create a safety backup of the current best ─────────────────
    os.makedirs(args.save_dir, exist_ok=True)
    backup_path = os.path.join(args.save_dir, "pre_finetune_backup.pth")
    if os.path.exists(prev_best):
        shutil.copy2(prev_best, backup_path)
        print(f"[OK] Safety backup saved to {backup_path}")

    # ─── Dataset 1: LOLv1 ───────────────────────────────────────────
    lolv1_train = UAVImageDataset(
        low_dir="./data/LOLv1/Train/input",
        high_dir="./data/LOLv1/Train/target",
        patch_size=args.patch_size,
        is_train=True
    )
    lolv1_val = UAVImageDataset(
        low_dir="./data/LOLv1/Test/input",
        high_dir="./data/LOLv1/Test/target",
        patch_size=args.patch_size,
        is_train=False
    )
    print(f"[OK] LOLv1: {len(lolv1_train)} train, {len(lolv1_val)} val")

    # ─── Dataset 2: LOLv2 Real Captured ─────────────────────────────
    lolv2_train = UAVImageDataset(
        low_dir="./data/LOLv2/Real_captured/train/low",
        high_dir="./data/LOLv2/Real_captured/train/high",
        patch_size=args.patch_size,
        is_train=True
    )
    lolv2_val = UAVImageDataset(
        low_dir="./data/LOLv2/Real_captured/test/low",
        high_dir="./data/LOLv2/Real_captured/test/high",
        patch_size=args.patch_size,
        is_train=False
    )
    print(f"[OK] LOLv2: {len(lolv2_train)} train, {len(lolv2_val)} val")

    # ─── Mixed Training Dataset (prevents catastrophic forgetting) ──
    mixed_train = MixedWeightedDataset(
        datasets=[lolv1_train, lolv2_train],
        weights=[args.lolv1_weight, args.lolv2_weight]
    )
    print(f"[OK] Mixed dataset: {len(mixed_train)} total samples")
    print(f"  Sampling: LOLv1={args.lolv1_weight:.0%}, LOLv2={args.lolv2_weight:.0%}")

    # ─── DataLoaders ────────────────────────────────────────────────
    train_loader = DataLoader(
        mixed_train, batch_size=args.batch_size,
        shuffle=True, num_workers=4, pin_memory=True
    )
    val_loader_1 = DataLoader(lolv1_val, batch_size=1, shuffle=False, num_workers=2)
    val_loader_2 = DataLoader(lolv2_val, batch_size=1, shuffle=False, num_workers=2)

    # ─── Trainer with Dual Validation ───────────────────────────────
    log_file = os.path.join(args.save_dir, "training_logs.txt")

    trainer = UAVTrainer(
        model=model,
        train_loader=train_loader,
        val_loader_1=val_loader_1,   # Monitor LOLv1 (must not degrade!)
        val_loader_2=val_loader_2,   # Monitor LOLv2 (should improve)
        device=device,
        lr=args.lr,
        min_lr=args.min_lr,
        epochs=args.num_epochs,
        save_dir=args.save_dir,
        log_file=log_file,
        val_freq=args.val_freq,
        save_freq=args.save_freq
    )

    print(f"\n{'='*60}")
    print(f"  SAFE FINE-TUNING CONFIG")
    print(f"  LR: {args.lr} (low — fine-tuning mode)")
    print(f"  Epochs: {args.num_epochs}")
    print(f"  Datasets: LOLv1({args.lolv1_weight:.0%}) + LOLv2({args.lolv2_weight:.0%})")
    print(f"  Val: LOLv1 (primary) + LOLv2 (secondary)")
    print(f"  Saves: Only when LOLv1 val improves")
    print(f"  Backup: {backup_path}")
    print(f"{'='*60}\n")

    trainer.fit()


if __name__ == "__main__":
    main()

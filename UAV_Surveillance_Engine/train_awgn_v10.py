"""
Training script for UAVNightVisionNet V10 - AWGN Channel Degradation.

Two-phase fine-tuning from V9 weights:
  Phase 1 (200 epochs): Freeze light_estimator, train refinement + decoder
  Phase 2 (200 epochs): Unfreeze everything, full fine-tune at lower LR

Pipeline:
  LOLv1/LOLv2 low-light input + AWGN(sigma in [15,50]) -> model -> compare vs clean GT

Usage:
    python train_awgn_v10.py
    python train_awgn_v10.py --phase1_epochs 200 --phase2_epochs 200
"""

import os
import shutil
import argparse
import torch
from torch.utils.data import DataLoader
from drone_vision_core import (
    UAVNightVisionNet, UAVImageDataset, UAVTrainer,
    AWGNDataset, AWGNTotalLoss,
)
from drone_vision_core.data.dataset import MixedWeightedDataset


def main():
    parser = argparse.ArgumentParser(description="Train UAV Night Vision V10 (AWGN)")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--patch_size", type=int, default=128)
    parser.add_argument("--phase1_epochs", type=int, default=200)
    parser.add_argument("--phase2_epochs", type=int, default=200)
    parser.add_argument("--phase1_lr", type=float, default=5e-5)
    parser.add_argument("--phase2_lr", type=float, default=1e-5)
    parser.add_argument("--min_lr", type=float, default=1e-7)
    parser.add_argument("--sigma_min", type=float, default=15)
    parser.add_argument("--sigma_max", type=float, default=50)
    parser.add_argument("--val_sigma", type=float, default=25,
                        help="Fixed sigma for noisy validation track")
    parser.add_argument("--save_dir", type=str, default="experiments/uav_v10_awgn")
    parser.add_argument("--v9_weights", type=str,
                        default="experiments/uav_v9_mixed/best_uav_net.pth")
    parser.add_argument("--val_freq", type=int, default=10)
    parser.add_argument("--save_freq", type=int, default=50)
    parser.add_argument("--skip_phase1", action="store_true",
                        help="Skip Phase 1 (if already completed)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ── Validate V9 weights exist ───────────────────────────────────────
    if not os.path.exists(args.v9_weights):
        print(f"ERROR: V9 weights not found at {args.v9_weights}")
        print("Please ensure V9 training is complete before running V10.")
        return
    print(f"V9 checkpoint: {args.v9_weights}")

    # ── Directories ─────────────────────────────────────────────────────
    phase1_dir = os.path.join(args.save_dir, "phase1")
    phase2_dir = os.path.join(args.save_dir, "phase2")
    os.makedirs(phase1_dir, exist_ok=True)
    os.makedirs(phase2_dir, exist_ok=True)

    # ── Datasets ────────────────────────────────────────────────────────
    # LOLv1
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
    # LOLv2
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

    # ── Mixed training dataset (60% LOLv1 + 40% LOLv2) ─────────────────
    mixed_train = MixedWeightedDataset(
        datasets=[lol1_train, lol2_train],
        weights=[0.6, 0.4]
    )

    # ── Wrap with AWGN ──────────────────────────────────────────────────
    sigma_range = (args.sigma_min, args.sigma_max)
    awgn_train = AWGNDataset(mixed_train, sigma_range=sigma_range, apply_noise=True)

    # Validation Track A: Noisy input (fixed sigma for consistent metrics)
    val_noisy = AWGNDataset(lol1_val, sigma_range=(args.val_sigma, args.val_sigma),
                            apply_noise=True)
    # Validation Track B: Clean input (regression check - no AWGN)
    val_clean = AWGNDataset(lol1_val, sigma_range=(0, 0), apply_noise=False)

    print(f"\nAWGN Training sigma range: [{args.sigma_min}, {args.sigma_max}]")
    print(f"Validation sigma (Track A): {args.val_sigma}")
    print(f"Mixed Train + AWGN total: {len(awgn_train)} images\n")

    train_loader = DataLoader(awgn_train, batch_size=args.batch_size,
                              shuffle=True, num_workers=4)
    val_noisy_loader = DataLoader(val_noisy, batch_size=1,
                                  shuffle=False, num_workers=2)
    val_clean_loader = DataLoader(val_clean, batch_size=1,
                                  shuffle=False, num_workers=2)

    # ── Loss function ───────────────────────────────────────────────────
    criterion = AWGNTotalLoss()

    # ════════════════════════════════════════════════════════════════════
    # PHASE 1: Freeze light_estimator, fine-tune refinement + decoder
    # ════════════════════════════════════════════════════════════════════
    phase1_best = os.path.join(phase1_dir, "best_uav_net.pth")

    if not args.skip_phase1:
        print("=" * 60)
        print("  PHASE 1: Frozen Light Estimator Fine-Tuning")
        print(f"  Epochs: {args.phase1_epochs} | LR: {args.phase1_lr}")
        print("=" * 60)

        model = UAVNightVisionNet(in_channels=3, dim=64, num_blocks=6)

        # Load V9 weights
        v9_state = torch.load(args.v9_weights, map_location=device)
        model.load_state_dict(v9_state)
        print("Loaded V9 weights successfully.")

        # Freeze light estimator
        frozen_count = 0
        for param in model.light_estimator.parameters():
            param.requires_grad = False
            frozen_count += param.numel()
        total_params = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Parameters — Total: {total_params:,} | Frozen: {frozen_count:,} | "
              f"Trainable: {trainable:,}")

        trainer_p1 = UAVTrainer(
            model=model,
            train_loader=train_loader,
            val_loader_1=val_noisy_loader,
            val_loader_2=val_clean_loader,
            device=device,
            lr=args.phase1_lr,
            min_lr=args.min_lr,
            epochs=args.phase1_epochs,
            save_dir=phase1_dir,
            log_file=os.path.join(phase1_dir, "training_logs.txt"),
            val_freq=args.val_freq,
            save_freq=args.save_freq,
            criterion=criterion,
        )
        trainer_p1.fit()
        print("\n Phase 1 complete!\n")
    else:
        print("Skipping Phase 1 (--skip_phase1 flag set)")
        if not os.path.exists(phase1_best):
            print(f"ERROR: Phase 1 best weights not found at {phase1_best}")
            print("Cannot skip Phase 1 without completed weights.")
            return

    # ════════════════════════════════════════════════════════════════════
    # PHASE 2: Unfreeze everything, full fine-tune at lower LR
    # ════════════════════════════════════════════════════════════════════
    print("=" * 60)
    print("  PHASE 2: Full Model Fine-Tuning")
    print(f"  Epochs: {args.phase2_epochs} | LR: {args.phase2_lr}")
    print("=" * 60)

    model = UAVNightVisionNet(in_channels=3, dim=64, num_blocks=6)

    # Load Phase 1 best weights
    p1_state = torch.load(phase1_best, map_location=device)
    model.load_state_dict(p1_state)
    print("Loaded Phase 1 best weights.")

    # Ensure everything is unfrozen
    for param in model.parameters():
        param.requires_grad = True
    total_params = sum(p.numel() for p in model.parameters())
    print(f"All {total_params:,} parameters are trainable.")

    trainer_p2 = UAVTrainer(
        model=model,
        train_loader=train_loader,
        val_loader_1=val_noisy_loader,
        val_loader_2=val_clean_loader,
        device=device,
        lr=args.phase2_lr,
        min_lr=args.min_lr,
        epochs=args.phase2_epochs,
        save_dir=phase2_dir,
        log_file=os.path.join(phase2_dir, "training_logs.txt"),
        val_freq=args.val_freq,
        save_freq=args.save_freq,
        criterion=criterion,
    )
    trainer_p2.fit()

    # ── Copy final best to main experiment directory ────────────────────
    phase2_best = os.path.join(phase2_dir, "best_uav_net.pth")
    final_best = os.path.join(args.save_dir, "best_uav_net.pth")
    if os.path.exists(phase2_best):
        shutil.copy2(phase2_best, final_best)
        print(f"\n Final V10 model saved to: {final_best}")
    else:
        print("\n WARNING: Phase 2 best model not found.")

    print("\n" + "=" * 60)
    print("  V10 AWGN TRAINING COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()

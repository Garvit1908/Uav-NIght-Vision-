# Mixed Dataset Training Guide

## Overview

This guide explains how to use the mixed dataset training pipeline to train
the UAV Night Vision model across multiple low-light datasets simultaneously.

## Mixed Data Loading with MixedWeightedDataset

The `MixedWeightedDataset` class in `drone_vision_core/data/dataset.py` combines
multiple datasets with configurable sampling weights:

```python
from drone_vision_core import UAVImageDataset, MixedWeightedDataset

lol_v1 = UAVImageDataset("data/LOLv1/Train/input", "data/LOLv1/Train/target")
visdrone = UAVImageDataset("data/UAV_Night_DET/train/LQ", "data/UAV_Night_DET/train/GT")

mixed = MixedWeightedDataset(
    datasets=[lol_v1, visdrone],
    weights=[0.4, 0.6]   # 40% indoor, 60% aerial
)
```

## Loss Function Pipeline

The training uses a composite loss defined in `drone_vision_core/models/losses.py`:

| Loss | Weight | Purpose |
|------|--------|---------|
| L1 Loss | 1.0 | Primary pixel-level reconstruction |
| Exposure Control | 0.3 | Regional brightness targeting with center-weighting |
| Color Constancy | 0.05 | Gray-world color balance enforcement |
| Saturation Aware | 0.05 | Sky-protected over-enhancement penalty |

## Dual Validation Pipeline

The `UAVTrainer` in `drone_vision_core/engine/trainer.py` supports dual-validation
to monitor performance on two datasets simultaneously, preventing catastrophic
forgetting across different camera sensors.

```python
trainer = UAVTrainer(
    model=model,
    train_loader=train_loader,
    val_loader_1=lol_val_loader,    # Indoor validation
    val_loader_2=drone_val_loader,  # Aerial validation
    device=device,
    val_freq=10
)
```

## Quick Start

### Step 1: Prepare Datasets

```
data/
├── LOLv1/
│   ├── Train/
│   │   ├── input/
│   │   └── target/
│   └── Test/
│       ├── input/
│       └── target/
└── UAV_Night_DET/
    └── train/
        ├── LQ/
        └── GT/
```

### Step 2: Run Training

```bash
python train_uav.py --data_dir ./data/LOLv1/Train --num_epochs 600
```

### Step 3: Monitor Training

Use the training monitor for real-time health checks:

```bash
python scripts/monitor_training.py --root . --interval 30
```

Key metrics to watch:
- `Train Loss` — should decrease steadily
- `Val L1` — should decrease
- `Val PSNR` — target > 19 dB

## Troubleshooting

### PSNR not improving
1. Increase learning rate (try `--lr 5e-4`)
2. Increase model capacity (`dim=64, num_blocks=6`)
3. Check data pairing — LQ/GT filenames must match

### Color artifacts
1. Increase color constancy loss weight
2. Verify data preprocessing consistency across datasets

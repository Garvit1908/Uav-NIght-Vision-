# UAV Surveillance Engine

Low-light image enhancement and object detection system for unmanned aerial vehicle (UAV) surveillance.

## Overview

UAV Surveillance Engine enhances degraded night-time drone footage to improve
downstream object detection (pedestrian & vehicle). The pipeline processes
raw low-light aerial frames through a learned enhancement model, then feeds
the result to a YOLOv8 detector for real-time surveillance.

## Project Structure

```
UAV_Surveillance_Engine/
├── drone_vision_core/           # Core ML package
│   ├── models/
│   │   ├── uav_net.py           # UAVNightVisionNet architecture
│   │   └── losses.py            # Composite loss functions
│   ├── data/
│   │   └── dataset.py           # UAVImageDataset, MixedWeightedDataset
│   └── engine/
│       └── trainer.py           # UAVTrainer with dual-validation
├── train_uav.py                 # Training entry point
├── eval_detector_lift.py        # Detection-lift evaluation (mAP before/after)
├── generate_samples.py          # Visual comparison generator
├── uav_live_detect.py           # Real-time enhancement + YOLOv8 bridge
├── app.py                       # Gradio web demo
├── uav_image_ui.py              # Lightweight image UI
└── scripts/
    ├── build_uav_night_pairs.py # VisDrone → synthetic night pair generator
    └── monitor_training.py      # Training health monitor
```

## Dataset Build

Place VisDrone2019-DET under `data/VisDrone2019-DET`, then run:

```bash
python scripts/build_uav_night_pairs.py
```

The generated restoration pairs are written to `data/UAV_Night_DET/train/{LQ,GT}`.

## Training

```bash
python train_uav.py --data_dir ./data/LOLv1/Train --val_dir ./data/LOLv1/Test --num_epochs 600
```

Uses AdamW optimizer, cosine annealing LR, and a composite loss pipeline
(L1 + Exposure Control + Color Constancy + Saturation Aware).

## Evaluation

```bash
python eval_detector_lift.py --checkpoint experiments/uav_v7_mixed/best_uav_net.pth
```

Measures YOLOv8 detection mAP on raw vs. enhanced frames to quantify
the surveillance-quality improvement.

## Live Detection

```bash
python uav_live_detect.py --checkpoint experiments/uav_v7_mixed/best_uav_net.pth --source 0
```

Real-time enhancement + YOLOv8 detection with UAV-class labels (Pedestrian, Vehicle).

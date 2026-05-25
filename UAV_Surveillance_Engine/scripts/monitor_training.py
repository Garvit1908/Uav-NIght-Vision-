# UAV_Surveillance_Engine | Specialized Aerial Low-Light Enhancement.
"""Lightweight supervisor for UAV_Surveillance_Engine training runs."""

from __future__ import annotations

import argparse
import math
import re
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


LOSS_RE = re.compile(r"(l_pix|l_color_constancy|l_exposure_control)\s*[:=]\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)", re.I)
BAD_RE = re.compile(r"\b(nan|inf|out of memory|cuda error|runtimeerror)\b", re.I)


def append_line(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {message}"
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def iter_log_files(root: Path) -> list[Path]:
    patterns = ["*.log", "*.txt"]
    files: list[Path] = []
    for base in [root / "logs", root / "experiments"]:
        if not base.exists():
            continue
        for pattern in patterns:
            files.extend(base.rglob(pattern))
    return sorted(set(files), key=lambda p: p.stat().st_mtime, reverse=True)


def scan_logs(files: list[Path], offsets: dict[Path, int], history: list[float], alert_log: Path) -> None:
    for path in files:
        try:
            size = path.stat().st_size
            offset = offsets.get(path, 0)
            if offset > size:
                offset = 0
            with path.open("r", encoding="utf-8", errors="ignore") as handle:
                handle.seek(offset)
                chunk = handle.read()
                offsets[path] = handle.tell()
        except OSError:
            continue

        for line in chunk.splitlines():
            if BAD_RE.search(line):
                append_line(alert_log, f"ALERT in {path}: {line.strip()} | Suggested fallback: GT_size=96 or batch_size_per_gpu=1")
            for name, value_text in LOSS_RE.findall(line):
                value = float(value_text)
                if not math.isfinite(value):
                    append_line(alert_log, f"ALERT {name} became non-finite in {path}: {line.strip()}")
                if name.lower() == "l_pix":
                    if history:
                        baseline = float(np.median(history[-20:]))
                        if baseline > 0 and value > max(2.5 * baseline, baseline + 0.25):
                            append_line(alert_log, f"ALERT l_pix spike {baseline:.5f} -> {value:.5f}. Consider GT_size=96 or batch_size_per_gpu=1.")
                    history.append(value)


def image_stats(path: Path) -> dict[str, float] | None:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    image_f = image.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return {
        "mean": float(image_f.mean()),
        "sat_ratio": float((image_f >= 0.98).mean()),
        "dark_ratio": float((image_f <= 0.02).mean()),
        "color_spread": float(np.abs(image_f.mean(axis=(0, 1)) - image_f.mean()).mean()),
        "sharpness": float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()),
        "hsv_sat": float(hsv[:, :, 1].mean() / 255.0),
    }


def audit_visuals(root: Path, seen: set[Path], alert_log: Path) -> None:
    exp_root = root / "experiments"
    if not exp_root.exists():
        return
    images = sorted(
        [p for p in exp_root.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}],
        key=lambda p: p.stat().st_mtime,
    )
    for path in images:
        if path in seen:
            continue
        seen.add(path)
        stats = image_stats(path)
        if not stats:
            append_line(alert_log, f"VISUAL ALERT unreadable validation image: {path}")
            continue
        notes = []
        if stats["sat_ratio"] > 0.08:
            notes.append("possible highlight clipping")
        if stats["color_spread"] > 0.12:
            notes.append("possible color cast")
        if stats["dark_ratio"] > 0.35:
            notes.append("under-enhanced dark regions")
        if notes:
            append_line(alert_log, f"VISUAL AUDIT {path}: {', '.join(notes)} | stats={stats}")
        else:
            append_line(alert_log, f"VISUAL AUDIT {path}: stable enhancement/color balance | stats={stats}")


def checkpoint_watch(root: Path, seen: set[Path], alert_log: Path) -> None:
    exp_root = root / "experiments"
    if not exp_root.exists():
        return
    for path in sorted(exp_root.rglob("*.pth"), key=lambda p: p.stat().st_mtime):
        if path in seen:
            continue
        seen.add(path)
        append_line(alert_log, f"CHECKPOINT detected: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--interval", type=float, default=30.0)
    parser.add_argument("--alert-log", type=Path, default=Path("logs/monitor_alerts.log"))
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    alert_log = root / args.alert_log
    offsets: dict[Path, int] = {}
    loss_history: list[float] = []
    seen_visuals: set[Path] = set()
    seen_checkpoints: set[Path] = set()

    append_line(alert_log, f"Monitor started for {root}")
    while True:
        scan_logs(iter_log_files(root), offsets, loss_history, alert_log)
        checkpoint_watch(root, seen_checkpoints, alert_log)
        audit_visuals(root, seen_visuals, alert_log)
        if args.once:
            break
        time.sleep(args.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

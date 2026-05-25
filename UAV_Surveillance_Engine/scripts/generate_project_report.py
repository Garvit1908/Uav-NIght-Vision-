# UAV_Surveillance_Engine | Specialized Aerial Low-Light Enhancement.
"""Generate a markdown report summary from training and detector metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_json(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector-json", type=Path, default=Path("reports/detector_lift.json"))
    parser.add_argument("--psnr", type=float, default=None)
    parser.add_argument("--ssim", type=float, default=None)
    parser.add_argument("--output", type=Path, default=Path("reports/IIIT_Kota_Project_Report_Summary.md"))
    args = parser.parse_args()

    detector = load_json(args.detector_json)
    baseline = detector.get("baseline", {})
    proposed = detector.get("proposed", {})
    lift = detector.get("lift", {})

    lines = [
        "# UAV Surveillance Engine Project Summary",
        "",
        "## Objective",
        "Improve low-light UAV surveillance frames so downstream pedestrian and vehicle detection is more reliable at night.",
        "",
        "## Methodology",
        "The project uses a refactored transformer-based enhancement network, `UAV_Enhancer_Core`, trained on VisDrone-derived synthetic night pairs generated with gamma darkening and sensor-noise simulation.",
        "",
        "## Metrics",
        f"- PSNR: {args.psnr if args.psnr is not None else 'pending final validation'}",
        f"- SSIM: {args.ssim if args.ssim is not None else 'pending final validation'}",
        f"- YOLOv8 baseline mAP50: {baseline.get('map50', 'pending')}",
        f"- YOLOv8 proposed mAP50: {proposed.get('map50', 'pending')}",
        f"- YOLOv8 mAP50 lift: {lift.get('map50', 'pending')}",
        f"- YOLOv8 mAP50-95 lift: {lift.get('map50_95', 'pending')}",
        "",
        "## Future Scope",
        "Optimize the enhancement model for ONNX/TensorRT edge deployment and extend the perception stack toward coordinated multi-UAV surveillance.",
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

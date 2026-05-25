# UAV_Surveillance_Engine | Specialized Aerial Low-Light Enhancement.
"""Build UAV_Night_DET image restoration pairs from VisDrone2019-DET images."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def find_visdrone_root(data_root: Path) -> Path:
    candidates = []
    for path in data_root.rglob("*"):
        if path.is_dir() and "visdrone2019" in path.name.lower() and "det" in path.name.lower():
            candidates.append(path)
    for candidate in [data_root / "VisDrone2019-DET", *candidates]:
        if candidate.exists() and (candidate.name.lower() == "images" or list(candidate.rglob("images"))):
            return candidate
    raise FileNotFoundError(
        f"VisDrone2019-DET was not found under {data_root}. "
        "Place the dataset in data/VisDrone2019-DET or pass --visdrone-root."
    )


def collect_images(visdrone_root: Path, split: str) -> list[Path]:
    if visdrone_root.name.lower() == "images":
        return sorted(p for p in visdrone_root.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)

    split_markers = [split.lower()]
    if split == "train":
        split_markers.append("train")
    image_paths = []
    for image_dir in visdrone_root.rglob("images"):
        marker = image_dir.parent.name.lower()
        if any(token in marker for token in split_markers):
            image_paths.extend(
                p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS
            )
    if not image_paths:
        image_paths = [
            p for p in visdrone_root.rglob("*")
            if p.suffix.lower() in IMAGE_EXTENSIONS and "images" in str(p.parent).lower()
        ]
    return sorted(image_paths)


def synthesize_low_light(
        image_bgr: np.ndarray,
        rng: np.random.Generator,
        gamma: float | None = None,
        poisson_scale: float | None = None) -> np.ndarray:
    image = image_bgr.astype(np.float32) / 255.0
    gamma = 4.0 if gamma is None else float(gamma)
    low_light = np.power(np.clip(image, 0.0, 1.0), gamma)

    shot_scale = float(poisson_scale or rng.uniform(18.0, 30.0))
    poisson = rng.poisson(np.clip(low_light * shot_scale, 0.0, None)) / shot_scale
    gaussian_sigma = float(rng.uniform(0.006, 0.018))
    gaussian = rng.normal(0.0, gaussian_sigma, size=low_light.shape).astype(np.float32)
    black_level = float(rng.uniform(0.0, 0.018))

    degraded = np.clip(poisson + gaussian - black_level, 0.0, 1.0)
    return (degraded * 255.0 + 0.5).astype(np.uint8)


def copy_annotations(visdrone_root: Path, output_root: Path, split: str) -> None:
    annotation_targets = []
    for ann_dir in visdrone_root.rglob("annotations"):
        if split.lower() in ann_dir.parent.name.lower():
            annotation_targets.append(ann_dir)
    if not annotation_targets:
        return
    dst_root = output_root / split / "annotations"
    dst_root.mkdir(parents=True, exist_ok=True)
    for ann_dir in annotation_targets:
        for ann_file in ann_dir.rglob("*.txt"):
            shutil.copy2(ann_file, dst_root / ann_file.name)


def build_pairs(
        visdrone_root: Path,
        output_root: Path,
        split: str,
        seed: int,
        limit: int | None,
        gamma: float | None,
        clean_output: bool) -> dict:
    rng = np.random.default_rng(seed)
    image_paths = collect_images(visdrone_root, split)
    if limit:
        image_paths = image_paths[:limit]
    if not image_paths:
        raise FileNotFoundError(f"No VisDrone images found for split '{split}' in {visdrone_root}")

    lq_dir = output_root / split / "LQ"
    gt_dir = output_root / split / "GT"
    if clean_output:
        shutil.rmtree(lq_dir, ignore_errors=True)
        shutil.rmtree(gt_dir, ignore_errors=True)
    lq_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    written = 0
    failures = []
    for image_path in image_paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            failures.append(str(image_path))
            continue
        rel_name = image_path.name
        lq_image = synthesize_low_light(image, rng, gamma=gamma)
        lq_ok = cv2.imwrite(str(lq_dir / rel_name), lq_image)
        gt_ok = cv2.imwrite(str(gt_dir / rel_name), image)
        if lq_ok and gt_ok:
            written += 1
        else:
            failures.append(str(image_path))

    copy_annotations(visdrone_root, output_root, split)
    return {
        "visdrone_root": str(visdrone_root),
        "output_root": str(output_root),
        "split": split,
        "pairs_written": written,
        "gamma": gamma,
        "failed_reads": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--visdrone-root", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=Path("data/UAV_Night_DET"))
    parser.add_argument("--split", default="train")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=4.0)
    parser.add_argument("--clean-output", action="store_true")
    args = parser.parse_args()

    visdrone_root = args.visdrone_root or find_visdrone_root(args.data_root)
    summary = build_pairs(
        visdrone_root, args.output_root, args.split,
        args.seed, args.limit, args.gamma, args.clean_output)

    log_path = args.output_root / "build_summary.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

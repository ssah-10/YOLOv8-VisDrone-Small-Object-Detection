#!/usr/bin/env python3
"""inspect_dataset.py - read-only inspection of a downloaded VisDrone dataset.

Reports, WITHOUT modifying anything:
  * which splits exist, their image counts, annotation format and location
  * images without annotation files / annotation files without images
  * image resolutions and EXIF-rotated images (sampled)
  * raw category histogram (including ignored regions = 0 and others = 11)
  * annotation rows with score 0 (ignored by the official protocol), malformed rows
  * object-size distribution (COCO small/medium/large, in original pixels)
  * objects per image (crowding)
  * leakage check: filename overlap between splits
  * any dataset yaml found (class-name order)

Usage:
    python scripts/inspect_dataset.py --source-root /path/to/VisDrone

Outputs:
    results/dataset/inspection.json
    results/dataset/inspect_dataset.log
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean, median
from typing import Dict, List

from PIL import Image

from common import (DATASET_RESULTS_DIR, NUM_CLASSES, RAW_IGNORED_REGION, RAW_OTHERS, SEED,
                    VISDRONE_CLASSES, SplitSource, discover_splits, find_source_yaml,
                    get_logger, list_images, load_source_class_names, parse_visdrone_row,
                    progress, save_json)

SMALL_AREA = 32 ** 2     # COCO definition (pixels^2)
MEDIUM_AREA = 96 ** 2


def size_bucket(area: float) -> str:
    return "small" if area < SMALL_AREA else "medium" if area < MEDIUM_AREA else "large"


def sample_image_properties(images: List[Path], n: int, seed: int) -> dict:
    """Resolution / EXIF statistics on a deterministic random sample of images."""
    sample = random.Random(seed).sample(images, min(n, len(images)))
    sizes, rotated, unreadable = Counter(), 0, []
    widths, heights = [], []
    for p in progress(sample, "image sizes"):
        try:
            with Image.open(p) as im:
                w, h = im.size
                sizes[f"{w}x{h}"] += 1
                widths.append(w)
                heights.append(h)
                if im.getexif().get(274, 1) != 1:  # EXIF Orientation tag
                    rotated += 1
        except Exception as exc:  # corrupt image
            unreadable.append(f"{p.name}: {exc}")
    return {
        "sampled": len(sample),
        "min_wh": [min(widths), min(heights)] if widths else None,
        "max_wh": [max(widths), max(heights)] if widths else None,
        "top_resolutions": sizes.most_common(5),
        "exif_rotated_in_sample": rotated,
        "unreadable_in_sample": unreadable,
    }


def scan_raw_annotations(files: List[Path]) -> dict:
    cat_counts, buckets = Counter(), Counter()
    score0 = malformed = 0
    per_image: List[int] = []
    for f in progress(files, "raw annotations"):
        n_valid = 0
        for line in f.read_text(errors="ignore").splitlines():
            if not line.strip():
                continue
            row = parse_visdrone_row(line)
            if row is None:
                malformed += 1
                continue
            x, y, w, h, score, cat = row
            cat_counts[cat] += 1
            if score == 0:
                score0 += 1
            if 1 <= cat <= NUM_CLASSES and score != 0:
                n_valid += 1
                buckets[size_bucket(w * h)] += 1
        per_image.append(n_valid)
    names = {RAW_IGNORED_REGION: "ignored-region", RAW_OTHERS: "others"}
    names.update({i + 1: n for i, n in enumerate(VISDRONE_CLASSES)})
    return {
        "category_histogram": {f"{c} ({names.get(c, 'UNKNOWN')})": cat_counts[c]
                               for c in sorted(cat_counts)},
        "rows_with_score_0": score0,
        "malformed_rows": malformed,
        "valid_object_size_buckets": dict(buckets),
        "objects_per_image": per_image_stats(per_image),
    }


def scan_yolo_labels(files: List[Path]) -> dict:
    cls_counts, bad = Counter(), Counter()
    per_image: List[int] = []
    for f in progress(files, "yolo labels"):
        n = 0
        for line in f.read_text(errors="ignore").splitlines():
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 5:
                bad["not_5_fields"] += 1
                continue
            try:
                c = int(float(parts[0]))
                cx, cy, w, h = (float(v) for v in parts[1:])
            except ValueError:
                bad["non_numeric"] += 1
                continue
            if not 0 <= c < NUM_CLASSES:
                bad["class_out_of_range"] += 1
            if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
                bad["coord_outside_0_1"] += 1
            if w <= 0 or h <= 0:
                bad["non_positive_size"] += 1
            cls_counts[c] += 1
            n += 1
        per_image.append(n)
    return {"class_id_histogram": dict(sorted(cls_counts.items())),
            "invalid_rows": dict(bad), "objects_per_image": per_image_stats(per_image)}


def per_image_stats(counts: List[int]) -> dict:
    if not counts:
        return {}
    s = sorted(counts)
    return {"mean": round(mean(s), 2), "median": median(s), "max": s[-1],
            "p95": s[int(0.95 * (len(s) - 1))], "images_with_0_objects": sum(c == 0 for c in s),
            "images_with_50_or_more": sum(c >= 50 for c in s)}


def inspect_split(src: SplitSource, size_sample: int, seed: int) -> dict:
    images = list_images(src.images_dir)
    rep = {"split": src.split, "images_dir": str(src.images_dir),
           "annotations_dir": str(src.ann_dir) if src.ann_dir else None,
           "annotation_format": src.fmt, "n_images": len(images)}
    rep["image_properties"] = sample_image_properties(images, size_sample, seed)
    if src.ann_dir is None:
        rep["note"] = "No annotation directory found -> split cannot be used for evaluation."
        return rep
    ann_files = sorted(src.ann_dir.glob("*.txt"))
    img_stems, ann_stems = {p.stem for p in images}, {p.stem for p in ann_files}
    rep["n_annotation_files"] = len(ann_files)
    rep["images_without_annotation"] = len(img_stems - ann_stems)
    rep["annotations_without_image"] = len(ann_stems - img_stems)
    rep["examples_images_without_annotation"] = sorted(img_stems - ann_stems)[:10]
    if src.fmt == "visdrone-raw":
        rep.update(scan_raw_annotations(ann_files))
    elif src.fmt == "yolo":
        rep.update(scan_yolo_labels(ann_files))
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-root", type=Path, required=True, help="Folder holding the downloaded VisDrone data.")
    ap.add_argument("--output-dir", type=Path, default=DATASET_RESULTS_DIR)
    ap.add_argument("--size-sample", type=int, default=300, help="Images sampled for resolution statistics.")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    log = get_logger("inspect", args.output_dir / "inspect_dataset.log")
    root = args.source_root.expanduser()
    if not root.is_dir():
        log.error("Source root does not exist: %s", root)
        return 1

    log.info("Scanning %s", root.resolve())
    splits = discover_splits(root)
    if not splits:
        log.error("No image splits found. Top-level contents of %s:", root)
        for p in sorted(root.iterdir())[:30]:
            log.error("   %s%s", p.name, "/" if p.is_dir() else "")
        return 1

    report: Dict[str, object] = {"source_root": str(root.resolve()), "splits": {}}
    issues: List[str] = []
    for name in ("train", "val", "test-dev", "test-challenge"):
        if name not in splits:
            log.warning("Split '%s' not found.", name)
            continue
        log.info("--- inspecting split: %s (%s)", name, splits[name].fmt)
        rep = inspect_split(splits[name], args.size_sample, args.seed)
        report["splits"][name] = rep
        log.info("   images=%d  annotation_files=%s  format=%s", rep["n_images"],
                 rep.get("n_annotation_files", "-"), rep["annotation_format"])
        if rep.get("images_without_annotation"):
            issues.append(f"{name}: {rep['images_without_annotation']} images without annotation file")
        if rep.get("annotations_without_image"):
            issues.append(f"{name}: {rep['annotations_without_image']} annotation files without image")
        for key in ("category_histogram", "class_id_histogram", "valid_object_size_buckets",
                    "objects_per_image", "invalid_rows"):
            if key in rep:
                log.info("   %s: %s", key, rep[key])
        if rep["image_properties"]["exif_rotated_in_sample"]:
            issues.append(f"{name}: EXIF-rotated images present in sample")
        if rep["image_properties"]["unreadable_in_sample"]:
            issues.append(f"{name}: unreadable images in sample: {rep['image_properties']['unreadable_in_sample'][:3]}")
        if rep.get("malformed_rows"):
            issues.append(f"{name}: {rep['malformed_rows']} malformed annotation rows")

    # ----- leakage: filename overlap between the splits that will be used -----
    stems = {n: {p.stem for p in list_images(splits[n].images_dir)}
             for n in ("train", "val", "test-dev") if n in splits}
    overlaps = {}
    for a, b in combinations(stems, 2):
        ov = stems[a] & stems[b]
        overlaps[f"{a}&{b}"] = len(ov)
        if ov:
            issues.append(f"LEAKAGE: {len(ov)} filenames shared between {a} and {b}, e.g. {sorted(ov)[:3]}")
    report["filename_overlap_between_splits"] = overlaps
    log.info("Filename overlap between splits: %s", overlaps)

    # ----- class-name order of any yaml shipped with the dataset -----
    yamls = {}
    for y in find_source_yaml(root):
        names = load_source_class_names(y)
        if names:
            yamls[str(y)] = names
            log.info("Dataset yaml %s -> class names: %s", y, names)
    report["source_yaml_class_names"] = yamls

    # ----- verdict -----
    for needed in ("train", "val", "test-dev"):
        if needed not in splits:
            issues.append(f"MISSING required split: {needed}")
        elif splits[needed].ann_dir is None:
            issues.append(f"MISSING annotations for required split: {needed}")
    report["issues"] = issues
    save_json(report, args.output_dir / "inspection.json")
    log.info("=" * 70)
    if issues:
        log.warning("Issues found (%d):", len(issues))
        for i in issues:
            log.warning("   - %s", i)
    else:
        log.info("No blocking issues found. Next: scripts/prepare_dataset.py")
    log.info("Report written to %s", args.output_dir / "inspection.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

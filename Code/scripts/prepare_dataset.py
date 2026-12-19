#!/usr/bin/env python3
"""prepare_dataset.py - convert VisDrone-DET into a YOLO-format dataset + data.yaml.

Splits (official VisDrone-DET, no re-splitting, so no leakage by construction):
    train     <- VisDrone2019-DET-train        (training)
    val       <- VisDrone2019-DET-val          (monitoring / best-model selection)
    test      <- VisDrone2019-DET-test-dev     (held-out final evaluation; never trained on)
The un-annotated 'test-challenge' split is never used.

Raw VisDrone row:  x, y, w, h, score, category, truncation, occlusion
Conversion rules (every discarded row is COUNTED and reported, nothing is silent):
    category 0   (ignored region)  -> not a label; saved to ignored/<split>/<stem>.txt
    category 11  (others)          -> not a label; saved to ignored/<split>/<stem>.txt
    score == 0   (flagged ignore)  -> not a label; saved to ignored/<split>/<stem>.txt
    category 1..10                 -> YOLO class = category - 1
    boxes are clipped to the image; boxes < --min-box-px after clipping are dropped (counted)
    box -> normalised  cls cx cy w h

Note: Ultralytics evaluation has no concept of ignore regions, so detections that fall
inside VisDrone ignored regions are counted as false positives. This is a documented
limitation of the evaluation protocol (the files in ignored/ keep the information).

If the source is already in YOLO format (e.g. a Kaggle mirror) its labels are validated
and re-written; the class order is verified against a yaml found in the source, or you
must pass --trust-yolo-class-order.

Usage:
    python scripts/prepare_dataset.py --source-root /path/to/VisDrone

Outputs:
    datasets/visdrone_yolo/{images,labels,ignored}/{train,val,test}/
    data.yaml
    results/dataset/dataset_stats.json, class_counts.csv, <split>_image_index.csv,
    prepare_dataset.log
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import shutil
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

from common import (DATA_YAML, DATASET_RESULTS_DIR, DEFAULT_DATASET_DIR, NUM_CLASSES,
                    RAW_IGNORED_REGION, RAW_OTHERS, SEED, VISDRONE_CLASSES, SplitSource,
                    discover_splits, file_md5, find_source_yaml, get_logger, list_images,
                    load_source_class_names, normalize_class_name, parse_visdrone_row,
                    progress, save_json)

SOURCE_TO_OUT = {"train": "train", "val": "val", "test-dev": "test"}
SMALL_AREA, MEDIUM_AREA = 32 ** 2, 96 ** 2
MAX_PROBLEMS = 300  # cap on individually logged problem rows per split


# --------------------------------------------------------------------------- #
# Per-image conversion
# --------------------------------------------------------------------------- #
def convert_raw_annotation(text: str, W: int, H: int, min_px: float, c: Counter,
                           problems: List[str], tag: str) -> Tuple[list, List[str]]:
    """Raw VisDrone text -> (kept boxes, ignored rows). Kept: (cls, cx, cy, w, h, w_px, h_px)."""
    kept, ignored = [], []
    for line in text.splitlines():
        if not line.strip():
            continue
        c["rows_total"] += 1
        row = parse_visdrone_row(line)
        if row is None:
            c["malformed_rows"] += 1
            problems.append(f"{tag}: malformed row '{line.strip()}'")
            continue
        x, y, w, h, score, cat = row
        raw = f"{cat} {score} {x:g} {y:g} {w:g} {h:g}"
        if cat == RAW_IGNORED_REGION:
            c["ignored_region_rows"] += 1
            ignored.append(raw)
            continue
        if cat == RAW_OTHERS:
            c["others_rows"] += 1
            ignored.append(raw)
            continue
        if not 1 <= cat <= NUM_CLASSES:
            c["unknown_category_rows"] += 1
            ignored.append(raw)
            problems.append(f"{tag}: unknown category {cat}")
            continue
        if score == 0:
            c["score0_rows"] += 1
            ignored.append(raw)
            continue
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(W), x + w), min(float(H), y + h)
        if (x1, y1, x2, y2) != (x, y, x + w, y + h):
            c["boxes_clipped"] += 1
        bw, bh = x2 - x1, y2 - y1
        if bw < min_px or bh < min_px:
            c["dropped_degenerate_box"] += 1
            problems.append(f"{tag}: degenerate box dropped (w={bw:.2f}, h={bh:.2f}) raw='{line.strip()}'")
            continue
        kept.append((cat - 1, (x1 + x2) / 2 / W, (y1 + y2) / 2 / H, bw / W, bh / H, bw, bh))
    return kept, ignored


def convert_yolo_annotation(text: str, W: int, H: int, min_px: float, remap: Dict[int, int],
                            c: Counter, problems: List[str], tag: str) -> Tuple[list, List[str]]:
    """Validate/clean an existing YOLO label file (class ids remapped to the VisDrone order)."""
    kept = []
    for line in text.splitlines():
        if not line.strip():
            continue
        c["rows_total"] += 1
        parts = line.split()
        try:
            if len(parts) != 5:
                raise ValueError("expected 5 fields")
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError as exc:
            c["malformed_rows"] += 1
            problems.append(f"{tag}: malformed row '{line.strip()}' ({exc})")
            continue
        if cls not in remap:
            c["unknown_class_rows"] += 1
            problems.append(f"{tag}: class id {cls} not in class map")
            continue
        x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        cx1, cy1, cx2, cy2 = max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)
        if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
            c["boxes_clipped"] += 1
        nw, nh = cx2 - cx1, cy2 - cy1
        if nw * W < min_px or nh * H < min_px:
            c["dropped_degenerate_box"] += 1
            problems.append(f"{tag}: degenerate box dropped raw='{line.strip()}'")
            continue
        kept.append((remap[cls], (cx1 + cx2) / 2, (cy1 + cy2) / 2, nw, nh, nw * W, nh * H))
    return kept, []


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def place_file(src: Path, dst: Path, mode: str, log) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    elif mode == "hardlink":
        try:
            os.link(src, dst)
        except OSError:
            log.warning("hardlink failed (different filesystem?) -> copying %s", src.name)
            shutil.copy2(src, dst)
    else:
        shutil.copy2(src, dst)


def prepare_output_dir(out: Path, src_root: Path, force: bool, log) -> None:
    out, src_root = out.resolve(), src_root.resolve()
    if out == src_root or src_root in out.parents or out in src_root.parents:
        raise SystemExit(f"Output dir {out} and source dir {src_root} must not contain each other.")
    if out.exists() and any(out.iterdir()):
        if not force:
            raise SystemExit(f"{out} is not empty. Re-run with --force to regenerate it.")
        for sub in ("images", "labels", "ignored"):  # only delete what this script creates
            shutil.rmtree(out / sub, ignore_errors=True)
        log.info("--force: removed previous images/labels/ignored in %s", out)
    out.mkdir(parents=True, exist_ok=True)


def build_class_remap(src_root: Path, trust_order: bool, log) -> Tuple[Dict[int, int], str]:
    """Class-id remap for a YOLO-format source; refuses to guess the class order."""
    canon = [normalize_class_name(n) for n in VISDRONE_CLASSES]
    for y in find_source_yaml(src_root):
        names = load_source_class_names(y)
        if not names:
            continue
        src = [normalize_class_name(n) for n in names]
        if sorted(src) != sorted(canon):
            raise SystemExit(f"Class names in {y} do not match the 10 VisDrone classes:\n  {names}\n"
                             "Refusing to guess a mapping; fix the mapping or use the official data.")
        remap = {i: canon.index(n) for i, n in enumerate(src)}
        return remap, f"verified from {y}"
    if trust_order:
        log.warning("No class-name yaml found; ASSUMING the standard VisDrone class order.")
        return {i: i for i in range(NUM_CLASSES)}, "assumed standard order (--trust-yolo-class-order)"
    raise SystemExit("Source is in YOLO format but no yaml with class names was found. Check the order "
                     f"{VISDRONE_CLASSES} and re-run with --trust-yolo-class-order if it matches.")


def check_leakage(split_images: Dict[str, List[Path]], do_hash: bool, log) -> dict:
    """Filename AND (optionally) content-hash overlap between the three splits."""
    report = {"stem_overlap": {}, "content_overlap": {}}
    stems = {s: {p.stem for p in v} for s, v in split_images.items()}
    for a, b in combinations(stems, 2):
        report["stem_overlap"][f"{a}&{b}"] = len(stems[a] & stems[b])
    if do_hash:
        hashes = {s: {file_md5(p) for p in progress(v, f"md5 {s}")} for s, v in split_images.items()}
        for a, b in combinations(hashes, 2):
            report["content_overlap"][f"{a}&{b}"] = len(hashes[a] & hashes[b])
    report["leakage_detected"] = any(report["stem_overlap"].values()) or any(report["content_overlap"].values())
    log.info("Leakage check: %s", report)
    return report


def write_data_yaml(path: Path, dataset_dir: Path) -> None:
    lines = ["# Auto-generated by scripts/prepare_dataset.py - do not edit by hand.",
             "# 'path' is machine-specific; re-run prepare_dataset.py (or edit it) after cloning.",
             f"path: {dataset_dir.resolve().as_posix()}",
             "train: images/train",
             "val: images/val",
             "test: images/test",
             f"nc: {NUM_CLASSES}",
             "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(VISDRONE_CLASSES)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# One split
# --------------------------------------------------------------------------- #
def process_split(src: SplitSource, images: List[Path], out_name: str, out_root: Path, args,
                  remap: Dict[int, int], log) -> dict:
    img_out = out_root / "images" / out_name
    lbl_out = out_root / "labels" / out_name
    ign_out = out_root / "ignored" / out_name
    for d in (img_out, lbl_out, ign_out):
        d.mkdir(parents=True, exist_ok=True)

    c: Counter = Counter()
    class_counts: Counter = Counter()
    size_buckets: Counter = Counter()
    per_image: List[int] = []
    problems: List[str] = []
    missing_ann: List[str] = []
    index_rows = []

    for img in progress(images, f"convert {out_name}"):
        tag = f"{out_name}/{img.name}"
        ann = src.ann_dir / f"{img.stem}.txt"
        if ann.is_file():
            text = ann.read_text(errors="ignore")
        else:
            missing_ann.append(img.name)
            if args.missing_annotation == "skip":
                c["images_skipped_missing_annotation"] += 1
                continue
            text = ""  # --missing-annotation empty: treated as an image without objects
        try:
            with Image.open(img) as im:
                W, H = im.size
                if im.getexif().get(274, 1) in (5, 6, 7, 8):
                    c["exif_rotated_images"] += 1
        except Exception as exc:
            c["images_skipped_unreadable"] += 1
            problems.append(f"{tag}: unreadable image ({exc})")
            continue

        if src.fmt == "visdrone-raw":
            kept, ignored = convert_raw_annotation(text, W, H, args.min_box_px, c, problems, tag)
        else:
            kept, ignored = convert_yolo_annotation(text, W, H, args.min_box_px, remap, c, problems, tag)

        n_small = 0
        for cls, _, _, _, _, wpx, hpx in kept:
            class_counts[cls] += 1
            area = wpx * hpx
            b = "small" if area < SMALL_AREA else "medium" if area < MEDIUM_AREA else "large"
            size_buckets[b] += 1
            n_small += b == "small"
        (lbl_out / f"{img.stem}.txt").write_text(
            "".join(f"{k[0]} {k[1]:.6f} {k[2]:.6f} {k[3]:.6f} {k[4]:.6f}\n" for k in kept))
        if ignored:
            (ign_out / f"{img.stem}.txt").write_text("\n".join(ignored) + "\n")
        place_file(img, img_out / img.name, args.link_mode, log)
        per_image.append(len(kept))
        c["images_written"] += 1
        c["labels_kept"] += len(kept)
        index_rows.append([img.name, W, H, len(kept), n_small, len(ignored)])

    # per-image index (used later to pick crowded / sparse example images)
    idx_path = args.stats_dir / f"{out_name}_image_index.csv"
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    with open(idx_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "width", "height", "n_objects", "n_small_objects", "n_ignored_rows"])
        w.writerows(index_rows)

    s = sorted(per_image)
    stats = {
        "source_split": src.split, "source_images_dir": str(src.images_dir),
        "source_annotation_format": src.fmt, "output_split": out_name,
        "n_source_images": len(images), "n_images_written": c["images_written"],
        "n_objects_kept": c["labels_kept"],
        "counters": dict(c),
        "class_counts": {VISDRONE_CLASSES[i]: class_counts[i] for i in range(NUM_CLASSES)},
        "object_size_buckets_original_pixels": dict(size_buckets),
        "objects_per_image": {"mean": round(sum(s) / len(s), 2), "median": s[len(s) // 2], "max": s[-1],
                              "images_with_0_objects": sum(v == 0 for v in s),
                              "images_with_50_or_more": sum(v >= 50 for v in s)} if s else {},
        "images_without_annotation_file": len(missing_ann),
        "problems_logged_first_n": problems[:MAX_PROBLEMS],
        "problems_total": len(problems),
    }
    log.info("[%s] images=%d objects=%d | ignored-region rows=%d others=%d score0=%d | clipped=%d dropped=%d malformed=%d",
             out_name, c["images_written"], c["labels_kept"], c["ignored_region_rows"], c["others_rows"],
             c["score0_rows"], c["boxes_clipped"], c["dropped_degenerate_box"], c["malformed_rows"])
    if missing_ann:
        log.warning("[%s] %d images had NO annotation file (policy: %s)", out_name, len(missing_ann),
                    args.missing_annotation)
    if c["exif_rotated_images"]:
        log.warning("[%s] %d images carry an EXIF rotation tag - verify these visually", out_name,
                    c["exif_rotated_images"])
    return stats


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--output-root", type=Path, default=DEFAULT_DATASET_DIR)
    ap.add_argument("--data-yaml", type=Path, default=DATA_YAML)
    ap.add_argument("--stats-dir", type=Path, default=DATASET_RESULTS_DIR)
    ap.add_argument("--link-mode", choices=["symlink", "hardlink", "copy"], default="symlink",
                    help="How images are placed in the YOLO dataset (symlink saves disk space).")
    ap.add_argument("--missing-annotation", choices=["skip", "empty"], default="skip",
                    help="Images with no annotation file: skip them (default) or treat as empty.")
    ap.add_argument("--min-box-px", type=float, default=1.0,
                    help="Drop boxes whose clipped width or height is below this many pixels.")
    ap.add_argument("--no-hash", action="store_true", help="Skip the content-hash leakage check.")
    ap.add_argument("--allow-overlap", action="store_true", help="Do not abort if leakage is detected.")
    ap.add_argument("--trust-yolo-class-order", action="store_true")
    ap.add_argument("--force", action="store_true", help="Regenerate an existing output dataset.")
    args = ap.parse_args()

    log = get_logger("prepare", args.stats_dir / "prepare_dataset.log")
    src_root = args.source_root.expanduser()
    if not src_root.is_dir():
        log.error("Source root does not exist: %s", src_root)
        return 1

    splits = discover_splits(src_root)
    for needed in SOURCE_TO_OUT:
        if needed not in splits:
            log.error("Required split '%s' not found under %s (run inspect_dataset.py).", needed, src_root)
            return 1
        if splits[needed].ann_dir is None or splits[needed].fmt in ("none", "unknown"):
            log.error("Split '%s' has no usable annotations (format=%s).", needed, splits[needed].fmt)
            return 1
    formats = {splits[s].fmt for s in SOURCE_TO_OUT}
    if len(formats) != 1:
        log.error("Splits use mixed annotation formats: %s", formats)
        return 1
    fmt = formats.pop()
    remap, remap_note = ({i: i for i in range(NUM_CLASSES)}, "official VisDrone category - 1")
    if fmt == "yolo":
        remap, remap_note = build_class_remap(src_root, args.trust_yolo_class_order, log)
    log.info("Source format: %s | class mapping: %s", fmt, remap_note)

    # ---- fail fast on leakage BEFORE converting anything ----
    split_images = {SOURCE_TO_OUT[s]: list_images(splits[s].images_dir) for s in SOURCE_TO_OUT}
    leak = check_leakage(split_images, not args.no_hash, log)
    if leak["leakage_detected"] and not args.allow_overlap:
        log.error("Data leakage detected between splits - aborting. Details: %s", leak)
        return 2

    prepare_output_dir(args.output_root, src_root, args.force, log)
    args.stats_dir.mkdir(parents=True, exist_ok=True)

    all_stats = {}
    for src_name, out_name in SOURCE_TO_OUT.items():
        all_stats[out_name] = process_split(splits[src_name], split_images[out_name], out_name,
                                            args.output_root, args, remap, log)

    write_data_yaml(args.data_yaml, args.output_root)
    summary = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "seed": SEED, "source_root": str(src_root.resolve()), "source_format": fmt,
        "class_mapping": remap_note, "classes": VISDRONE_CLASSES,
        "link_mode": args.link_mode, "min_box_px": args.min_box_px,
        "missing_annotation_policy": args.missing_annotation,
        "split_policy": "official VisDrone-DET splits; test = test-dev (labelled); no re-splitting",
        "leakage_check": leak, "splits": all_stats,
    }
    save_json(summary, args.stats_dir / "dataset_stats.json")
    with open(args.stats_dir / "class_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "class_id", "class_name", "instances"])
        for split, st in all_stats.items():
            for i, n in enumerate(VISDRONE_CLASSES):
                w.writerow([split, i, n, st["class_counts"][n]])

    log.info("=" * 70)
    log.info("%-6s %8s %10s", "split", "images", "objects")
    for split, st in all_stats.items():
        log.info("%-6s %8d %10d", split, st["n_images_written"], st["n_objects_kept"])
    log.info("data.yaml : %s", args.data_yaml.resolve())
    log.info("dataset   : %s", args.output_root.resolve())
    log.info("stats     : %s", (args.stats_dir / "dataset_stats.json").resolve())
    log.info("Next: verify annotations visually (Stage 2) BEFORE any training.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

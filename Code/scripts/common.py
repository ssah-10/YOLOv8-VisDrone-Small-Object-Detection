#!/usr/bin/env python3
"""common.py - shared constants and helpers for the VisDrone / YOLOv8 project.

Every other script imports from this module so that class names, class
mappings, paths and the random seed are defined in exactly ONE place.

Raw VisDrone-DET annotation format (one row per object):
    bbox_left, bbox_top, bbox_width, bbox_height, score, category, truncation, occlusion
where
    category : 0 = ignored region, 1..10 = the ten object classes, 11 = others
    score    : 1 = box is used in evaluation, 0 = box is ignored in evaluation
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

# --------------------------------------------------------------------------- #
# Paths (all relative to the repository root, so the repo is relocatable)
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = PROJECT_ROOT / "datasets" / "visdrone_yolo"  # NOT committed to git
RESULTS_DIR = PROJECT_ROOT / "results"
DATASET_RESULTS_DIR = RESULTS_DIR / "dataset"
DATA_YAML = PROJECT_ROOT / "data.yaml"

SEED = 0  # single project-wide random seed
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = ("train", "val", "test")  # names used in the prepared YOLO dataset

# --------------------------------------------------------------------------- #
# VisDrone classes (YOLO ids 0..9  ==  raw VisDrone category - 1)
# --------------------------------------------------------------------------- #
VISDRONE_CLASSES: List[str] = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]
NUM_CLASSES = len(VISDRONE_CLASSES)
RAW_IGNORED_REGION = 0   # raw category 0  -> not an object, an ignore region
RAW_OTHERS = 11          # raw category 11 -> "others", not one of the 10 classes

# --------------------------------------------------------------------------- #
# COCO <-> VisDrone mapping used for the BASELINE evaluation (Stage 3).
#
# Only 6 COCO concepts have a counterpart in VisDrone. They are evaluated in a
# "shared" label space that collapses VisDrone pedestrian+people into COCO
# "person". VisDrone van / tricycle / awning-tricycle have NO COCO counterpart
# and are therefore absent from VISDRONE_TO_SHARED on purpose (they are not
# silently relabelled; Stage 3 treats them explicitly).
# The 10-class baseline mapping is decided and documented in Stage 3.
# --------------------------------------------------------------------------- #
SHARED_CLASSES: List[str] = ["person", "bicycle", "car", "motorcycle", "bus", "truck"]
VISDRONE_TO_SHARED: Dict[int, int] = {0: 0, 1: 0, 2: 1, 3: 2, 9: 3, 8: 4, 5: 5}
COCO_TO_SHARED: Dict[int, int] = {0: 0, 1: 1, 2: 2, 3: 3, 5: 4, 7: 5}
VISDRONE_UNMATCHED = [4, 6, 7]  # van, tricycle, awning-tricycle


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def get_logger(name: str, log_file: Optional[Path] = None) -> logging.Logger:
    """Console logger that optionally mirrors everything into a log file."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def progress(iterable: Iterable, desc: str = "", total: Optional[int] = None):
    """tqdm progress bar if available, otherwise the plain iterable."""
    try:
        from tqdm import tqdm
        return tqdm(iterable, desc=desc, total=total, leave=False)
    except ImportError:  # pragma: no cover
        return iterable


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def file_md5(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def list_images(directory: Path) -> List[Path]:
    """Sorted image files directly inside `directory` (deterministic order)."""
    return sorted(
        p for p in Path(directory).iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )


def _has_images(directory: Path) -> bool:
    return any(f.is_file() and f.suffix.lower() in IMG_EXTS for f in directory.iterdir())


# --------------------------------------------------------------------------- #
# Annotation parsing
# --------------------------------------------------------------------------- #
def parse_visdrone_row(line: str) -> Optional[Tuple[float, float, float, float, int, int]]:
    """Parse one raw VisDrone row -> (x, y, w, h, score, category) or None if malformed."""
    parts = line.strip().rstrip(",").split(",")
    if len(parts) < 6:
        return None
    try:
        x, y, w, h = (float(v) for v in parts[:4])
        score = int(float(parts[4]))
        cat = int(float(parts[5]))
    except ValueError:
        return None
    return x, y, w, h, score, cat


def normalize_class_name(name: str) -> str:
    return str(name).strip().lower().replace("_", "-").replace(" ", "-")


# --------------------------------------------------------------------------- #
# Source dataset discovery (supports the official layout AND YOLO-style layouts)
# --------------------------------------------------------------------------- #
@dataclass
class SplitSource:
    """One discovered split of the SOURCE dataset."""
    split: str                 # train | val | test-dev | test-challenge
    images_dir: Path
    ann_dir: Optional[Path]    # None if the split has no public annotations
    fmt: str                   # 'visdrone-raw' | 'yolo' | 'unknown' | 'none'


def normalize_split_name(name: str) -> Optional[str]:
    """Map a folder name such as 'VisDrone2019-DET-test-dev' to a canonical split."""
    n = name.lower()
    if "challenge" in n:
        return "test-challenge"
    if "test" in n:
        return "test-dev"
    if "val" in n:
        return "val"
    if "train" in n:
        return "train"
    return None


def detect_annotation_format(ann_dir: Path) -> str:
    """Sniff whether a directory holds raw VisDrone (comma) or YOLO (space) labels."""
    for f in sorted(ann_dir.glob("*.txt"))[:50]:
        for line in f.read_text(errors="ignore").splitlines():
            if line.strip():
                if "," in line:
                    return "visdrone-raw"
                if len(line.split()) >= 5:
                    return "yolo"
                return "unknown"
    return "visdrone-raw" if ann_dir.name == "annotations" else "yolo"


def discover_splits(root: Path, max_depth: int = 5) -> Dict[str, SplitSource]:
    """Find every split under `root`.

    Handles:
      * official:      <root>/VisDrone2019-DET-train/{images,annotations}
      * YOLO (a):      <root>/<split>/{images,labels}
      * YOLO (b):      <root>/{images,labels}/<split>
    VID (video) folders are ignored.
    """
    root = Path(root).expanduser().resolve()
    found: Dict[str, SplitSource] = {}
    for images_dir in sorted(p for p in root.rglob("images") if p.is_dir()):
        rel = images_dir.relative_to(root)
        if len(rel.parts) > max_depth or any("-VID-" in part.upper() for part in rel.parts):
            continue
        base = images_dir.parent
        entries = []
        if _has_images(images_dir):
            entries.append((images_dir, base.name, [base / "annotations", base / "labels"]))
        else:
            for sub in sorted(d for d in images_dir.iterdir() if d.is_dir()):
                entries.append((sub, sub.name,
                                [base / "annotations" / sub.name, base / "labels" / sub.name]))
        for img_dir, hint, ann_cands in entries:
            split = normalize_split_name(hint)
            if split is None or not _has_images(img_dir):
                continue
            ann_dir = next((a for a in ann_cands if a.is_dir()), None)
            fmt = detect_annotation_format(ann_dir) if ann_dir else "none"
            cand = SplitSource(split, img_dir, ann_dir, fmt)
            if split not in found or (found[split].ann_dir is None and ann_dir is not None):
                found[split] = cand
    return found


def find_source_yaml(root: Path, max_depth: int = 3) -> List[Path]:
    root = Path(root).expanduser().resolve()
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".yaml", ".yml"}
        and len(p.relative_to(root).parts) <= max_depth
    )


def load_source_class_names(yaml_path: Path) -> Optional[List[str]]:
    """Return the 'names' list of a YOLO dataset yaml, or None if absent."""
    try:
        import yaml
        data = yaml.safe_load(Path(yaml_path).read_text(errors="ignore"))
    except Exception:
        return None
    if not isinstance(data, dict) or "names" not in data:
        return None
    names = data["names"]
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=lambda k: int(k))]
    if isinstance(names, list):
        return [str(n) for n in names]
    return None

#!/usr/bin/env python3

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import yaml

CLASS_NAMES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor"
]

COLORS = [
    (255, 80, 80), (80, 255, 80), (80, 80, 255),
    (255, 200, 0), (255, 0, 200), (0, 200, 255),
    (200, 100, 255), (100, 255, 200), (255, 150, 100),
    (150, 150, 255)
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data.yaml")
    parser.add_argument("--split", default="train",
                        choices=["train", "val", "test"])
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_config(path):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(path)

    with open(path) as f:
        config = yaml.safe_load(f)

    root = Path(config["path"])
    if not root.is_absolute():
        root = (path.parent / root).resolve()

    return root


def read_labels(path, width, height):
    objects = []

    if not path.exists():
        return objects

    with open(path) as f:
        for line in f:
            parts = line.split()

            if len(parts) != 5:
                continue

            try:
                cls = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])

                if not 0 <= cls < len(CLASS_NAMES):
                    continue

                x1 = max(0, int((xc - bw / 2) * width))
                y1 = max(0, int((yc - bh / 2) * height))
                x2 = min(width - 1, int((xc + bw / 2) * width))
                y2 = min(height - 1, int((yc + bh / 2) * height))

                if x2 <= x1 or y2 <= y1:
                    continue

                objects.append((cls, x1, y1, x2, y2))

            except (ValueError, OverflowError):
                continue

    return objects


def draw_boxes(image, objects):
    output = image.copy()

    for cls, x1, y1, x2, y2 in objects:
        color = COLORS[cls]
        label = f"{CLASS_NAMES[cls]} ({cls})"

        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.45
        thickness = 1

        (tw, th), baseline = cv2.getTextSize(
            label, font, scale, thickness
        )

        label_y = max(y1, th + 5)

        cv2.rectangle(
            output,
            (x1, label_y - th - 5),
            (x1 + tw + 4, label_y + baseline),
            color,
            -1
        )

        cv2.putText(
            output, label, (x1 + 2, label_y - 2),
            font, scale, (0, 0, 0), thickness, cv2.LINE_AA
        )

    return output


def main():
    args = parse_args()

    if args.samples < 1:
        raise ValueError("--samples must be positive")

    root = load_config(args.data)
    image_dir = root / "images" / args.split
    label_dir = root / "labels" / args.split

    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError("Image or label directory is missing.")

    output_dir = Path("results/ground_truth")
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates = []

    for image_path in image_dir.glob("*.jpg"):
        label_path = label_dir / f"{image_path.stem}.txt"

        if not label_path.exists():
            continue

        try:
            count = sum(
                1 for line in label_path.read_text().splitlines()
                if line.strip()
            )
        except OSError:
            continue

        candidates.append((image_path, count))

    if not candidates:
        raise RuntimeError("No matching images and labels found.")

    candidates.sort(key=lambda x: x[1], reverse=True)

    rng = random.Random(args.seed)
    crowded_count = min(args.samples // 2, len(candidates))

    selected = candidates[:crowded_count]
    remaining = candidates[crowded_count:]

    random_count = min(args.samples - len(selected), len(remaining))
    if random_count:
        selected.extend(rng.sample(remaining, random_count))

    rng.shuffle(selected)

    saved = []

    print("=" * 55)
    print("VISDRONE GROUND-TRUTH VISUALIZATION")
    print("=" * 55)

    for index, (image_path, _) in enumerate(selected, 1):
        image = cv2.imread(str(image_path))

        if image is None:
            print(f"[WARNING] Cannot read {image_path}")
            continue

        height, width = image.shape[:2]
        label_path = label_dir / f"{image_path.stem}.txt"

        objects = read_labels(label_path, width, height)
        annotated = draw_boxes(image, objects)

        output_path = output_dir / f"gt_{index:02d}_{image_path.name}"

        success = cv2.imwrite(
            str(output_path),
            annotated,
            [cv2.IMWRITE_JPEG_QUALITY, 95]
        )

        if not success:
            print(f"[WARNING] Failed to save {output_path}")
            continue

        saved.append((output_path, width, height, len(objects)))

        print(
            f"[{index}/{len(selected)}] {image_path.name} | "
            f"{width}x{height} | Objects: {len(objects)}"
        )

    if not saved:
        raise RuntimeError("No images were successfully visualized.")

    columns = 3
    rows = (len(saved) + columns - 1) // columns
    cell_width, cell_height = 500, 315

    sheet = np.full(
        (rows * cell_height, columns * cell_width, 3),
        255, dtype=np.uint8
    )

    for index, (path, width, height, count) in enumerate(saved):
        image = cv2.imread(str(path))
        image = cv2.resize(image, (480, 270))

        row, col = divmod(index, columns)
        x, y = col * cell_width, row * cell_height

        sheet[y + 10:y + 280, x + 10:x + 490] = image

        caption = (
            f"{index + 1}. {width}x{height} | Objects: {count}"
        )

        cv2.putText(
            sheet, caption, (x + 10, y + 300),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            (0, 0, 0), 1, cv2.LINE_AA
        )

    contact_path = output_dir / "contact_sheet.jpg"

    if not cv2.imwrite(str(contact_path), sheet):
        raise RuntimeError("Could not save contact sheet.")

    print("\nVisualization completed.")
    print(f"Images saved: {len(saved)}")
    print(f"Output directory: {output_dir.resolve()}")
    print(f"Contact sheet: {contact_path.resolve()}")


if __name__ == "__main__":
    main()

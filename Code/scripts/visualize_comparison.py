import json
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(".")
IMAGE_DIR = ROOT / "datasets/visdrone_prepared/images/test"
LABEL_DIR = ROOT / "datasets/visdrone_prepared/labels/test"

BASELINE_FILE = ROOT / "results/baseline_corrected/predictions.json"
FINETUNED_FILE = ROOT / "results/finetuned_common/predictions.json"

OUT_DIR = ROOT / "results/paired_visualizations"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONF_THRESHOLD = 0.25
PANEL_WIDTH = 800
MAX_PREDICTIONS = 100

# Common six-class mapping used by both evaluation scripts.
VISDRONE_TO_COMMON = {
    0: 0, 1: 0, 2: 1, 3: 2,
    9: 3, 8: 4, 5: 5
}

CLASS_NAMES = [
    "person", "bicycle", "car",
    "motorcycle", "bus", "truck"
]

COLORS = {
    "gt": (60, 220, 60),
    "baseline": (0, 165, 255),
    "finetuned": (255, 100, 40)
}


def load_predictions(path):
    records = json.loads(path.read_text())
    return {record["image"]: record for record in records}


def load_ground_truth(image_name):
    label_path = LABEL_DIR / (Path(image_name).stem + ".txt")
    boxes = []

    if not label_path.exists():
        return boxes

    for line in label_path.read_text().splitlines():
        values = line.split()
        if len(values) != 5:
            continue

        cls, xc, yc, w, h = values
        cls = int(cls)

        if cls not in VISDRONE_TO_COMMON:
            continue

        boxes.append({
            "class": VISDRONE_TO_COMMON[cls],
            "box": [
                float(xc) - float(w) / 2,
                float(yc) - float(h) / 2,
                float(xc) + float(w) / 2,
                float(yc) + float(h) / 2
            ],
            "area": float(w) * float(h)
        })

    return boxes


def select_images():
    candidates = []

    for image_path in sorted(IMAGE_DIR.glob("*.jpg")):
        gt = load_ground_truth(image_path.name)
        count = len(gt)

        # Avoid extremely sparse or excessively crowded images.
        if not 20 <= count <= 100:
            continue

        small_count = sum(item["area"] <= 0.01 for item in gt)
        small_ratio = small_count / count

        candidates.append({
            "image": image_path.name,
            "gt_count": count,
            "small_count": small_count,
            "small_ratio": small_ratio
        })

    # Prioritize images with many small objects, while retaining
    # scenes with a useful number of total objects.
    candidates.sort(
        key=lambda x: (x["small_ratio"], x["gt_count"]),
        reverse=True
    )

    selected = candidates[:5]

    if len(selected) < 5:
        raise RuntimeError(
            f"Only found {len(selected)} suitable images; expected 5."
        )

    return selected


def draw_boxes(image, boxes, color, label_type):
    height, width = image.shape[:2]

    for item in boxes:
        x1, y1, x2, y2 = item["box"]

        x1 = int(np.clip(x1 * width, 0, width - 1))
        y1 = int(np.clip(y1 * height, 0, height - 1))
        x2 = int(np.clip(x2 * width, 0, width - 1))
        y2 = int(np.clip(y2 * height, 0, height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        class_name = CLASS_NAMES[item["class"]]

        if label_type == "gt":
            text = class_name
        else:
            text = f"{class_name} {item['score']:.2f}"

        font_scale = 0.45
        thickness = 1
        (tw, th), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, thickness
        )

        text_y = max(y1 - 5, th + 3)

        cv2.rectangle(
            image,
            (x1, text_y - th - 4),
            (x1 + tw + 4, text_y + 3),
            color,
            -1
        )

        cv2.putText(
            image, text,
            (x1 + 2, text_y - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA
        )

    return image


def prediction_boxes(record):
    output = []

    for box, cls, score in zip(
        record["boxes"], record["classes"], record["scores"]
    ):
        score = float(score)

        if score < CONF_THRESHOLD:
            continue

        output.append({
            "box": box,
            "class": int(cls),
            "score": score
        })

    output.sort(key=lambda x: x["score"], reverse=True)
    return output[:MAX_PREDICTIONS]


def make_panel(image, title, color):
    h, w = image.shape[:2]
    new_h = int(h * PANEL_WIDTH / w)

    image = cv2.resize(
        image, (PANEL_WIDTH, new_h),
        interpolation=cv2.INTER_AREA
    )

    header = np.full((42, PANEL_WIDTH, 3), 35, dtype=np.uint8)
    cv2.putText(
        header, title, (15, 29),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
        color, 2, cv2.LINE_AA
    )

    return np.vstack([header, image])


def main():
    baseline = load_predictions(BASELINE_FILE)
    finetuned = load_predictions(FINETUNED_FILE)

    selected = select_images()
    selection_report = []

    comparison_images = []

    for index, info in enumerate(selected, start=1):
        name = info["image"]

        if name not in baseline or name not in finetuned:
            raise RuntimeError(f"Missing predictions for {name}")

        image_path = IMAGE_DIR / name
        original = cv2.imread(str(image_path))

        if original is None:
            raise RuntimeError(f"Could not read {image_path}")

        gt = load_ground_truth(name)
        base_boxes = prediction_boxes(baseline[name])
        fine_boxes = prediction_boxes(finetuned[name])

        gt_image = draw_boxes(
            original.copy(), gt, COLORS["gt"], "gt"
        )

        base_image = draw_boxes(
            original.copy(), base_boxes, COLORS["baseline"], "pred"
        )

        fine_image = draw_boxes(
            original.copy(), fine_boxes, COLORS["finetuned"], "pred"
        )

        panels = [
            make_panel(gt_image, "GROUND TRUTH", COLORS["gt"]),
            make_panel(base_image, "BASELINE YOLOv8n", COLORS["baseline"]),
            make_panel(fine_image, "FINE-TUNED YOLOv8n", COLORS["finetuned"])
        ]

        comparison = np.hstack(panels)

        output_path = OUT_DIR / f"comparison_{index}_{Path(name).stem}.jpg"
        cv2.imwrite(str(output_path), comparison, [
            cv2.IMWRITE_JPEG_QUALITY, 92
        ])

        comparison_images.append(comparison)

        selection_report.append({
            **info,
            "baseline_detections_at_0.25": len(base_boxes),
            "finetuned_detections_at_0.25": len(fine_boxes)
        })

        print(f"\nImage {index}: {name}")
        print(f"  Ground-truth common objects: {len(gt)}")
        print(f"  Baseline detections: {len(base_boxes)}")
        print(f"  Fine-tuned detections: {len(fine_boxes)}")
        print(f"  Saved: {output_path}")

    # Two-column contact sheet with padding for different image heights.
    thumb_width = 960
    thumbnails = []

    for comparison in comparison_images:
        h, w = comparison.shape[:2]
        new_h = int(h * thumb_width / w)

        thumbnails.append(
            cv2.resize(
                comparison, (thumb_width, new_h),
                interpolation=cv2.INTER_AREA
            )
        )

    rows = []

    for i in range(0, len(thumbnails), 2):
        left = thumbnails[i]

        if i + 1 < len(thumbnails):
            right = thumbnails[i + 1]
        else:
            right = np.full_like(left, 255)

        row_height = max(left.shape[0], right.shape[0])

        left_pad = np.full(
            (row_height, thumb_width, 3), 255, dtype=np.uint8
        )
        right_pad = np.full(
            (row_height, thumb_width, 3), 255, dtype=np.uint8
        )

        left_pad[:left.shape[0], :, :] = left
        right_pad[:right.shape[0], :, :] = right

        rows.append(np.hstack([left_pad, right_pad]))

    contact_sheet = np.vstack(rows)

    contact_path = OUT_DIR / "comparison_contact_sheet.jpg"
    cv2.imwrite(
        str(contact_path), contact_sheet,
        [cv2.IMWRITE_JPEG_QUALITY, 92]
    )

    report_path = OUT_DIR / "selected_images.json"
    report_path.write_text(json.dumps({
        "confidence_threshold": CONF_THRESHOLD,
        "max_predictions_per_image": MAX_PREDICTIONS,
        "class_mapping": CLASS_NAMES,
        "selected_images": selection_report
    }, indent=2))

    print("\n" + "=" * 60)
    print("VISUALIZATION COMPLETE")
    print("Output directory:", OUT_DIR)
    print("Contact sheet:", contact_path)
    print("Selection report:", report_path)


if __name__ == "__main__":
    main()

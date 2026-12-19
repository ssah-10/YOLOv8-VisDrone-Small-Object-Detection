#!/usr/bin/env python3

import json
import time
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

COMMON_NAMES = [
    "person", "bicycle", "car",
    "motorcycle", "bus", "truck"
]

# Fine-tuned VisDrone prediction ID -> common evaluation ID
VISDRONE_PRED_MAP = {
    0: 0,   # pedestrian -> person
    1: 0,   # people -> person
    2: 1,   # bicycle
    3: 2,   # car
    9: 3,   # motor -> motorcycle (approximate)
    8: 4,   # bus
    5: 5,   # truck
}

# VisDrone ground-truth ID -> common evaluation ID
VISDRONE_GT_MAP = VISDRONE_PRED_MAP.copy()

IOU_THRESHOLDS = np.arange(0.50, 0.96, 0.05)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--weights",
        default="results/finetune_yolov8n/weights/best.pt"
    )
    parser.add_argument("--data", default="data.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default="0")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--max-det", type=int, default=300)
    return parser.parse_args()


def load_dataset(data_file):
    data_file = Path(data_file).resolve()

    with open(data_file) as f:
        config = yaml.safe_load(f)

    root = Path(config["path"])
    if not root.is_absolute():
        root = (data_file.parent / root).resolve()

    image_dir = root / "images" / "test"
    label_dir = root / "labels" / "test"

    if not image_dir.is_dir() or not label_dir.is_dir():
        raise FileNotFoundError("Test image or label directory missing.")

    return image_dir, label_dir


def load_ground_truth(label_path):
    boxes = []
    classes = []

    if not label_path.exists():
        return np.empty((0, 4)), np.empty((0,), dtype=int)

    for line in label_path.read_text().splitlines():
        parts = line.split()

        if len(parts) != 5:
            continue

        try:
            cls = int(parts[0])
            xc, yc, w, h = map(float, parts[1:])

            if cls not in VISDRONE_GT_MAP:
                continue

            boxes.append([
                xc - w / 2,
                yc - h / 2,
                xc + w / 2,
                yc + h / 2
            ])
            classes.append(VISDRONE_GT_MAP[cls])

        except ValueError:
            continue

    return (
        np.asarray(boxes, dtype=float).reshape(-1, 4),
        np.asarray(classes, dtype=int)
    )


def box_iou(box, boxes):
    if len(boxes) == 0:
        return np.empty(0)

    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

    area1 = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    area2 = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0, boxes[:, 3] - boxes[:, 1]
    )

    union = area1 + area2 - intersection
    return intersection / np.maximum(union, 1e-12)


def evaluate_class(predictions, ground_truth, class_id, iou_threshold):
    total_gt = sum(
        int(np.sum(gt["classes"] == class_id))
        for gt in ground_truth
    )

    detections = []

    for image_index, pred in enumerate(predictions):
        mask = pred["classes"] == class_id

        for box, score in zip(pred["boxes"][mask], pred["scores"][mask]):
            detections.append((float(score), image_index, box))

    detections.sort(key=lambda x: x[0], reverse=True)

    matched = [
        np.zeros(len(gt["boxes"]), dtype=bool)
        for gt in ground_truth
    ]

    tp = np.zeros(len(detections))
    fp = np.zeros(len(detections))

    for index, (_, image_index, box) in enumerate(detections):
        gt = ground_truth[image_index]

        class_mask = gt["classes"] == class_id
        gt_boxes = gt["boxes"][class_mask]
        original_indices = np.where(class_mask)[0]

        if len(gt_boxes) == 0:
            fp[index] = 1
            continue

        ious = box_iou(box, gt_boxes)
        order = np.argsort(ious)[::-1]

        found = False

        for candidate in order:
            original_index = original_indices[candidate]

            if (
                ious[candidate] >= iou_threshold
                and not matched[image_index][original_index]
            ):
                matched[image_index][original_index] = True
                tp[index] = 1
                found = True
                break

        if not found:
            fp[index] = 1

    if total_gt == 0:
        return None

    if len(detections) == 0:
        return 0.0

    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(fp)

    recall = cumulative_tp / total_gt
    precision = cumulative_tp / np.maximum(
        cumulative_tp + cumulative_fp, 1e-12
    )

    recall_points = np.linspace(0, 1, 101)
    interpolated = []

    for point in recall_points:
        valid = precision[recall >= point]
        interpolated.append(np.max(valid) if len(valid) else 0.0)

    return float(np.mean(interpolated))


def calculate_metrics(predictions, ground_truth, conf_threshold):
    per_class = {}
    ap50_values = []
    ap_all_values = []
    precision_values = []
    recall_values = []

    for class_id, name in enumerate(COMMON_NAMES):
        aps = []

        for iou_threshold in IOU_THRESHOLDS:
            ap = evaluate_class(
                predictions,
                ground_truth,
                class_id,
                float(iou_threshold)
            )

            if ap is not None:
                aps.append(ap)

        if not aps:
            continue

        ap50 = aps[0]
        ap5095 = float(np.mean(aps))

        tp = fp = fn = 0

        for image_index, pred in enumerate(predictions):
            gt = ground_truth[image_index]

            pred_mask = (
                (pred["classes"] == class_id)
                & (pred["scores"] >= conf_threshold)
            )

            gt_mask = gt["classes"] == class_id

            pred_boxes = pred["boxes"][pred_mask]
            gt_boxes = gt["boxes"][gt_mask]

            matched = set()

            for box in pred_boxes:
                ious = box_iou(box, gt_boxes)

                if len(ious) == 0:
                    fp += 1
                    continue

                order = np.argsort(ious)[::-1]
                found = False

                for candidate in order:
                    if ious[candidate] >= 0.5 and candidate not in matched:
                        matched.add(candidate)
                        tp += 1
                        found = True
                        break

                if not found:
                    fp += 1

            fn += len(gt_boxes) - len(matched)

        precision_fixed = tp / max(tp + fp, 1)
        recall_fixed = tp / max(tp + fn, 1)

        per_class[name] = {
            "AP50": ap50,
            "AP50_95": ap5095,
            "precision": precision_fixed,
            "recall": recall_fixed,
            "ground_truth_objects": sum(
                int(np.sum(gt["classes"] == class_id))
                for gt in ground_truth
            )
        }

        ap50_values.append(ap50)
        ap_all_values.append(ap5095)
        precision_values.append(precision_fixed)
        recall_values.append(recall_fixed)

    return {
        "precision": float(np.mean(precision_values)),
        "recall": float(np.mean(recall_values)),
        "mAP50": float(np.mean(ap50_values)),
        "mAP50_95": float(np.mean(ap_all_values)),
        "per_class": per_class
    }


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is not available.")

    image_dir, label_dir = load_dataset(args.data)
    image_paths = sorted(image_dir.glob("*.jpg"))

    if not image_paths:
        raise RuntimeError("No test images found.")

    model = YOLO(args.weights)

    print("=" * 60)
    print("FINE-TUNED YOLOv8n EVALUATION")
    print("=" * 60)
    print("Model:", args.weights)
    print("Images:", len(image_paths))
    print("Image size:", args.imgsz)
    print("Confidence threshold for P/R:", args.conf)
    print("NMS IoU:", 0.70)
    print("Maximum detections:", args.max_det)
    print("GPU:", torch.cuda.get_device_name(0))

    warmup_images = []

    for path in image_paths[:min(args.warmup, len(image_paths))]:
        image = cv2.imread(str(path))
        if image is None:
            raise RuntimeError(f"Cannot read warm-up image: {path}")
        warmup_images.append(image)

    if warmup_images:
        model.predict(
            source=warmup_images,
            imgsz=args.imgsz,
            conf=0.001,
            iou=0.7,
            max_det=args.max_det,
            device=args.device,
            verbose=False,
            stream=False
        )
        torch.cuda.synchronize()

    print(f"Warm-up images: {len(warmup_images)}")
    print(f"Evaluation batch size: {args.batch}")

    predictions = []
    ground_truth = []
    inference_times = []

    for start in range(0, len(image_paths), args.batch):
        batch_paths = image_paths[start:start + args.batch]
        batch_images = []

        for path in batch_paths:
            image = cv2.imread(str(path))
            if image is None:
                raise RuntimeError(f"Cannot read image: {path}")
            batch_images.append(image)

        torch.cuda.synchronize()
        start_time = time.perf_counter()

        results = model.predict(
            source=batch_images,
            imgsz=args.imgsz,
            conf=0.001,
            iou=0.7,
            max_det=args.max_det,
            device=args.device,
            verbose=False,
            stream=False
        )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start_time
        inference_times.append(elapsed / len(batch_paths))

        for path, result in zip(batch_paths, results):
            boxes = result.boxes

            pred_boxes = []
            pred_classes = []
            pred_scores = []

            if boxes is not None and len(boxes):
                xyxy = boxes.xyxy.cpu().numpy()
                classes = boxes.cls.cpu().numpy().astype(int)
                scores = boxes.conf.cpu().numpy()

                h, w = result.orig_shape

                for box, cls, score in zip(xyxy, classes, scores):
                    if cls not in VISDRONE_PRED_MAP:
                        continue

                    x1, y1, x2, y2 = box

                    pred_boxes.append([
                        x1 / w, y1 / h, x2 / w, y2 / h
                    ])
                    pred_classes.append(VISDRONE_PRED_MAP[cls])
                    pred_scores.append(float(score))

            predictions.append({
                "boxes": np.asarray(
                    pred_boxes, dtype=float
                ).reshape(-1, 4),
                "classes": np.asarray(pred_classes, dtype=int),
                "scores": np.asarray(pred_scores, dtype=float)
            })

            gt_boxes, gt_classes = load_ground_truth(
                label_dir / f"{path.stem}.txt"
            )

            ground_truth.append({
                "boxes": gt_boxes,
                "classes": gt_classes
            })

        completed = min(start + args.batch, len(image_paths))
        print(f"Processed {completed}/{len(image_paths)} images")

    metrics = calculate_metrics(
        predictions,
        ground_truth,
        args.conf
    )

    average_time_ms = (
        sum(inference_times) / len(image_paths) * 1000
    )

    metrics["inference_time_ms"] = average_time_ms
    metrics["fps"] = 1000 / average_time_ms
    metrics["batch_size"] = args.batch
    metrics["warmup_images"] = len(warmup_images)
    metrics["timing_protocol"] = (
        "YOLO prediction call; image loading excluded; "
        "GPU synchronized; warm-up excluded"
    )
    metrics["timing_type"] = (
        "single-image latency" if args.batch == 1
        else "batched throughput per image"
    )
    metrics["images_evaluated"] = len(image_paths)
    metrics["confidence_threshold"] = args.conf
    metrics["prediction_confidence_floor"] = 0.001
    metrics["nms_iou"] = 0.7
    metrics["max_det"] = args.max_det
    metrics["image_size"] = args.imgsz
    metrics["iou_thresholds"] = IOU_THRESHOLDS.tolist()
    metrics["model"] = args.weights
    metrics["device"] = torch.cuda.get_device_name(0)
    metrics["evaluation"] = "six common categories"
    metrics["class_mapping"] = (
        "VisDrone pedestrian and people -> person; "
        "motor -> motorcycle (approximate); "
        "bicycle, car, bus and truck mapped directly"
    )

    output_dir = Path("results/finetuned_common")
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    prediction_records = []

    for path, pred in zip(image_paths, predictions):
        prediction_records.append({
            "image": path.name,
            "boxes": pred["boxes"].tolist(),
            "classes": pred["classes"].tolist(),
            "scores": pred["scores"].tolist()
        })

    with open(output_dir / "predictions.json", "w") as f:
        json.dump(prediction_records, f)

    print("\n" + "=" * 60)
    print("FINE-TUNED RESULTS")
    print("=" * 60)

    for key in ["precision", "recall", "mAP50", "mAP50_95"]:
        print(f"{key}: {metrics[key]:.4f}")

    print(f"Inference time: {average_time_ms:.2f} ms/image")
    print(f"Throughput: {metrics['fps']:.2f} images/second")

    print("\nPer-class results:")

    for name, values in metrics["per_class"].items():
        print(
            f"{name:12s} "
            f"AP50={values['AP50']:.4f} "
            f"AP50-95={values['AP50_95']:.4f}"
        )

    print(f"\nSaved results to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()

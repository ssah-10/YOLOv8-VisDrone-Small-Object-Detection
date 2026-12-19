import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("results/graphs")
OUT.mkdir(parents=True, exist_ok=True)

# Read the actual 50-epoch training log.
with open("results/finetune_yolov8n/results.csv", newline="") as f:
    rows = list(csv.DictReader(f))

epochs = [int(r["epoch"]) + 1 for r in rows]

# Training and validation loss curves.
loss_groups = [
    ("box_loss", "Box Loss", "Box loss"),
    ("cls_loss", "Classification Loss", "Classification loss"),
    ("dfl_loss", "Distribution Focal Loss", "DFL loss"),
]

for key, title, ylabel in loss_groups:
    train = [float(r[f"train/{key}"]) for r in rows]
    val = [float(r[f"val/{key}"]) for r in rows]

    plt.figure(figsize=(9, 5))
    plt.plot(epochs, train, label="Training", linewidth=2)
    plt.plot(epochs, val, label="Validation", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(f"{title}: Training vs Validation")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / f"{key}_curve.png", dpi=300)
    plt.close()

# Six-class common-category comparison.
names = ["Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"]

baseline = [39.2865, 3.6542, 5.6341, 3.0787]
finetuned = [51.31, 31.22, 30.82, 17.70]

x = np.arange(len(names))
width = 0.35

plt.figure(figsize=(10, 6))
plt.bar(x - width/2, baseline, width, label="Baseline")
plt.bar(x + width/2, finetuned, width, label="Fine-tuned")
plt.xticks(x, names)
plt.ylabel("Percentage (%)")
plt.title("Baseline vs Fine-Tuned YOLOv8n")
plt.grid(axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "baseline_vs_finetuned_metrics.png", dpi=300)
plt.close()

# Inference latency comparison.
latencies = [3.0011, 3.11]
labels = ["Baseline", "Fine-tuned"]

plt.figure(figsize=(7, 5))
bars = plt.bar(labels, latencies)
plt.ylabel("Milliseconds per image")
plt.title("Inference Latency Comparison")
plt.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, latencies):
    plt.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height(),
        f"{value:.2f} ms",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.savefig(OUT / "inference_latency.png", dpi=300)
plt.close()

print("Graphs generated successfully:")
for path in sorted(OUT.glob("*.png")):
    print(f"{path} ({path.stat().st_size / 1024:.1f} KB)")

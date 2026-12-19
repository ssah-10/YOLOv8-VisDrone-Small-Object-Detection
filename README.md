# Small Object Detection Using YOLOv8
### Baseline vs Fine-Tuned Model on VisDrone2019-DET

This project evaluates the effect of fine-tuning YOLOv8n for small-object detection in aerial imagery using the VisDrone2019-DET dataset.

**Student:** Syed Shabih Ali Haider  
**Course:** AI 375 — Computer Vision  
**Institution:** UMT Lahore

---

## 1. Project Overview

Two YOLOv8n models are compared:

- **Baseline:** COCO-pretrained YOLOv8n.
- **Fine-tuned:** YOLOv8n trained for 50 epochs on VisDrone2019-DET.

Both models are evaluated on the same labelled test-dev images using a common six-class mapping. A separate native ten-class evaluation is also included.

### Key Results

| Metric | Baseline | Fine-tuned |
|---|---:|---:|
| Precision | 39.29% | **51.31%** |
| Recall | 3.65% | **31.22%** |
| mAP@0.5 | 5.63% | **30.82%** |
| mAP@0.5:0.95 | 3.08% | **17.70%** |
| Inference latency | 3.00 ms | 3.11 ms |

The fine-tuned model improves mAP@0.5 by 25.19 percentage points and recall by 27.57 percentage points.

## 2. Performance Comparison

### Baseline vs Fine-Tuned Metrics

![Performance comparison](Results/Graphs/baseline_vs_finetuned_metrics.png)

### Inference Latency

![Inference latency](Results/Graphs/inference_latency.png)

### Training Loss Curves

| Box Loss | Classification Loss | Distribution Focal Loss |
|---|---|---|
| ![Box loss](Results/Graphs/box_loss_curve.png) | ![Classification loss](Results/Graphs/cls_loss_curve.png) | ![DFL loss](Results/Graphs/dfl_loss_curve.png) |

---

## 3. Training Visualizations

The following plots were generated during YOLOv8 fine-tuning.

### Training Results

![Training results](Results/Training/finetune_yolov8n/results.svg)

### Precision, Recall and F1 Curves

![Precision curve](Results/Training/finetune_yolov8n/BoxP_curve.svg)

![Recall curve](Results/Training/finetune_yolov8n/BoxR_curve.svg)

![F1 curve](Results/Training/finetune_yolov8n/BoxF1_curve.svg)

### Precision-Recall Curve

![PR curve](Results/Training/finetune_yolov8n/BoxPR_curve.svg)

### Confusion Matrices

![Confusion matrix](Results/Training/finetune_yolov8n/confusion_matrix.svg)

![Normalized confusion matrix](Results/Training/finetune_yolov8n/confusion_matrix_normalized.svg)

## 4. Native Ten-Class Evaluation

The fine-tuned model was also evaluated using the original ten VisDrone classes. This evaluation is separate from the six-class baseline comparison.

| Metric | Fine-tuned model |
|---|---:|
| Precision | 37.97% |
| Recall | 29.29% |
| mAP@0.5 | 26.50% |
| mAP@0.5:0.95 | 14.74% |

### Precision-Recall and Confidence Curves

![Ten-class PR curve](Results/Evaluation/finetuned_visdrone10_test_maxdet1000/BoxPR_curve.svg)

![Ten-class F1 curve](Results/Evaluation/finetuned_visdrone10_test_maxdet1000/BoxF1_curve.svg)

![Ten-class precision curve](Results/Evaluation/finetuned_visdrone10_test_maxdet1000/BoxP_curve.svg)

![Ten-class recall curve](Results/Evaluation/finetuned_visdrone10_test_maxdet1000/BoxR_curve.svg)

### Confusion Matrices

![Ten-class confusion matrix](Results/Evaluation/finetuned_visdrone10_test_maxdet1000/confusion_matrix.svg)

![Ten-class normalized confusion matrix](Results/Evaluation/finetuned_visdrone10_test_maxdet1000/confusion_matrix_normalized.svg)

---

## 5. Ground-Truth Visualizations

Sample aerial images with ground-truth annotations:

![Ground truth contact sheet](Results/Visualizations/Ground_Truth/contact_sheet.jpg)

---

## 6. Baseline vs Fine-Tuned Predictions

The following paired visualizations compare predictions from both models on selected test images.

![Paired comparison contact sheet](Results/Visualizations/Paired_Comparisons/comparison_contact_sheet.jpg)

### Individual Comparisons

![Comparison 1](Results/Visualizations/Paired_Comparisons/comparison_1_0000073_03155_d_0000004.jpg)

![Comparison 2](Results/Visualizations/Paired_Comparisons/comparison_2_9999938_00000_d_0000300.jpg)

![Comparison 3](Results/Visualizations/Paired_Comparisons/comparison_3_9999979_00000_d_0000029.jpg)

![Comparison 4](Results/Visualizations/Paired_Comparisons/comparison_4_0000074_16210_d_0000032.jpg)

![Comparison 5](Results/Visualizations/Paired_Comparisons/comparison_5_9999938_00000_d_0000170.jpg)

## 7. Live Camera Demonstration

The fine-tuned YOLOv8n model was tested using a live Android IP Webcam stream.

- Model: Fine-tuned YOLOv8n (`best.pt`)
- Input resolution: 640
- Confidence threshold: 0.25
- Device: NVIDIA GPU
- Recorded demonstration: 18.45 seconds at 20 FPS

### Demo Preview

![Animated live YOLOv8 detection demo](Demo/live_demo.gif)

![Live detection demo frame](Demo/live_demo_frame.jpg)

**[▶ Watch or download the live demonstration](Demo/live_demo.mp4)**

---

## 8. Dataset

Dataset: VisDrone2019-DET

| Split | Images | Valid Objects |
|---|---:|---:|
| Train | 6,471 | 343,204 |
| Validation | 548 | 38,759 |
| Test-dev | 1,610 | 75,102 |
| **Total** | **8,629** | **457,065** |

The dataset contains ten object categories:

Pedestrian, People, Bicycle, Car, Van, Truck, Tricycle, Awning-tricycle, Bus, and Motor.

The dataset is not redistributed in this repository. Download VisDrone2019-DET from its official source and follow the preparation instructions in `README.txt`.

---

## 9. Environment and Training

- Framework: PyTorch and Ultralytics YOLOv8
- Model: YOLOv8n
- GPU: NVIDIA GeForce RTX 5060 Ti (16 GB VRAM)
- Training epochs: 50
- Image size: 640 × 640
- Batch size: 16
- Optimizer: SGD
- Random seed: 42

The trained model weights (`best.pt` and `last.pt`) are provided in the `Models/` directory.

---

## 10. Repository Contents

- `Code/scripts/` — dataset preparation, training evaluation, visualization, and live demo scripts.
- `Models/` — baseline and fine-tuned model weights.
- `Results/Graphs/` — performance comparison and training loss graphs.
- `Results/Training/` — training plots, metrics, and batch visualizations.
- `Results/Evaluation/` — six-class and native ten-class evaluation results.
- `Results/Visualizations/` — ground-truth and paired prediction comparisons.
- `Demo/` — recorded live camera demonstration.
- `data.yaml` — YOLO dataset configuration.
- `Technical_Report.pdf` — five-page technical report.
- `README.txt` — detailed setup, execution, and reproducibility instructions.

### Directory Structure

```text
.
├── Code
│   └── scripts
│       ├── common.py
│       ├── evaluate_baseline.py
│       ├── evaluate_finetuned.py
│       ├── inspect_dataset.py
│       ├── live_demo.py
│       ├── plot_results.py
│       ├── prepare_dataset.py
│       ├── visualize_comparison.py
│       └── visualize_ground_truth.py
├── data.yaml
├── Demo
│   ├── live_demo_frame.jpg
│   ├── live_demo.gif
│   └── live_demo.mp4
├── Models
│   ├── best.pt
│   ├── last.pt
│   └── yolov8n.pt
├── README.md
├── README.txt
├── Results
│   ├── Dataset_Statistics
│   │   ├── class_counts.csv
│   │   ├── dataset_stats.json
│   │   ├── inspect_dataset.log
│   │   ├── inspection.json
│   │   ├── prepare_dataset.log
│   │   ├── test_image_index.csv
│   │   ├── train_image_index.csv
│   │   └── val_image_index.csv
│   ├── Evaluation
│   │   ├── baseline_corrected
│   │   ├── finetuned_common
│   │   └── finetuned_visdrone10_test_maxdet1000
│   ├── Graphs
│   │   ├── baseline_vs_finetuned_metrics.png
│   │   ├── box_loss_curve.png
│   │   ├── cls_loss_curve.png
│   │   ├── dfl_loss_curve.png
│   │   └── inference_latency.png
│   ├── Training
│   │   └── finetune_yolov8n
│   └── Visualizations
│       ├── Ground_Truth
│       └── Paired_Comparisons
└── Technical_Report.pdf

17 directories, 32 files
```

---

## 11. Technical Report

See [`Technical_Report.pdf`](Technical_Report.pdf) for methodology, implementation, evaluation protocols, results, limitations, and conclusions.

For detailed commands and reproducibility instructions, see [`README.txt`](README.txt).

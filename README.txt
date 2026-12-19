COMPUTER VISION ASSIGNMENT 2
SMALL OBJECT DETECTION USING YOLOv8
BASELINE VS FINE-TUNED MODEL

============================================================
1. PROJECT OVERVIEW
============================================================

This project evaluates the effect of fine-tuning YOLOv8n on
small-object detection using the VisDrone2019-DET dataset.

Two models are compared:

1. Baseline: COCO-pretrained YOLOv8n without fine-tuning.
2. Fine-tuned: YOLOv8n trained on the VisDrone training split.

Both models are evaluated on the same labelled test-dev images
using a common six-class mapping for a fair comparison.

A separate native ten-class evaluation is also provided for
the fine-tuned model.

============================================================
2. PROJECT STRUCTURE
============================================================

Code/
    scripts/                  Python source scripts

Models/
    yolov8n.pt                Original pretrained checkpoint
    best.pt                   Best fine-tuned checkpoint
    last.pt                   Final training checkpoint

Results/
    Evaluation/               Evaluation metrics and predictions
    Training/                 Training logs and model plots
    Graphs/                   Comparison and loss graphs
    Visualizations/
        Ground_Truth/
        Paired_Comparisons/
    Dataset_Statistics/       Dataset inspection and statistics

Demo/
    live_demo.mp4              Live camera detection recording

data.yaml                     Dataset configuration
README.txt                    Project documentation

============================================================
3. DATASET
============================================================

Dataset: VisDrone2019-DET

Splits:
    Training:   6,471 images
    Validation:   548 images
    Test-dev:   1,610 images

The prepared dataset contains:
    Training:   343,204 valid objects
    Validation:  38,759 valid objects
    Test-dev:    75,102 valid objects

Ten dataset categories:
pedestrian, people, bicycle, car, van, truck, tricycle,
awning-tricycle, bus, motor.

The test-dev split is the labelled test split used in this
project; it is not the unlabelled challenge test set.

The prepared dataset is not included because of its size.
Download the VisDrone2019-DET train, validation and test-dev
archives and run the provided dataset inspection and preparation
scripts to recreate it.

The prepared dataset uses YOLO-format annotations.

============================================================
4. ENVIRONMENT
============================================================

Development platform:
    OS: Ubuntu 24.04.5 LTS
    Python: 3.12.3
    GPU: NVIDIA GeForce RTX 5060 Ti (16 GB VRAM)
    CPU: AMD Ryzen 9 7900X
    RAM: 32 GB

Main libraries:
    PyTorch 2.11.0+cu128
    torchvision 0.26.0+cu128
    Ultralytics 8.4.247
    OpenCV 5.1.0
    NumPy 2.5.5
    Matplotlib

Create a virtual environment and install dependencies:

    uv venv
    source .venv/bin/activate
    uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    uv pip install ultralytics opencv-python numpy pyyaml pillow tqdm matplotlib

Verify GPU availability:

    python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"

============================================================
5. TRAINING CONFIGURATION
============================================================

Architecture: YOLOv8n
Pretrained weights: yolov8n.pt
Dataset: VisDrone2019-DET
Epochs: 50
Batch size: 16
Image size: 640 x 640
Optimizer: SGD
Initial learning rate: 0.01
Final learning rate factor: 0.01
Momentum: 0.937
Weight decay: 0.0005
Warmup epochs: 3
Workers: 8
Random seed: 42
Deterministic training: Enabled
Cosine learning rate schedule: Enabled
Early stopping patience: 15

Training was performed using the training split.
The validation split was used for monitoring and model selection.
The test-dev split was reserved for final evaluation.

============================================================
6. EVALUATION
============================================================

The baseline and fine-tuned models were evaluated on the same
1,610 labelled test-dev images at image size 640.

Common-class comparison:
    Precision threshold: 0.25
    Prediction confidence floor for AP: 0.001
    NMS IoU threshold: 0.70
    Maximum detections: 300
    AP IoU thresholds: 0.50 to 0.95
    Batch size: 1
    Warmup images: 20

Common categories:
    person, bicycle, car, motorcycle, bus, truck.

Mapping:
    pedestrian and people -> person
    motor -> motorcycle
    bicycle, car, bus and truck retain their corresponding
    common category.

Van, tricycle and awning-tricycle are excluded from the
six-class comparison.

The motor-to-motorcycle mapping is an approximate semantic
mapping and should be considered when interpreting results.

Precision and recall are measured at a fixed confidence
threshold. AP is calculated using ranked detections.

A separate native ten-class evaluation of the fine-tuned model
is provided in Results/Evaluation. It uses max_det=1000 to
accommodate crowded images. Do not directly compare its metrics
with the six-class custom comparison.

============================================================
7. REPORTED SIX-CLASS RESULTS
============================================================

Metric                 Baseline       Fine-tuned
Precision              39.29%         51.31%
Recall                  3.65%         31.22%
mAP@0.5                 5.63%         30.82%
mAP@0.5:0.95             3.08%         17.70%
Inference time          3.00 ms        3.11 ms
Throughput               333.21         321.55 images/s

Fine-tuning substantially improved recall and mean average
precision, with a small increase in measured inference latency.

These throughput values are reciprocal per-image inference
latency measurements under the evaluation setup. They are not
the live camera FPS.

============================================================
8. HOW TO RUN
============================================================

Run commands from the project root.

Dataset inspection:

    python Code/scripts/inspect_dataset.py --help

Dataset preparation:

    python Code/scripts/prepare_dataset.py --help

Baseline evaluation:

    python Code/scripts/evaluate_baseline.py --help

Fine-tuned evaluation:

    python Code/scripts/evaluate_finetuned.py --help

Plot generation:

    python Code/scripts/plot_results.py

Paired visualizations:

    python Code/scripts/visualize_comparison.py --help

Live camera demonstration:

    python Code/scripts/live_demo.py

The dataset scripts may require the original VisDrone archives
and a correctly configured data.yaml.

The live demo requires a compatible camera stream. Update the
camera URL in live_demo.py to match the local camera address.

============================================================
9. VISUALIZATIONS AND DEMONSTRATION
============================================================

The Results folder contains:
    - Training loss curves
    - Baseline versus fine-tuned metric graph
    - Inference latency comparison
    - Ground-truth visualizations
    - Five paired baseline/fine-tuned comparisons
    - Dataset statistics and evaluation outputs

The Demo folder contains an approximately 18.45-second
annotated live camera demonstration.

The live demonstration uses a phone camera stream. It illustrates
real-time inference but is not an aerial-domain benchmark.

============================================================
10. REPRODUCIBILITY AND LIMITATIONS
============================================================

The training configuration, evaluation metrics, prediction
outputs, source scripts and model checkpoints are included.

The original dataset and virtual environment are excluded to
keep the submission size manageable.

The six-class comparison uses a common semantic mapping because
the baseline COCO checkpoint and VisDrone have different class
definitions.

Small, distant, occluded and densely packed objects remain
challenging. Performance also varies by category.


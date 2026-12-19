import cv2
import time
from pathlib import Path
from ultralytics import YOLO

# Configuration
CAMERA_URL = "http://192.168.0.105:8080/video"
MODEL_PATH = "results/finetune_yolov8n/weights/best.pt"
OUTPUT_PATH = "results/live_demo.mp4"

IMG_SIZE = 640
CONFIDENCE = 0.25
RECORD_SECONDS = 20

# Load model
print("Loading fine-tuned YOLOv8n model...")
model = YOLO(MODEL_PATH)

# Connect camera
print("Connecting to Android IP Webcam...")
cap = cv2.VideoCapture(CAMERA_URL)

if not cap.isOpened():
    raise RuntimeError("Could not open camera stream.")

# Configure output video
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

Path("results").mkdir(exist_ok=True)

fps_record = 20
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = None

start_time = time.time()
frame_count = 0
fps = 0.0
fps_start = time.time()
fps_frames = 0

print("\nLive detection started.")
print("Recording for 20 seconds.")
print("Press Q to stop early.\n")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera frame unavailable. Retrying...")
        continue

    # Run YOLO detection
    results = model.predict(
        source=frame,
        imgsz=IMG_SIZE,
        conf=CONFIDENCE,
        device=0,
        verbose=False
    )

    annotated = results[0].plot()

    # FPS calculation
    fps_frames += 1
    elapsed = time.time() - fps_start

    if elapsed >= 1.0:
        fps = fps_frames / elapsed
        fps_frames = 0
        fps_start = time.time()

    # Add demonstration information
    cv2.putText(
        annotated,
        f"YOLOv8n Fine-Tuned | FPS: {fps:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    elapsed_total = time.time() - start_time
    remaining = max(0, RECORD_SECONDS - elapsed_total)

    cv2.putText(
        annotated,
        f"Recording: {remaining:.1f}s",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    # Initialize video writer using actual frame dimensions
    if writer is None:
        height, width = annotated.shape[:2]
        writer = cv2.VideoWriter(
            OUTPUT_PATH,
            fourcc,
            fps_record,
            (width, height)
        )

        if not writer.isOpened():
            raise RuntimeError("Could not create output video.")

    writer.write(annotated)

    cv2.imshow("YOLOv8n Live Object Detection", annotated)

    frame_count += 1

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("Stopped manually.")
        break

    if elapsed_total >= RECORD_SECONDS:
        break

cap.release()

if writer is not None:
    writer.release()

cv2.destroyAllWindows()

print("\nDemo completed.")
print("Frames recorded:", frame_count)
print("Video saved to:", OUTPUT_PATH)
print("Video size:", Path(OUTPUT_PATH).stat().st_size, "bytes")

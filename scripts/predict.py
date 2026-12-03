
from ultralytics import YOLO
from pathlib import Path
import cv2

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "best.pt"
# Enter the path of your custom image here
IMAGE_PATH = BASE_DIR / r"C:\Users\Admin\Downloads\test.jpg"

# Detection confidence threshold
CONFIDENCE = 0.40

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

print("Loading trained YOLO model...")

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully!")
print("Classes:", model.names)

# ==========================================
# 3. CHECK IMAGE
# ==========================================

if not IMAGE_PATH.exists():
    raise FileNotFoundError(
        f"Image not found: {IMAGE_PATH}"
    )

# ==========================================
# 4. RUN PREDICTION
# ==========================================

print("\nRunning PPE detection...")

results = model.predict(
    source=str(IMAGE_PATH),
    conf=CONFIDENCE,
    imgsz=640,
    save=True,
    show=False,
    device=0,
    project=str(BASE_DIR / "runs" / "predictions"),
    name="custom_image",
    exist_ok=True
)

# ==========================================
# 5. DISPLAY DETECTION SUMMARY
# ==========================================

for result in results:

    print("\n========== DETECTION RESULTS ==========")

    if result.boxes is None or len(result.boxes) == 0:
        print("No objects detected.")
        continue

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        class_name = model.names[class_id]

        print(
            f"{class_name} : "
            f"{confidence * 100:.2f}% confidence"
        )

    print("======================================")

print("\nPrediction completed!")

print(
    "Annotated image saved at:",
    BASE_DIR / "runs" / "predictions" / "custom_image"
)

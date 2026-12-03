
"""
Workplace Safety Monitoring
YOLO11s PPE Detection Training

Model: YOLO11s
Pretrained weights: yolo11s.pt
Image size: 640
GPU: NVIDIA RTX 4050 (6 GB VRAM)
"""

from pathlib import Path
import yaml
import torch
from ultralytics import YOLO


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "PPE_Construction-2"
DATA_YAML = DATASET_DIR / "data.yaml"

MODEL_NAME = "yolo11s.pt"

EPOCHS = 100
IMAGE_SIZE = 640
BATCH_SIZE = 2
PATIENCE = 20
WORKERS = 0

DEVICE = 0 if torch.cuda.is_available() else "cpu"

PROJECT_NAME = str(BASE_DIR / "runs" / "detect")
EXPERIMENT_NAME = "ppe_yolo11s"


# ==========================================
# 2. DATASET VALIDATION
# ==========================================

def validate_dataset():

    print("\nChecking dataset configuration...")

    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"data.yaml not found at: {DATA_YAML}\n"
            "Check your dataset folder location."
        )

    with open(DATA_YAML, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError("Invalid data.yaml configuration.")

    if "train" not in data or "val" not in data:
        raise ValueError(
            "data.yaml must contain both train and val paths."
        )

    if "names" not in data:
        raise ValueError("Class names are missing from data.yaml.")

    print("\nDataset configuration:")
    print("----------------------")

    print("Train path:", data["train"])
    print("Validation path:", data["val"])
    print("Number of classes:", data.get("nc", len(data["names"])))
    print("Class names:", data["names"])

    if data.get("nc", len(data["names"])) != len(data["names"]):
        raise ValueError(
            "Mismatch between nc and the number of class names."
        )

    return data


# ==========================================
# 3. DEVICE INFORMATION
# ==========================================

def display_device_info():

    print("\nTraining Device")
    print("----------------------")

    if torch.cuda.is_available():

        print("CUDA available: Yes")
        print("GPU:", torch.cuda.get_device_name(0))

        print(
            "GPU memory:",
            round(
                torch.cuda.get_device_properties(0).total_memory
                / (1024 ** 3),
                2
            ),
            "GB"
        )

    else:
        print("CUDA unavailable. Training on CPU.")


# ==========================================
# 4. MODEL TRAINING
# ==========================================

def train_model():

    print("\nLoading pretrained YOLO11s model...")

    model = YOLO(MODEL_NAME)

    print("\nStarting PPE detection training...")

    results = model.train(

        # Dataset
        data=str(DATA_YAML),

        # Training configuration
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        patience=PATIENCE,

        # Hardware configuration
        device=DEVICE,
        workers=WORKERS,
        amp=True,
        cache=False,

        # Optimization
        optimizer="auto",
        seed=42,
        deterministic=True,

        # Augmentation
        fliplr=0.5,
        flipud=0.0,
        degrees=5.0,
        translate=0.1,
        scale=0.3,
        mosaic=1.0,
        close_mosaic=10,

        # Saving
        project=PROJECT_NAME,
        name=EXPERIMENT_NAME,
        exist_ok=True,
        save=True,
        save_period=10,

        # Monitoring
        plots=True,
        verbose=True
    )

    print("\nTraining completed!")

    best_model_path = (
        Path(PROJECT_NAME)
        / EXPERIMENT_NAME
        / "weights"
        / "best.pt"
    )

    last_model_path = (
        Path(PROJECT_NAME)
        / EXPERIMENT_NAME
        / "weights"
        / "last.pt"
    )

    print("\nModel checkpoints:")
    print("Best model:", best_model_path)
    print("Last model:", last_model_path)

    return results


# ==========================================
# 5. MAIN
# ==========================================

if __name__ == "__main__":

    print("=" * 55)
    print("WORKPLACE SAFETY MONITORING")
    print("YOLO11s PPE DETECTION TRAINING")
    print("=" * 55)

    validate_dataset()

    display_device_info()

    train_model()

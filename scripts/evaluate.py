
from ultralytics import YOLO
from pathlib import Path
import torch


def main():

    BASE_DIR = Path(__file__).resolve().parent

    MODEL_PATH = (
        BASE_DIR / "runs" / "detect" /
        "ppe_yolo11s" / "weights" / "best.pt"
    )

    DATA_YAML = BASE_DIR / "PPE_Construction-2" / "data.yaml"

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_YAML}")

    device = 0 if torch.cuda.is_available() else "cpu"

    model = YOLO(str(MODEL_PATH))

    print("Evaluating best.pt on validation dataset...")
    print("Classes:", model.names)

    results = model.val(
        data=str(DATA_YAML),
        split="val",
        imgsz=640,
        batch=1,
        device=device,
        workers=0,
        plots=True,
        project=str(BASE_DIR / "runs" / "evaluation"),
        name="best_model_validation",
        exist_ok=True
    )

    print("\n========== BEST.PT VALIDATION PERFORMANCE ==========")

    print(f"Precision:  {results.box.mp:.4f}")
    print(f"Recall:     {results.box.mr:.4f}")
    print(f"mAP@50:     {results.box.map50:.4f}")
    print(f"mAP@50-95:  {results.box.map:.4f}")

    print("\n========== CLASS-WISE PERFORMANCE ==========")

    for class_id, class_name in model.names.items():

        print(f"\n{class_name}")
        print(f"Precision: {results.box.p[class_id]:.4f}")
        print(f"Recall:    {results.box.r[class_id]:.4f}")
        print(f"mAP@50:    {results.box.ap50[class_id]:.4f}")
        print(f"mAP@50-95: {results.box.maps[class_id]:.4f}")

    print("\nEvaluation completed!")


if __name__ == "__main__":
    main()

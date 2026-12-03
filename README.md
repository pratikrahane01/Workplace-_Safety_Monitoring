# Workplace Safety Monitoring Using Computer Vision

An AI/ML internship technical assignment project for automated Personal Protective Equipment (PPE) detection and worker-level safety compliance assessment on construction sites. The system combines a fine-tuned **YOLO11s** object detector, a **FastAPI** inference and compliance backend, and a **Streamlit** inspection dashboard.

- **Author:** Pratik Rahane
- **Degree:** B.Tech in Artificial Intelligence and Machine Learning
- **Live Demo (Streamlit Community Cloud):** [https://appapppy-nxqngtxcz7dc8srcne6ion.streamlit.app/](https://appapppy-nxqngtxcz7dc8srcne6ion.streamlit.app/) *(deployed from the `deployment` branch)*
---

## 1. Introduction

Construction and industrial sites require continuous verification that personnel wear mandatory safety gear—specifically hard hats (safety helmets) and high-visibility vests. Manual inspection across large or active job sites is time-consuming and prone to oversight.

This AI/ML internship technical assignment processes site photographs through a fine-tuned YOLO11s model trained on construction PPE data to detect workers (`Person`) alongside positive PPE detections (`helmet`, `vest`) and explicit violation detections (`no_helmet`, `no_vest`). A geometric compliance engine then pairs detected PPE items with individual workers to report per-worker status (`Compliant`, `Violation`, or `Inconclusive`) and site-wide compliance metrics.

---

## 2. Problem Statement

Manual PPE auditing on construction sites suffers from intermittent coverage, human fatigue, and delayed reporting. Conversely, naive object-detection pipelines that only count total helmets or vests in an image cannot answer the operational safety question: **which specific worker is compliant, which worker has a violation, and when is PPE visibility insufficient to make a determination?**

Furthermore, treating the mere absence of a `helmet` or `vest` bounding box as proof of a violation causes false alarms whenever a worker is partially occluded or seen from an angle where PPE is not clearly visible. A reliable safety monitoring prototype must separate confirmed violations (`no_helmet`, `no_vest`) from uncertain visibility (`Unknown` / `Inconclusive`).

---

## 3. Project Objectives

- Train and evaluate a YOLO11s object detection model capable of identifying `Person`, `helmet`, `no_helmet`, `vest`, and `no_vest` classes in construction environments.
- Decouple model inference into a reusable backend service (`detection_service.py`) that loads `models/best.pt` once at startup.
- Build a geometric PPE-to-worker association and compliance engine (`compliance_service.py`) that prevents duplicate PPE assignment across overlapping workers and avoids assuming compliance when PPE is undetected.
- Expose detection and compliance assessment through a clean FastAPI REST API (`POST /detect`, `GET /health`).
- Provide an industrial, restrained Streamlit web interface (`frontend/streamlit_app.py`) for uploading site images, visualizing annotated detections, and reviewing worker-level compliance summaries.

---

## 4. Key Features

- **Five-Class PPE Detection**: Identifies `Person`, `helmet`, `no_helmet`, `no_vest`, and `vest` using YOLO11s (`imgsz=640`, `conf=0.35`).
- **One-Time Model Initialization**: Loads `models/best.pt` once when the FastAPI detection service initializes rather than reloading per request.
- **Geometric Worker-PPE Association**: Maps head and torso PPE detections to individual workers using anatomical sub-regions, center-point containment, overlap ratios, and greedy one-to-one assignment.
- **Conservative Compliance Logic**: Distinguishes confirmed `Violation` (`no_helmet` / `no_vest`), confirmed `Compliant`, and `Inconclusive` (`Unknown` when PPE cannot be reliably associated).
- **Annotated Visual Output**: Returns a Base64-encoded annotated JPEG generated via Ultralytics `result.plot()` alongside structured JSON detections and compliance statistics.
- **Interactive Inspection Dashboard**: Streamlit frontend featuring backend health status monitoring, image upload and preview, downloadable annotated JPEG results, worker-wise compliance table, and violation breakdown.

---

## 5. Technology Stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| **Object Detection** | Ultralytics YOLO11s, PyTorch, Torchvision | Fine-tuned PPE & worker detection (`models/best.pt`) |
| **Computer Vision** | OpenCV (`opencv-python`), Pillow, NumPy | Image decoding, BGR processing, JPEG/Base64 encoding |
| **Backend API** | FastAPI, Uvicorn | REST endpoints (`/detect`, `/health`, `/`), OpenAPI docs |
| **Compliance Logic** | Python Standard Library (`math`, `typing`) | Geometric bounding-box association and compliance scoring |
| **Frontend UI** | Streamlit, `requests` | Industrial inspection dashboard and API client |
| **Dataset Tooling** | Roboflow, PyYAML | Dataset export (`PPE_Construction-2`) and YAML configuration |

---

## 6. System Architecture

```text
Image Upload
→ Streamlit Frontend (frontend/streamlit_app.py)
→ FastAPI Backend (backend/app/main.py → backend/app/routes/detection.py)
→ YOLO11s Detection Model (backend/app/services/detection_service.py)
→ Compliance Assessment Engine (backend/app/services/compliance_service.py)
→ JSON Response (detections, annotated_image Base64, compliance)
→ Annotated Image and Compliance Dashboard
```

### Request Lifecycle

1. The user uploads an image in Streamlit (`frontend/streamlit_app.py`) and clicks **Analyze Image**.
2. Streamlit sends a `multipart/form-data` `POST` request to the FastAPI backend (`http://127.0.0.1:8001/detect`).
3. `backend/app/routes/detection.py` validates the upload, decodes the bytes into an OpenCV BGR `numpy.ndarray`, and invokes `detect_objects(image)`.
4. `backend/app/services/detection_service.py` runs YOLO11s inference (`imgsz=640`, `conf=0.35`) and returns raw detections plus `result.plot()`.
5. `detection.py` passes `result["detections"]` to `assess_compliance()` in `backend/app/services/compliance_service.py`.
6. The annotated BGR image is JPEG-encoded via `cv2.imencode` and converted to Base64.
7. FastAPI returns the combined JSON payload, which Streamlit decodes and renders into the annotated viewer, KPI summary, worker-wise compliance table, and violation summary.

---

## 7. Project Directory Structure

```text
internship_model/
├── assets/
│   └── predictions/                   # Tracked sample inference outputs for README
│       ├── 1st.jpg
│       ├── scott-blake-x-ghf9LjrVg-unsplash.jpg
│       ├── test.jpg
│       └── tr.jpg
├── backend/
│   └── app/
│       ├── routes/
│       │   └── detection.py           # FastAPI router: POST /detect
│       ├── services/
│       │   ├── compliance_service.py  # Geometric PPE-to-worker compliance engine
│       │   └── detection_service.py   # One-time YOLO11s loader & detect_objects()
│       ├── utils/
│       │   └── image_utils.py         # Reserved utility module (currently empty)
│       └── main.py                    # FastAPI app setup, GET /, GET /health
├── dataset/                           # [Local-only / gitignored] Roboflow YOLOv11 dataset
│   └── PPE_Construction-2/            # 8,775 images across train, valid, and test splits
│       ├── train/                     # 7,852 images & labels
│       ├── valid/                     # 751 images & labels
│       ├── test/                      # 172 images & labels
│       ├── data.yaml                  # Dataset class and split configuration
│       ├── README.dataset.txt
│       └── README.roboflow.txt
├── frontend/
│   └── streamlit_app.py               # Streamlit safety monitoring dashboard
├── models/
│   └── best.pt                        # Fine-tuned YOLO11s weights
├── myenv/                             # [Local-only / gitignored] Python virtual environment
├── runs/                              # [Local-only / gitignored] Training, eval & prediction outputs
│   ├── detect/ppe_yolo11s/            # Training logs, plots, checkpoints (best.pt, last.pt, epoch*.pt)
│   ├── evaluation/
│   │   ├── best_model_validation/     # Validation evaluation plots
│   │   └── ppe_test_results/          # Test evaluation plots
│   └── predictions/custom_image/      # Sample inference output
├── scripts/
│   ├── evaluate.py                    # Validation evaluation script
│   ├── import.py                      # Roboflow dataset download script
│   ├── predict.py                     # Standalone single-image prediction script
│   ├── test_compliance.py             # Synthetic unit tests for compliance_service.py
│   └── train.py                       # YOLO11s training script
├── .gitignore
├── README.md
├── requirements.txt
└── yolo11s.pt                         # Pretrained YOLO11s base weights backup
```

### Local-Only Directories (`.gitignore`)

To keep the GitHub repository lightweight and free of environment-specific files, the following directories are excluded in `.gitignore` and exist locally only:

- `myenv/` — Local Python virtual environment (`venv/` and `.venv/` are also ignored).
- `dataset/` — Local copy of the `PPE_Construction-2` dataset (`8,775` images and labels).
- `runs/` — Local Ultralytics training checkpoints, curves, confusion matrices, and prediction outputs.

If you clone this repository without local `dataset/` or `runs/` directories:
1. **Obtain the dataset**: Download version 2 (`YOLOv11` format, `CC BY 4.0`) from [Roboflow Universe (`PPE_Construction`)](https://universe.roboflow.com/interns-workspace-eyboo/ppe_construction-bzojy) and place it at `dataset/PPE_Construction-2/` (or download via `scripts/import.py` using your own Roboflow API key).
2. **Obtain the trained model**: `models/best.pt` is not excluded by `.gitignore`. If `models/best.pt` is absent in your copy (for example, if Git LFS or file-size limits omit `.pt` binaries), retrain from `yolo11s.pt` using `scripts/train.py` after placing the dataset in `dataset/PPE_Construction-2/` and updating the script paths.

---

## 8. Dataset Information and Classes

The dataset (`dataset/PPE_Construction-2/`) was exported in YOLOv11 format from Roboflow (`PPE_Construction` v2, CC BY 4.0) and contains **8,775 images** across three splits:

| Split | Image Count | Label Files | Purpose |
| --- | --- | --- | --- |
| `train` | 7,852 | 7,852 | Model training (with augmented dataset versions) |
| `valid` | 751 | 751 | Validation and early-stopping selection |
| `test` | 172 | 172 | Held-out generalization evaluation |
| **Total** | **8,775** | **8,775** | — |

### Class Mapping (`data.yaml` & `models/best.pt`)

| Class ID | Class Name | Role in Compliance Engine |
| --- | --- | --- |
| `0` | `Person` | Identifies individual workers (`Worker 1`, `Worker 2`, ...) |
| `1` | `helmet` | Positive head-PPE indicator (`Compliant`) |
| `2` | `no_helmet` | Explicit head-PPE violation (`Violation`) |
| `3` | `no_vest` | Explicit torso-PPE violation (`Violation`) |
| `4` | `vest` | Positive torso-PPE indicator (`Compliant`) |

---

## 9. Data Preprocessing and Augmentation

### Dataset Export Preprocessing & Augmentations (`README.roboflow.txt`)

Each source image in `PPE_Construction-2` underwent:
- **Resize**: `640x640` (Fit with reflected edges)
- **Dataset-level Augmentation** (2 versions generated per source image):
  - 50% probability of horizontal flip
  - Random rotation between `-10` and `+10` degrees
  - Random brightness adjustment between `-15%` and `+15%`
  - Random exposure adjustment between `-15%` and `+15%`

### Training-Time Augmentations (`scripts/train.py` & `runs/detect/ppe_yolo11s/args.yaml`)

| Augmentation Parameter | Value | Description |
| --- | --- | --- |
| `fliplr` | `0.5` | Random horizontal flip (50%) |
| `flipud` | `0.0` | Vertical flip disabled |
| `degrees` | `5.0` | Random rotation up to ±5° |
| `translate` | `0.1` | Random translation (10%) |
| `scale` | `0.3` | Random scale variation (30%) |
| `mosaic` | `1.0` | Mosaic augmentation enabled |
| `close_mosaic` | `10` | Mosaic disabled during final 10 epochs |
| `hsv_h` / `hsv_s` / `hsv_v` | `0.015` / `0.7` / `0.4` | Ultralytics default HSV color jitter |
| `erasing` | `0.4` | Random erasing probability |

---

## 10. YOLO Model Training Configuration

Training configuration recorded in `scripts/train.py` and `runs/detect/ppe_yolo11s/args.yaml`:

| Parameter | Value | Notes |
| --- | --- | --- |
| Base Architecture | `yolo11s.pt` | Pretrained Ultralytics YOLO11s |
| Image Size (`imgsz`) | `640` | Input resolution `640x640` |
| Configured Epochs | `100` | **87 epochs completed** (verified from `results.csv`, lines 2–88) |
| Early Stopping (`patience`) | `20` | Stopped at epoch 87 (20 epochs after peak `mAP@50-95` at epoch 67) |
| Batch Size (`batch`) | `2` | Configured for 6 GB VRAM GPU |
| Optimizer | `auto` | Ultralytics automatic optimizer selection (`lr0=0.01`) |
| Mixed Precision (`amp`) | `True` | Automatic Mixed Precision enabled |
| Seed / Determinism | `42` / `True` | Reproducible training configuration |
| Checkpoint Interval (`save_period`) | `10` | Saved `epoch0.pt`–`epoch80.pt` plus `best.pt` and `last.pt` |
| Inference Threshold (`detection_service.py`) | `conf=0.35`, `imgsz=640` | Runtime API inference settings |

---

## 11. Model Evaluation (Validation vs. Test Metrics)

Evaluation results on `models/best.pt` demonstrate a significant difference between validation-split performance (`751` images) and held-out test-split performance (`172` images):

| Metric | Validation | Test |
| --- | --- | --- |
| Precision | 87.26% | 62.20% |
| Recall | 82.62% | 67.88% |
| mAP@50 | 84.41% | 59.64% |
| mAP@50-95 | 59.57% | 32.45% |

### Generalization Gap & Readiness Assessment

- **Validation vs. Test Gap**: Performance drops by **25.06 percentage points in Precision**, **14.74 points in Recall**, **24.77 points in mAP@50**, and **27.12 points in mAP@50-95** from validation to test. Because the exported Roboflow dataset applies offline augmentations (2 versions per source image), augmented variants closely related to training examples can appear in validation, whereas unseen test images introduce unfamiliar camera viewpoints, lighting, scale, and occlusion patterns.
- **Not Production-Ready**: With test `mAP@50` at `59.64%` and `mAP@50-95` at `32.45%`, this model must be treated strictly as an **AI/ML internship prototype and decision-support tool**, not a production-grade or autonomous safety enforcement system.

---

## 12. Installation and Environment Setup

### Prerequisites

- Python 3.10+ (project developed and tested locally using `myenv/`)
- Optional: CUDA-capable GPU for faster PyTorch/Ultralytics inference (falls back to CPU automatically when CUDA is unavailable)

### Setup Steps

1. **Clone or open the project directory**:
   ```bash
   git clone <your-repository-url>
   cd internship_model
   ```

2. **Create and activate a virtual environment** (skip creation if using an existing local `myenv/`):
   ```powershell
   # Windows PowerShell
   python -m venv myenv
   .\myenv\Scripts\Activate.ps1
   ```

3. **Install dependencies from `requirements.txt`**:
   ```bash
   pip install -r requirements.txt
   ```

   `requirements.txt` includes:
   - **Ultralytics** (`ultralytics`)
   - **PyTorch** (`torch`, `torchvision`)
   - **OpenCV** (`opencv-python`)
   - **Pillow** (`pillow`)
   - **NumPy** (`numpy`)
   - **FastAPI** (`fastapi`) and `uvicorn`
   - **Streamlit** (`streamlit`)
   - Dataset & config utilities (`PyYAML`, `roboflow`)

4. **Install additional runtime packages not listed in `requirements.txt`**:
   - **`python-multipart`**: Required by FastAPI to parse `UploadFile` / `File(...)` multipart image uploads on `POST /detect`.
   - **`requests`**: Imported directly by `frontend/streamlit_app.py` for `/health` and `/detect` HTTP calls (may already be pulled in transitively by `ultralytics` or `roboflow`, but should be installed explicitly in a clean environment).

   ```bash
   pip install python-multipart requests
   ```

5. **Verify model weights and dataset availability**:
   - Confirm `models/best.pt` exists before starting the FastAPI server.
   - If running training or evaluation scripts locally, ensure `dataset/PPE_Construction-2/` has been downloaded (see Section 7).

---

## 13. How to Run the Backend

Run the FastAPI server from the **project root** (`E:\internship_model`) so package imports (`backend.app.*`) resolve correctly:

```powershell
.\myenv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8001 --reload
```

Once running:
- **API Root**: `http://127.0.0.1:8001/`
- **Health Check**: `http://127.0.0.1:8001/health`
- **Interactive Swagger UI**: `http://127.0.0.1:8001/docs`

> On startup, `backend/app/services/detection_service.py` loads `models/best.pt` once into memory.

---

## 14. How to Run the Frontend

With the FastAPI backend running on port `8001`, open a second terminal in the project root and start Streamlit:

```powershell
.\myenv\Scripts\streamlit.exe run frontend/streamlit_app.py --server.port 8501
```

Open the dashboard at:
- **Local Streamlit UI**: `http://localhost:8501`
- **Live Cloud Deployment**: [https://appapppy-nxqngtxcz7dc8srcne6ion.streamlit.app/](https://appapppy-nxqngtxcz7dc8srcne6ion.streamlit.app/) *(deployed on Streamlit Community Cloud from the `deployment` branch)*

By default, local `frontend/streamlit_app.py` connects to `http://127.0.0.1:8001/detect` (configurable via the `SAFETY_API_URL` environment variable or the **Detection Endpoint URL** field in the sidebar). For Streamlit Community Cloud (`deployment` branch), `frontend/streamlit_app.py` runs CPU-only YOLO11s inference directly via `@st.cache_resource` without requiring a separate FastAPI server.

---

## 15. API Endpoint Documentation

### `GET /`

Returns a welcome message and Swagger documentation path.

```json
{
  "message": "Welcome to the Workplace Safety Monitoring API",
  "docs": "/docs"
}
```

### `GET /health`

Returns the backend service health status (used by the Streamlit header indicator).

```json
{
  "status": "healthy",
  "service": "Workplace Safety Monitoring API"
}
```

### `POST /detect`

Accepts an image upload (`multipart/form-data`, form field `file`), runs YOLO11s detection (`imgsz=640`, `conf=0.35`), evaluates worker PPE compliance, and returns detections, a Base64-encoded annotated JPEG, and compliance data.

#### Example Request (`curl`)

```bash
curl -X POST "http://127.0.0.1:8001/detect" \
  -F "file=@path/to/construction_site.jpg"
```

#### Illustrative Example Response (`200 OK`)

> **Note:** The JSON payload below is an **illustrative example** demonstrating the exact schema returned by `backend/app/routes/detection.py` and `backend/app/services/compliance_service.py`; actual detections, coordinates, and counts vary per uploaded image.

```json
{
  "success": true,
  "total_detections": 2,
  "detections": [
    {
      "class_id": 0,
      "class_name": "Person",
      "confidence": 0.91,
      "bbox": {
        "x1": 100.0,
        "y1": 100.0,
        "x2": 300.0,
        "y2": 500.0
      }
    },
    {
      "class_id": 1,
      "class_name": "helmet",
      "confidence": 0.88,
      "bbox": {
        "x1": 160.0,
        "y1": 105.0,
        "x2": 240.0,
        "y2": 170.0
      }
    }
  ],
  "annotated_image": "/9j/4AAQSkZJRgABAQAAAQABAAD...",
  "compliance": {
    "workers": [
      {
        "worker_id": "Worker 1",
        "person_bbox": {
          "x1": 100.0,
          "y1": 100.0,
          "x2": 300.0,
          "y2": 500.0
        },
        "person_confidence": 0.91,
        "helmet_status": "Compliant",
        "vest_status": "Unknown",
        "overall_status": "Inconclusive",
        "associated_ppe": [
          {
            "class_id": 1,
            "class_name": "helmet",
            "confidence": 0.88,
            "bbox": {
              "x1": 160.0,
              "y1": 105.0,
              "x2": 240.0,
              "y2": 170.0
            }
          }
        ]
      }
    ],
    "summary": {
      "total_workers": 1,
      "compliant_workers": 0,
      "violating_workers": 0,
      "inconclusive_workers": 1,
      "helmet_violations": 0,
      "vest_violations": 0,
      "compliance_percentage": 0.0
    }
  }
}
```

#### Error Responses

| Status Code | Condition |
| --- | --- |
| `400 Bad Request` | Empty file, unsupported MIME type (non-image), or undecodable/corrupt image bytes |
| `500 Internal Server Error` | Unexpected YOLO inference error, compliance assessment error, or JPEG encoding failure (stack traces are not exposed) |

---

## 16. PPE Compliance Assessment Methodology

The compliance engine in `backend/app/services/compliance_service.py` evaluates worker safety purely from geometric bounding-box relationships (`assess_compliance(detections)`):

### 1. Worker Identification

- Filters all detections with `class_name == "Person"`.
- Sorts workers deterministically left-to-right by `(x1, y1)` and assigns sequential IDs (`Worker 1`, `Worker 2`, ...).

### 2. Anatomical Sub-Regions & Geometric Heuristics

For each `Person` bounding box `(px1, py1, px2, py2)` of height $h = py2 - py1$:

- **Head Sub-Region** (`helmet`, `no_helmet`):
  - Horizontal span: `[px1, px2]`
  - Vertical span: `[py1 - 0.05h, py1 + 0.40h]` (ideal vertical center at `0.15h`)
- **Torso Sub-Region** (`vest`, `no_vest`):
  - Horizontal span: `[px1, px2]`
  - Vertical span: `[py1 + 0.15h, py1 + 0.75h]` (ideal vertical center at `0.42h`)

A PPE detection is considered a valid candidate for a worker only if **all three** geometric conditions pass:
1. **Center-point containment**: The PPE bounding-box center `(cx, cy)` lies inside the target head or torso sub-region.
2. **Sub-region overlap ratio**: $\frac{\text{Intersection}(\text{PPE}, \text{TargetRegion})}{\text{Area}(\text{PPE})} \ge 0.45$.
3. **Person overlap ratio**: $\frac{\text{Intersection}(\text{PPE}, \text{Person})}{\text{Area}(\text{PPE})} \ge 0.50$.

### 3. One-to-One PPE Assignment

Valid `(worker, ppe)` candidate pairs are scored using a weighted geometric fit:

$$\text{Score} = 0.50 \times \text{RegionOverlapRatio} + 0.30 \times \text{PersonOverlapRatio} + 0.20 \times \text{CenterAlignment}$$

Candidates are sorted in descending order of `(score, ppe_confidence)` and assigned greedily so **each PPE detection is assigned to at most one worker**, preventing shared attribution in overlapping crowds.

### 4. Status Determination & Conservative `Unknown` / `Inconclusive` Handling

- **Per-Item Status (`helmet_status`, `vest_status`)**:
  - `Violation`: Associated `no_helmet` / `no_vest` detection is present (takes precedence even if conflicting positive evidence exists).
  - `Compliant`: Associated `helmet` / `vest` detection is present without conflicting negative detection.
  - `Unknown`: No PPE detection could be reliably associated. Absence of a detection is **never** treated as proof of compliance or violation.
- **Overall Worker Status (`overall_status`)**:
  - `Violation`: Either `helmet_status` or `vest_status` is `Violation`.
  - `Compliant`: Both `helmet_status` and `vest_status` are `Compliant`.
  - `Inconclusive`: At least one status is `Unknown` and neither is `Violation`.
- **Compliance Percentage**:
  $$\text{compliance\_percentage} = \frac{\text{compliant\_workers}}{\text{compliant\_workers} + \text{violating\_workers}} \times 100$$
  Calculated solely over conclusive workers (`0.0` when there are no conclusive workers).

### Compliance Unit Tests

Synthetic unit tests in `scripts/test_compliance.py` verify 7 scenarios (fully compliant, missing helmet, missing vest, missing both, overlapping multi-worker mixed statuses, empty detections, and misplaced/unassociated PPE):

```powershell
.\myenv\Scripts\python.exe scripts/test_compliance.py
```

---

## 17. Sample Screenshots and Results

### Sample Model Prediction Outputs

Annotated inference outputs generated by `models/best.pt` (copied from local `runs/predictions/custom_image/` into `assets/predictions/` so they remain visible in GitHub):

#### Sample 1 (`1st.jpg`)
![PPE Detection Output 1](assets/predictions/1st.jpg)

#### Sample 2 (`scott-blake-x-ghf9LjrVg-unsplash.jpg`)
![PPE Detection Output 2](assets/predictions/scott-blake-x-ghf9LjrVg-unsplash.jpg)

#### Sample 3 (`test.jpg`)
![PPE Detection Output 3](assets/predictions/test.jpg)

#### Sample 4 (`tr.jpg`)
![PPE Detection Output 4](assets/predictions/tr.jpg)

### Training & Evaluation Artifacts (Local-Only Note)

Training curves (`results.png`), precision-recall/F1 curves, and validation/test confusion matrices (`confusion_matrix.png`) are generated locally inside `runs/`, which is excluded from GitHub by `.gitignore`. Copy selected plots into `assets/` if you also want them rendered directly in this repository.

### UI Screenshots (Placeholders)

UI screenshots have not yet been captured. Once captured, store them in a tracked `docs/` or `assets/` directory (e.g., `docs/screenshots/`) and replace the placeholders below with Markdown image links:

- **Placeholder — Streamlit Inspection Dashboard**: `docs/screenshots/streamlit_dashboard.png` *(Image upload, backend connection status, annotated output, and detection summary)*
- **Placeholder — Worker Compliance Table & Violation Summary**: `docs/screenshots/compliance_summary.png` *(Per-worker helmet/vest statuses and violation breakdown)*
- **Placeholder — FastAPI Swagger UI (`/docs`)**: `docs/screenshots/swagger_docs.png` *(Interactive `POST /detect` request/response testing)*

---

## 18. Project Limitations

- **Validation-to-Test Generalization Gap**: Test mAP@50 (`59.64%`) is substantially lower than validation mAP@50 (`84.41%`), indicating reduced robustness on unseen camera angles, lighting, or site backgrounds.
- **Heuristic Bounding-Box Compliance**: Association relies on fixed upright vertical fractions (`-0.05`–`0.40` for head, `0.15`–`0.75` for torso). Crouching, bending, heavy partial body cropping, or severe crowd occlusion can prevent PPE association and produce `Unknown` / `Inconclusive` results.
- **Single-Frame Evaluation**: Each request evaluates an image independently without multi-frame tracking; `Worker 1`, `Worker 2`, etc. are per-image identifiers rather than persistent identities across video frames.
- **Image-Only Interface**: Currently supports static image uploads via `POST /detect` rather than live RTSP/webcam video streams.
- **Standalone Scripts Path Note**: `scripts/train.py`, `scripts/evaluate.py`, and `scripts/predict.py` were moved into `scripts/` from the root directory and still reference `Path(__file__).resolve().parent` and `PPE_Construction-2` (with `predict.py` pointing to a local sample path), so their relative paths should be updated if re-running them directly from `scripts/`.
- **Empty Utility Placeholder**: `backend/app/utils/image_utils.py` is currently an empty placeholder module; image decoding and Base64 encoding reside in `backend/app/routes/detection.py`.

---

## 19. Future Improvements

- Collect and label more diverse construction-site test imagery (varied distances, lighting, weather, and occluded postures) to close the validation-to-test performance gap.
- Replace fixed vertical box heuristics with pose-estimation keypoints (e.g., YOLO-Pose head/shoulder/hip keypoints) for robust PPE association under non-upright postures.
- Add real-time video / RTSP stream ingestion with object tracking (e.g., ByteTrack / BoT-SORT) for persistent worker IDs and temporal smoothing.
- Persist inspection logs, violation snapshots, and historical compliance analytics to a database.
- Add automated end-to-end API integration tests (`pytest` + FastAPI `TestClient`) and containerization (`Dockerfile`, `docker-compose.yml`).

---

## 20. Author and Acknowledgements

**Pratik Rahane**  
B.Tech AI/ML Student  
Zeal College of Engineering & Research, Pune  
Academic Duration: 2025–2029

*AI/ML Internship Technical Assignment Project — Workplace Safety Monitoring Using Computer Vision*

### Acknowledgements

- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) for the YOLO11s detection framework
- [Roboflow Universe (`PPE_Construction` v2, CC BY 4.0)](https://universe.roboflow.com/interns-workspace-eyboo/ppe_construction-bzojy) for the annotated construction PPE dataset
- [FastAPI](https://fastapi.tiangolo.com/) and [Streamlit](https://streamlit.io/) for the backend API and web dashboard frameworks

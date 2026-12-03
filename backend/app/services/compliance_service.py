"""
PPE compliance assessment service for Workplace Safety Monitoring.

Consumes object detections produced by `detection_service.detect_objects()`
and evaluates per-worker and overall PPE compliance using geometric
bounding-box association rules.
"""

from math import hypot
from typing import Any

# ==========================================
# 1. CONSTANTS & CONFIGURATION
# ==========================================

CLASS_NAMES = {
    0: "Person",
    1: "helmet",
    2: "no_helmet",
    3: "no_vest",
    4: "vest",
}

HEAD_PPE_CLASSES = {"helmet", "no_helmet"}
TORSO_PPE_CLASSES = {"vest", "no_vest"}
ALL_PPE_CLASSES = HEAD_PPE_CLASSES | TORSO_PPE_CLASSES

# Vertical region fractions relative to a Person bounding box height (0.0 = top, 1.0 = bottom)
HEAD_Y_MIN_RATIO = -0.05
HEAD_Y_MAX_RATIO = 0.40
HEAD_IDEAL_Y_RATIO = 0.15

TORSO_Y_MIN_RATIO = 0.15
TORSO_Y_MAX_RATIO = 0.75
TORSO_IDEAL_Y_RATIO = 0.42

# Minimum overlap ratios required to associate a PPE box with a worker
MIN_REGION_OVERLAP_RATIO = 0.45
MIN_PERSON_OVERLAP_RATIO = 0.50


# ==========================================
# 2. GEOMETRY & VALIDATION HELPERS
# ==========================================


def _extract_bbox(bbox: Any) -> dict[str, float]:
    """Validate and normalize a bounding box dictionary to float coordinates."""
    if not isinstance(bbox, dict):
        raise ValueError("Detection 'bbox' must be a dictionary with x1, y1, x2, y2.")

    required_keys = ("x1", "y1", "x2", "y2")
    normalized: dict[str, float] = {}
    for key in required_keys:
        if key not in bbox:
            raise ValueError(f"Bounding box is missing required key: '{key}'.")
        value = bbox[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Bounding box coordinate '{key}' must be numeric, got {type(value).__name__}.")
        normalized[key] = float(value)

    if normalized["x2"] < normalized["x1"] or normalized["y2"] < normalized["y1"]:
        raise ValueError(
            f"Invalid bounding box coordinates (x2 < x1 or y2 < y1): {normalized}."
        )

    return normalized


def _resolve_class_name(detection: dict[str, Any]) -> str:
    """Resolve class_name from a detection dict, falling back to class_id if needed."""
    class_name = detection.get("class_name")
    if isinstance(class_name, str) and class_name:
        return class_name

    class_id = detection.get("class_id")
    if isinstance(class_id, int) and not isinstance(class_id, bool) and class_id in CLASS_NAMES:
        return CLASS_NAMES[class_id]

    raise ValueError("Detection must contain a valid 'class_name' or known 'class_id'.")


def _validate_and_normalize_detections(detections: Any) -> list[dict[str, Any]]:
    """Validate the detections list and return normalized copies."""
    if not isinstance(detections, list):
        raise ValueError("Input 'detections' must be a list of detection dictionaries.")

    normalized_detections: list[dict[str, Any]] = []
    for index, det in enumerate(detections):
        if not isinstance(det, dict):
            raise ValueError(f"Detection at index {index} must be a dictionary.")

        class_name = _resolve_class_name(det)
        bbox = _extract_bbox(det.get("bbox"))

        confidence = det.get("confidence", 0.0)
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError(f"Detection confidence at index {index} must be numeric.")

        class_id = det.get("class_id")
        if class_id is None:
            reverse_map = {name: cid for cid, name in CLASS_NAMES.items()}
            class_id = reverse_map.get(class_name, -1)

        normalized_detections.append(
            {
                "class_id": int(class_id),
                "class_name": class_name,
                "confidence": float(confidence),
                "bbox": bbox,
            }
        )

    return normalized_detections


def _box_area(box: dict[str, float]) -> float:
    """Compute area of a bounding box."""
    return max(0.0, box["x2"] - box["x1"]) * max(0.0, box["y2"] - box["y1"])


def _intersection_area(box_a: dict[str, float], box_b: dict[str, float]) -> float:
    """Compute intersection area between two bounding boxes."""
    inter_x1 = max(box_a["x1"], box_b["x1"])
    inter_y1 = max(box_a["y1"], box_b["y1"])
    inter_x2 = min(box_a["x2"], box_b["x2"])
    inter_y2 = min(box_a["y2"], box_b["y2"])

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    return (inter_x2 - inter_x1) * (inter_y2 - inter_y1)


def _box_center(box: dict[str, float]) -> tuple[float, float]:
    """Return the (cx, cy) center coordinates of a bounding box."""
    return (box["x1"] + box["x2"]) / 2.0, (box["y1"] + box["y2"]) / 2.0


def _get_target_region(person_bbox: dict[str, float], ppe_class: str) -> tuple[dict[str, float], tuple[float, float]]:
    """
    Build the expected head or torso sub-region for a person bounding box
    and return (region_bbox, ideal_center_point).
    """
    px1, py1, px2, py2 = person_bbox["x1"], person_bbox["y1"], person_bbox["x2"], person_bbox["y2"]
    person_height = py2 - py1
    person_center_x = (px1 + px2) / 2.0

    if ppe_class in HEAD_PPE_CLASSES:
        region = {
            "x1": px1,
            "y1": py1 + HEAD_Y_MIN_RATIO * person_height,
            "x2": px2,
            "y2": py1 + HEAD_Y_MAX_RATIO * person_height,
        }
        ideal_center = (person_center_x, py1 + HEAD_IDEAL_Y_RATIO * person_height)
        return region, ideal_center

    region = {
        "x1": px1,
        "y1": py1 + TORSO_Y_MIN_RATIO * person_height,
        "x2": px2,
        "y2": py1 + TORSO_Y_MAX_RATIO * person_height,
    }
    ideal_center = (person_center_x, py1 + TORSO_IDEAL_Y_RATIO * person_height)
    return region, ideal_center


def _compute_association_score(
    person_bbox: dict[str, float],
    ppe_det: dict[str, Any],
) -> float | None:
    """
    Evaluate whether a PPE detection geometrically belongs to a worker.

    Returns a positive alignment score if all geometric constraints pass,
    or None if the PPE detection cannot be reliably associated.
    """
    ppe_bbox = ppe_det["bbox"]
    ppe_area = _box_area(ppe_bbox)
    person_area = _box_area(person_bbox)

    if ppe_area <= 0.0 or person_area <= 0.0:
        return None

    target_region, ideal_center = _get_target_region(person_bbox, ppe_det["class_name"])
    ppe_cx, ppe_cy = _box_center(ppe_bbox)

    # 1. Center-point check: PPE center must lie inside the worker's expected sub-region
    if not (
        target_region["x1"] <= ppe_cx <= target_region["x2"]
        and target_region["y1"] <= ppe_cy <= target_region["y2"]
    ):
        return None

    # 2. Overlap checks: PPE must overlap sufficiently with both the sub-region and person box
    region_overlap_ratio = _intersection_area(ppe_bbox, target_region) / ppe_area
    if region_overlap_ratio < MIN_REGION_OVERLAP_RATIO:
        return None

    person_overlap_ratio = _intersection_area(ppe_bbox, person_bbox) / ppe_area
    if person_overlap_ratio < MIN_PERSON_OVERLAP_RATIO:
        return None

    # 3. Distance alignment to the ideal head/torso center inside the worker box
    region_diag = max(
        hypot(target_region["x2"] - target_region["x1"], target_region["y2"] - target_region["y1"]),
        1e-6,
    )
    center_dist = hypot(ppe_cx - ideal_center[0], ppe_cy - ideal_center[1])
    center_alignment = max(0.0, 1.0 - (center_dist / region_diag))

    # Weighted geometric fit score (higher = stronger association)
    return (
        0.50 * region_overlap_ratio
        + 0.30 * person_overlap_ratio
        + 0.20 * center_alignment
    )


# ==========================================
# 3. COMPLIANCE EVALUATION HELPERS
# ==========================================


def _evaluate_ppe_status(associated_ppe: list[dict[str, Any]], positive_cls: str, negative_cls: str) -> str:
    """
    Determine status ('Compliant', 'Violation', or 'Unknown') for a single PPE type.

    A negative detection ('no_helmet' / 'no_vest') always takes precedence as a
    Violation, even if conflicting positive evidence is present.
    """
    detected_classes = {item["class_name"] for item in associated_ppe}

    if negative_cls in detected_classes:
        return "Violation"
    if positive_cls in detected_classes:
        return "Compliant"
    return "Unknown"


def _evaluate_overall_status(helmet_status: str, vest_status: str) -> str:
    """Determine overall worker compliance status from helmet and vest statuses."""
    if helmet_status == "Violation" or vest_status == "Violation":
        return "Violation"
    if helmet_status == "Compliant" and vest_status == "Compliant":
        return "Compliant"
    return "Inconclusive"


def _build_summary(workers: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute aggregated compliance summary statistics across all workers."""
    total_workers = len(workers)
    compliant_workers = sum(1 for w in workers if w["overall_status"] == "Compliant")
    violating_workers = sum(1 for w in workers if w["overall_status"] == "Violation")
    inconclusive_workers = sum(1 for w in workers if w["overall_status"] == "Inconclusive")
    helmet_violations = sum(1 for w in workers if w["helmet_status"] == "Violation")
    vest_violations = sum(1 for w in workers if w["vest_status"] == "Violation")

    conclusive_workers = compliant_workers + violating_workers
    if conclusive_workers > 0:
        compliance_percentage = round((compliant_workers / conclusive_workers) * 100.0, 2)
    else:
        compliance_percentage = 0.0

    return {
        "total_workers": total_workers,
        "compliant_workers": compliant_workers,
        "violating_workers": violating_workers,
        "inconclusive_workers": inconclusive_workers,
        "helmet_violations": helmet_violations,
        "vest_violations": vest_violations,
        "compliance_percentage": compliance_percentage,
    }


# ==========================================
# 4. PUBLIC COMPLIANCE API
# ==========================================


def assess_compliance(detections: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Assess per-worker and overall PPE compliance from YOLO detection results.

    Args:
        detections: List of detection dictionaries produced by `detect_objects()`,
            each containing `class_id`, `class_name`, `confidence`, and `bbox`.

    Returns:
        Dictionary with:
            - "workers": List of worker compliance assessments.
            - "summary": Aggregated counts and compliance_percentage.
    """
    normalized = _validate_and_normalize_detections(detections)

    # 1. Identify workers (sort left-to-right for deterministic Worker IDs)
    persons = [det for det in normalized if det["class_name"] == "Person"]
    persons.sort(key=lambda det: (det["bbox"]["x1"], det["bbox"]["y1"]))

    ppe_detections = [det for det in normalized if det["class_name"] in ALL_PPE_CLASSES]

    if not persons:
        return {
            "workers": [],
            "summary": _build_summary([]),
        }

    # 2. Score all valid (worker, ppe) candidate pairs
    candidates: list[tuple[float, float, int, int]] = []
    for worker_idx, person in enumerate(persons):
        for ppe_idx, ppe_det in enumerate(ppe_detections):
            score = _compute_association_score(person["bbox"], ppe_det)
            if score is not None:
                candidates.append((score, ppe_det["confidence"], worker_idx, ppe_idx))

    # Assign each PPE detection at most once to its highest-scoring worker
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    assigned_ppe_indices: set[int] = set()
    worker_ppe_map: dict[int, list[dict[str, Any]]] = {idx: [] for idx in range(len(persons))}

    for _score, _conf, worker_idx, ppe_idx in candidates:
        if ppe_idx in assigned_ppe_indices:
            continue
        assigned_ppe_indices.add(ppe_idx)
        worker_ppe_map[worker_idx].append(ppe_detections[ppe_idx])

    # 3. Evaluate compliance per worker
    workers: list[dict[str, Any]] = []
    for idx, person in enumerate(persons):
        associated_ppe = worker_ppe_map[idx]
        helmet_status = _evaluate_ppe_status(associated_ppe, "helmet", "no_helmet")
        vest_status = _evaluate_ppe_status(associated_ppe, "vest", "no_vest")
        overall_status = _evaluate_overall_status(helmet_status, vest_status)

        workers.append(
            {
                "worker_id": f"Worker {idx + 1}",
                "person_bbox": person["bbox"],
                "person_confidence": person["confidence"],
                "helmet_status": helmet_status,
                "vest_status": vest_status,
                "overall_status": overall_status,
                "associated_ppe": associated_ppe,
            }
        )

    # 4. Compute summary statistics
    return {
        "workers": workers,
        "summary": _build_summary(workers),
    }

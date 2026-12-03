"""
Detection API route for Workplace Safety Monitoring.

Exposes POST /detect to accept an uploaded image, run PPE detection via
`detection_service.detect_objects`, assess PPE compliance via
`compliance_service.assess_compliance`, and return combined results with
a Base64-encoded annotated JPEG image.
"""

import base64
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile, status

from backend.app.services.compliance_service import assess_compliance
from backend.app.services.detection_service import detect_objects

router = APIRouter(tags=["Detection"])


def _decode_uploaded_image(image_bytes: bytes, content_type: str | None) -> np.ndarray:
    """Validate uploaded bytes and decode them into an OpenCV BGR image."""
    if content_type and not (
        content_type.startswith("image/") or content_type == "application/octet-stream"
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{content_type}'. Please upload a valid image.",
        )

    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    try:
        np_buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or unsupported image content.",
        ) from exc

    if image is None or image.size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or unsupported image content.",
        )

    return image


def _encode_image_to_base64(image: np.ndarray) -> str:
    """Encode an OpenCV BGR image as a Base64 JPEG string."""
    try:
        success, encoded_buffer = cv2.imencode(".jpg", image)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to encode annotated image to JPEG.",
        ) from exc

    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to encode annotated image to JPEG.",
        )

    return base64.b64encode(encoded_buffer.tobytes()).decode("utf-8")


@router.post("/detect")
async def detect_ppe(file: UploadFile = File(...)) -> dict[str, Any]:
    """
    Detect PPE objects and assess worker compliance in an uploaded image.

    Returns JSON with `success`, `total_detections`, `detections`,
    `annotated_image` (Base64-encoded JPEG), and `compliance`
    (`workers` and `summary`).
    """
    try:
        image_bytes = await file.read()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not read uploaded file.",
        ) from exc
    finally:
        await file.close()

    image = _decode_uploaded_image(image_bytes, file.content_type)

    try:
        result = detect_objects(image)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="YOLO object detection failed.",
        ) from exc

    detections = result["detections"]

    try:
        compliance = assess_compliance(detections)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="PPE compliance assessment failed.",
        ) from exc

    annotated_image_b64 = _encode_image_to_base64(result["annotated_image"])

    return {
        "success": True,
        "total_detections": len(detections),
        "detections": detections,
        "annotated_image": annotated_image_b64,
        "compliance": compliance,
    }

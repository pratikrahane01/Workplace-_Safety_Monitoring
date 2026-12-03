"""
Main FastAPI application entry point for Workplace Safety Monitoring.

Initializes the FastAPI app, exposes basic root and health endpoints,
and mounts the detection router from `backend.app.routes.detection`.
"""

from fastapi import FastAPI

from backend.app.routes.detection import router as detection_router

app = FastAPI(
    title="Workplace Safety Monitoring API",
    description="API for detecting workers and PPE (helmets and safety vests) using YOLO.",
    version="1.0.0",
)

# Mount the detection routes (e.g., POST /detect) onto the main app
app.include_router(detection_router)


@app.get("/", tags=["General"])
def read_root() -> dict[str, str]:
    """Return a simple welcome message for the API."""
    return {
        "message": "Welcome to the Workplace Safety Monitoring API",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    """Return the current health status of the API."""
    return {
        "status": "healthy",
        "service": "Workplace Safety Monitoring API",
    }

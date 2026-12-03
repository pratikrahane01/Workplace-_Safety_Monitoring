"""
Minimalist Industrial Safety Monitoring Frontend (Streamlit).

Connects to the FastAPI Workplace Safety Monitoring backend (`POST /detect`)
to analyze construction-site images for PPE compliance without loading YOLO
on the client side.
"""

import base64
import html
import io
import os
from collections import Counter
from typing import Any
from urllib.parse import urlparse, urlunparse

import requests
import streamlit as st
from PIL import Image, UnidentifiedImageError

# ==========================================
# 1. CONFIGURATION & THEME PALETTE
# ==========================================

DEFAULT_DETECT_URL = os.getenv("SAFETY_API_URL", "http://127.0.0.1:8001/detect")
REQUEST_TIMEOUT_SECONDS = 30
HEALTH_TIMEOUT_SECONDS = 2.5

PALETTE = {
    "bg": "#F5F6F4",
    "surface": "#FFFFFF",
    "border": "#DCE0DA",
    "primary": "#263D35",
    "secondary": "#8B9B8D",
    "text": "#202A25",
    "muted_text": "#59655E",
    "violation": "#B44C43",
    "violation_bg": "#F9ECEA",
    "warning": "#B58A3B",
    "warning_bg": "#FAF4E6",
    "compliant_bg": "#EAF0ED",
    "neutral_bg": "#EEF0ED",
}


# ==========================================
# 2. STYLING (RESTRAINED INDUSTRIAL UI)
# ==========================================


def inject_custom_css() -> None:
    """Apply warm off-white industrial theme and typography rules."""
    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

            html, body, [class*="css"] {{
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                color: {PALETTE["text"]};
            }}

            .stApp {{
                background-color: {PALETTE["bg"]};
            }}

            /* Sidebar */
            section[data-testid="stSidebar"] {{
                background-color: {PALETTE["surface"]};
                border-right: 1px solid {PALETTE["border"]};
            }}

            section[data-testid="stSidebar"] .block-container {{
                padding-top: 1.5rem;
            }}

            /* Main container spacing */
            .main .block-container {{
                max-width: 1180px;
                padding-top: 1.75rem;
                padding-bottom: 2.5rem;
            }}

            /* Header bar */
            .dashboard-header {{
                display: flex;
                justify-content: space-between;
                align-items: flex-start;
                gap: 1rem;
                padding-bottom: 1rem;
                margin-bottom: 1.25rem;
                border-bottom: 1px solid {PALETTE["border"]};
            }}

            .dashboard-title {{
                font-size: 1.55rem;
                font-weight: 600;
                letter-spacing: -0.02em;
                color: {PALETTE["primary"]};
                margin: 0;
                line-height: 1.25;
            }}

            .dashboard-subtitle {{
                font-size: 0.875rem;
                color: {PALETTE["muted_text"]};
                margin: 0.25rem 0 0 0;
            }}

            .status-pill {{
                display: inline-flex;
                align-items: center;
                gap: 0.45rem;
                padding: 0.35rem 0.75rem;
                border-radius: 4px;
                font-size: 0.78rem;
                font-weight: 600;
                border: 1px solid {PALETTE["border"]};
                background-color: {PALETTE["surface"]};
                white-space: nowrap;
            }}

            .status-dot {{
                width: 8px;
                height: 8px;
                border-radius: 50%;
                display: inline-block;
            }}

            /* Cards */
            .panel-card {{
                background-color: {PALETTE["surface"]};
                border: 1px solid {PALETTE["border"]};
                border-radius: 4px;
                padding: 1rem 1.1rem;
                margin-bottom: 1rem;
            }}

            .section-label {{
                font-size: 0.75rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                color: {PALETTE["muted_text"]};
                margin: 0 0 0.65rem 0;
            }}

            .kpi-grid {{
                display: grid;
                grid-template-columns: repeat(5, minmax(0, 1fr));
                gap: 0.75rem;
                margin-bottom: 1rem;
            }}

            @media (max-width: 900px) {{
                .kpi-grid {{
                    grid-template-columns: repeat(2, minmax(0, 1fr));
                }}
            }}

            .kpi-card {{
                background-color: {PALETTE["surface"]};
                border: 1px solid {PALETTE["border"]};
                border-top: 3px solid {PALETTE["secondary"]};
                border-radius: 4px;
                padding: 0.85rem 1rem;
            }}

            .kpi-card.primary {{ border-top-color: {PALETTE["primary"]}; }}
            .kpi-card.violation {{ border-top-color: {PALETTE["violation"]}; }}
            .kpi-card.warning {{ border-top-color: {PALETTE["warning"]}; }}

            .kpi-label {{
                font-size: 0.75rem;
                font-weight: 500;
                color: {PALETTE["muted_text"]};
                margin-bottom: 0.3rem;
            }}

            .kpi-value {{
                font-size: 1.5rem;
                font-weight: 600;
                color: {PALETTE["text"]};
                line-height: 1.15;
            }}

            /* Worker table */
            .compliance-table {{
                width: 100%;
                border-collapse: collapse;
                font-size: 0.875rem;
                background-color: {PALETTE["surface"]};
            }}

            .compliance-table th {{
                text-align: left;
                font-size: 0.75rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                color: {PALETTE["muted_text"]};
                padding: 0.65rem 0.75rem;
                border-bottom: 1px solid {PALETTE["border"]};
                background-color: {PALETTE["bg"]};
            }}

            .compliance-table td {{
                padding: 0.65rem 0.75rem;
                border-bottom: 1px solid {PALETTE["border"]};
                color: {PALETTE["text"]};
            }}

            .compliance-table tr:last-child td {{
                border-bottom: none;
            }}

            .badge {{
                display: inline-block;
                padding: 0.18rem 0.55rem;
                border-radius: 3px;
                font-size: 0.76rem;
                font-weight: 600;
            }}

            .badge-compliant {{
                background-color: {PALETTE["compliant_bg"]};
                color: {PALETTE["primary"]};
            }}

            .badge-violation {{
                background-color: {PALETTE["violation_bg"]};
                color: {PALETTE["violation"]};
            }}

            .badge-warning {{
                background-color: {PALETTE["warning_bg"]};
                color: {PALETTE["warning"]};
            }}

            .badge-neutral {{
                background-color: {PALETTE["neutral_bg"]};
                color: {PALETTE["muted_text"]};
            }}

            /* Violation items */
            .violation-item {{
                padding: 0.6rem 0.75rem;
                border-left: 3px solid {PALETTE["violation"]};
                background-color: {PALETTE["violation_bg"]};
                border-radius: 0 4px 4px 0;
                margin-bottom: 0.5rem;
                font-size: 0.875rem;
            }}

            .clear-banner {{
                padding: 0.7rem 0.85rem;
                border-left: 3px solid {PALETTE["primary"]};
                background-color: {PALETTE["compliant_bg"]};
                border-radius: 0 4px 4px 0;
                font-size: 0.875rem;
                color: {PALETTE["primary"]};
                font-weight: 500;
            }}

            /* Primary button */
            div.stButton > button[kind="primary"] {{
                background-color: {PALETTE["primary"]};
                border-color: {PALETTE["primary"]};
                color: #FFFFFF;
                border-radius: 4px;
                font-weight: 500;
            }}

            div.stButton > button[kind="primary"]:hover {{
                background-color: #1D3029;
                border-color: #1D3029;
            }}

            /* Footer */
            .dashboard-footer {{
                margin-top: 2rem;
                padding-top: 0.85rem;
                border-top: 1px solid {PALETTE["border"]};
                font-size: 0.78rem;
                color: {PALETTE["muted_text"]};
                display: flex;
                justify-content: space-between;
                flex-wrap: wrap;
                gap: 0.5rem;
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==========================================
# 3. API CLIENT & IMAGE HELPERS
# ==========================================


def build_health_url(detect_url: str) -> str:
    """Derive the FastAPI /health URL from a configured /detect URL."""
    parsed = urlparse(detect_url.strip())
    if not parsed.scheme or not parsed.netloc:
        return ""
    return urlunparse((parsed.scheme, parsed.netloc, "/health", "", "", ""))


def check_backend_health(detect_url: str) -> tuple[bool, str]:
    """Query the backend /health endpoint and return (is_online, status_detail)."""
    health_url = build_health_url(detect_url)
    if not health_url:
        return False, "Invalid API URL"

    try:
        response = requests.get(health_url, timeout=HEALTH_TIMEOUT_SECONDS)
        if response.status_code == 200:
            return True, "Backend Connected"
        return False, f"HTTP {response.status_code}"
    except requests.exceptions.RequestException:
        return False, "Backend Unreachable"


def send_image_for_detection(
    detect_url: str,
    file_name: str,
    file_bytes: bytes,
    content_type: str,
) -> dict[str, Any]:
    """
    Send an uploaded image to the FastAPI /detect endpoint via multipart/form-data.

    Raises:
        ValueError: For invalid URL, client-side validation errors, or malformed JSON.
        ConnectionError: When the backend cannot be reached or times out.
        RuntimeError: When the backend returns a non-200 error response.
    """
    if not detect_url.strip():
        raise ValueError("API URL cannot be empty.")

    files = {
        "file": (
            file_name,
            file_bytes,
            content_type or "application/octet-stream",
        )
    }

    try:
        response = requests.post(
            detect_url.strip(),
            files=files,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.exceptions.Timeout as exc:
        raise ConnectionError("Request timed out while waiting for the detection backend.") from exc
    except requests.exceptions.ConnectionError as exc:
        raise ConnectionError(f"Could not connect to backend at {detect_url}.") from exc
    except requests.exceptions.RequestException as exc:
        raise ConnectionError(f"Network error while contacting backend: {exc}") from exc

    if response.status_code != 200:
        detail = "Unexpected backend error."
        try:
            err_payload = response.json()
            if isinstance(err_payload, dict) and "detail" in err_payload:
                detail = str(err_payload["detail"])
        except ValueError:
            if response.text:
                detail = response.text[:200]

        if response.status_code == 400:
            raise ValueError(detail)
        raise RuntimeError(f"Backend error (HTTP {response.status_code}): {detail}")

    try:
        payload = response.json()
    except ValueError as exc:
        raise ValueError("Backend returned an invalid JSON response.") from exc

    required_keys = ("success", "total_detections", "detections", "annotated_image", "compliance")
    missing = [key for key in required_keys if key not in payload]
    if missing:
        raise ValueError(f"Backend response missing expected fields: {', '.join(missing)}.")

    return payload


def decode_base64_image(encoded_str: str) -> tuple[Image.Image, bytes]:
    """Decode a Base64 JPEG string into a PIL Image and raw image bytes."""
    if not encoded_str:
        raise ValueError("Annotated image payload is empty.")

    try:
        raw_bytes = base64.b64decode(encoded_str, validate=True)
        image = Image.open(io.BytesIO(raw_bytes))
        image.load()
        return image, raw_bytes
    except (ValueError, UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Failed to decode annotated image: {exc}") from exc


# ==========================================
# 4. UI RENDERING COMPONENTS
# ==========================================


def status_badge_html(status_value: str) -> str:
    """Return a muted semantic badge for Compliant, Violation, or Unknown/Inconclusive."""
    normalized = str(status_value).strip()
    if normalized == "Compliant":
        css_class = "badge-compliant"
    elif normalized == "Violation":
        css_class = "badge-violation"
    elif normalized in ("Unknown", "Inconclusive"):
        css_class = "badge-warning"
    else:
        css_class = "badge-neutral"

    return f'<span class="badge {css_class}">{html.escape(normalized)}</span>'


def render_sidebar() -> tuple[str, str]:
    """Render sidebar branding, navigation, and backend URL configuration."""
    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding-bottom: 0.9rem; border-bottom: 1px solid {PALETTE["border"]}; margin-bottom: 1rem;">
                <div style="font-size: 0.72rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: {PALETTE["secondary"]};">
                    Industrial HSE
                </div>
                <div style="font-size: 1.15rem; font-weight: 600; color: {PALETTE["primary"]}; margin-top: 0.2rem;">
                    Safety Monitor
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigation",
            options=["Inspection Dashboard", "Compliance Guidelines"],
            label_visibility="visible",
        )

        st.markdown("---")
        st.markdown(
            f'<div class="section-label">Backend Configuration</div>',
            unsafe_allow_html=True,
        )
        api_url = st.text_input(
            "Detection Endpoint URL",
            value=st.session_state.get("api_url", DEFAULT_DETECT_URL),
            help="FastAPI POST /detect endpoint URL.",
        )
        st.session_state["api_url"] = api_url

        if st.button("Refresh Connection", use_container_width=True):
            st.rerun()

    return page, api_url


def render_header(is_online: bool, status_detail: str) -> None:
    """Render dashboard title bar with backend connection status."""
    dot_color = PALETTE["primary"] if is_online else PALETTE["violation"]
    text_color = PALETTE["primary"] if is_online else PALETTE["violation"]
    label = "Backend Online" if is_online else f"Backend Offline ({status_detail})"

    st.markdown(
        f"""
        <div class="dashboard-header">
            <div>
                <h1 class="dashboard-title">Workplace Safety Monitoring</h1>
                <p class="dashboard-subtitle">
                    Computer vision PPE inspection for helmet and high-visibility vest compliance
                </p>
            </div>
            <div class="status-pill" style="color: {text_color};">
                <span class="status-dot" style="background-color: {dot_color};"></span>
                <span>{html.escape(label)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_compliance_summary(summary: dict[str, Any]) -> None:
    """Render the 5-card compliance summary row."""
    total_workers = int(summary.get("total_workers", 0))
    compliant_workers = int(summary.get("compliant_workers", 0))
    violating_workers = int(summary.get("violating_workers", 0))
    inconclusive_workers = int(summary.get("inconclusive_workers", 0))
    compliance_pct = float(summary.get("compliance_percentage", 0.0))

    st.markdown('<div class="section-label">Compliance Summary</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi-card primary">
                <div class="kpi-label">Total Workers</div>
                <div class="kpi-value">{total_workers}</div>
            </div>
            <div class="kpi-card primary">
                <div class="kpi-label">Compliant Workers</div>
                <div class="kpi-value" style="color: {PALETTE["primary"]};">{compliant_workers}</div>
            </div>
            <div class="kpi-card violation">
                <div class="kpi-label">Violating Workers</div>
                <div class="kpi-value" style="color: {PALETTE["violation"]};">{violating_workers}</div>
            </div>
            <div class="kpi-card warning">
                <div class="kpi-label">Inconclusive Workers</div>
                <div class="kpi-value" style="color: {PALETTE["warning"]};">{inconclusive_workers}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Compliance Rate</div>
                <div class="kpi-value">{compliance_pct:.1f}%</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_worker_table(workers: list[dict[str, Any]]) -> None:
    """Render the worker-wise compliance table."""
    st.markdown('<div class="section-label">Worker-Wise Compliance</div>', unsafe_allow_html=True)

    if not workers:
        st.markdown(
            """
            <div class="panel-card" style="color: #59655E; font-size: 0.875rem;">
                No workers were identified in this image.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    rows_html = []
    for worker in workers:
        worker_id = html.escape(str(worker.get("worker_id", "-")))
        helmet_badge = status_badge_html(worker.get("helmet_status", "Unknown"))
        vest_badge = status_badge_html(worker.get("vest_status", "Unknown"))
        overall_badge = status_badge_html(worker.get("overall_status", "Inconclusive"))

        rows_html.append(
            f"<tr>"
            f"<td><strong>{worker_id}</strong></td>"
            f"<td>{helmet_badge}</td>"
            f"<td>{vest_badge}</td>"
            f"<td>{overall_badge}</td>"
            f"</tr>"
        )

    table_html = (
        '<div class="panel-card" style="padding: 0; overflow-x: auto;">'
        '<table class="compliance-table">'
        "<thead><tr>"
        "<th>Worker ID</th>"
        "<th>Helmet Status</th>"
        "<th>Vest Status</th>"
        "<th>Overall Status</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def render_violation_summary(workers: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    """Render clear violation breakdown and affected workers."""
    st.markdown('<div class="section-label">Violation Summary</div>', unsafe_allow_html=True)

    helmet_violations = int(summary.get("helmet_violations", 0))
    vest_violations = int(summary.get("vest_violations", 0))
    inconclusive_workers = int(summary.get("inconclusive_workers", 0))
    violating_workers = [w for w in workers if w.get("overall_status") == "Violation"]

    content_parts = [
        f'<div style="font-size: 0.875rem; margin-bottom: 0.75rem; color: {PALETTE["text"]};">'
        f"<strong>Helmet Violations:</strong> {helmet_violations} &nbsp;|&nbsp; "
        f"<strong>Vest Violations:</strong> {vest_violations}"
        f"</div>"
    ]

    if not violating_workers:
        content_parts.append(
            '<div class="clear-banner">No PPE violations detected in the analyzed image.</div>'
        )
    else:
        for worker in violating_workers:
            issues = []
            if worker.get("helmet_status") == "Violation":
                issues.append("Missing Helmet")
            if worker.get("vest_status") == "Violation":
                issues.append("Missing Safety Vest")

            worker_id = html.escape(str(worker.get("worker_id", "Worker")))
            issues_text = html.escape(", ".join(issues) if issues else "PPE Violation")
            content_parts.append(
                f'<div class="violation-item"><strong>{worker_id}:</strong> {issues_text}</div>'
            )

    if inconclusive_workers > 0:
        content_parts.append(
            f'<div style="font-size: 0.8rem; color: {PALETTE["muted_text"]}; margin-top: 0.6rem;">'
            f"{inconclusive_workers} worker(s) marked Inconclusive because helmet or vest visibility could not be confirmed."
            f"</div>"
        )

    st.markdown(
        f'<div class="panel-card">{"".join(content_parts)}</div>',
        unsafe_allow_html=True,
    )


def render_detection_results(payload: dict[str, Any]) -> None:
    """Render annotated image, detection statistics, and compliance breakdown."""
    success_flag = bool(payload.get("success", False))
    total_detections = int(payload.get("total_detections", 0))
    detections = payload.get("detections", [])
    compliance = payload.get("compliance", {})
    workers = compliance.get("workers", [])
    summary = compliance.get("summary", {})

    st.markdown('<div class="section-label">Inspection Output</div>', unsafe_allow_html=True)
    img_col, stats_col = st.columns([3, 2], gap="medium")

    with img_col:
        try:
            annotated_img, raw_jpeg = decode_base64_image(payload.get("annotated_image", ""))
            st.image(annotated_img, caption="Annotated Detection Result", use_container_width=True)
            st.download_button(
                label="Download Annotated JPEG",
                data=raw_jpeg,
                file_name="ppe_inspection_result.jpg",
                mime="image/jpeg",
                use_container_width=False,
            )
        except ValueError as exc:
            st.error(str(exc))

    with stats_col:
        class_counts = Counter(str(det.get("class_name", "unknown")) for det in detections)
        breakdown_rows = "".join(
            f"<tr><td>{html.escape(cls)}</td><td style='text-align:right;'><strong>{count}</strong></td></tr>"
            for cls, count in sorted(class_counts.items())
        )
        if not breakdown_rows:
            breakdown_rows = "<tr><td colspan='2' style='color:#59655E;'>No objects detected.</td></tr>"

        st.markdown(
            f"""
            <div class="panel-card">
                <div class="section-label">Detection Statistics</div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.6rem; font-size: 0.875rem;">
                    <span>API Status</span>
                    <strong>{"Success" if success_flag else "Failed"}</strong>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.85rem; font-size: 0.875rem;">
                    <span>Total Detections</span>
                    <strong>{total_detections}</strong>
                </div>
                <table class="compliance-table">
                    <thead>
                        <tr><th>Class</th><th style="text-align:right;">Count</th></tr>
                    </thead>
                    <tbody>{breakdown_rows}</tbody>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_compliance_summary(summary)

    table_col, violation_col = st.columns([3, 2], gap="medium")
    with table_col:
        render_worker_table(workers)
    with violation_col:
        render_violation_summary(workers, summary)

    with st.expander("Raw Detections & Compliance JSON"):
        st.json(
            {
                "success": success_flag,
                "total_detections": total_detections,
                "detections": detections,
                "compliance": compliance,
            }
        )


def render_guidelines_page() -> None:
    """Render reference information about PPE compliance rules and model classes."""
    st.markdown(
        f"""
        <div class="panel-card">
            <div class="section-label">Compliance Assessment Logic</div>
            <p style="font-size: 0.9rem; line-height: 1.55; margin-bottom: 0.75rem;">
                Each detected <strong>Person</strong> is evaluated independently using geometric bounding-box
                association for head (<code>helmet</code> / <code>no_helmet</code>) and torso
                (<code>vest</code> / <code>no_vest</code>) regions.
            </p>
            <ul style="font-size: 0.875rem; line-height: 1.65; color: {PALETTE["text"]}; margin-bottom: 0;">
                <li><strong>Compliant:</strong> Both helmet and safety vest are positively associated with no conflicting violations.</li>
                <li><strong>Violation:</strong> A <code>no_helmet</code> or <code>no_vest</code> detection is associated with the worker.</li>
                <li><strong>Inconclusive / Unknown:</strong> Absence of a detection is never assumed compliant; if a PPE item is occluded or cannot be reliably associated, it is marked <code>Unknown</code> and the worker is marked <code>Inconclusive</code>.</li>
                <li><strong>Compliance Percentage:</strong> Computed across conclusive workers only: <code>compliant / (compliant + violating) * 100</code>.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Render restrained footer with model and inference metadata."""
    st.markdown(
        """
        <div class="dashboard-footer">
            <span>Model: YOLO11s (<code>models/best.pt</code>)</span>
            <span>Classes: Person, helmet, no_helmet, vest, no_vest | Inference: 640px, conf 0.35</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==========================================
# 5. MAIN APPLICATION FLOW
# ==========================================


def main() -> None:
    st.set_page_config(
        page_title="Workplace Safety Monitoring",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    page, api_url = render_sidebar()
    is_online, status_detail = check_backend_health(api_url)
    render_header(is_online, status_detail)

    if page == "Compliance Guidelines":
        render_guidelines_page()
        render_footer()
        return

    st.markdown('<div class="section-label">Image Inspection</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Upload a construction-site image for PPE compliance inspection",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_signature = f"{uploaded_file.name}:{len(file_bytes)}"

        # Reset stale analysis if a different file is selected
        if st.session_state.get("last_file_signature") != file_signature:
            st.session_state.pop("last_result", None)
            st.session_state["last_file_signature"] = file_signature

        action_col, preview_col = st.columns([1, 3], gap="medium")
        with action_col:
            st.markdown(
                f"""
                <div class="panel-card">
                    <div class="section-label">Selected File</div>
                    <div style="font-size: 0.85rem; word-break: break-word;"><strong>{html.escape(uploaded_file.name)}</strong></div>
                    <div style="font-size: 0.8rem; color: {PALETTE["muted_text"]}; margin-top: 0.25rem;">
                        Size: {len(file_bytes) / 1024:.1f} KB
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            analyze_clicked = st.button("Analyze Image", type="primary", use_container_width=True)

        with preview_col:
            try:
                preview_image = Image.open(io.BytesIO(file_bytes))
                st.image(preview_image, caption="Uploaded Source Image", width=360)
            except (UnidentifiedImageError, OSError):
                st.warning("Preview unavailable: the uploaded file does not appear to be a valid image.")

        if analyze_clicked:
            with st.spinner("Running detection and compliance assessment..."):
                try:
                    result_payload = send_image_for_detection(
                        detect_url=api_url,
                        file_name=uploaded_file.name,
                        file_bytes=file_bytes,
                        content_type=uploaded_file.type or "application/octet-stream",
                    )
                    st.session_state["last_result"] = result_payload
                except ValueError as exc:
                    st.error(f"Validation error: {exc}")
                except ConnectionError as exc:
                    st.error(f"Connection error: {exc}")
                except RuntimeError as exc:
                    st.error(str(exc))

        if "last_result" in st.session_state:
            st.markdown("---")
            render_detection_results(st.session_state["last_result"])
    else:
        st.markdown(
            f"""
            <div class="panel-card" style="color: {PALETTE["muted_text"]}; font-size: 0.875rem;">
                Upload a site photograph above and click <strong>Analyze Image</strong> to run PPE detection and worker compliance evaluation.
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_footer()


if __name__ == "__main__":
    main()

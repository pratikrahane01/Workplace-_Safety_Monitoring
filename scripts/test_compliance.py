"""
Synthetic unit tests for `backend/app/services/compliance_service.py`.

Run from the project root:
    myenv\\Scripts\\python.exe scripts/test_compliance.py
"""

import json
import sys
from pathlib import Path

# Ensure project root is importable when executed directly as a script
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.compliance_service import assess_compliance  # noqa: E402

CLASS_IDS = {
    "Person": 0,
    "helmet": 1,
    "no_helmet": 2,
    "no_vest": 3,
    "vest": 4,
}


def make_detection(
    class_name: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    confidence: float = 0.90,
) -> dict:
    """Helper to construct a synthetic detection in YOLO service format."""
    return {
        "class_id": CLASS_IDS[class_name],
        "class_name": class_name,
        "confidence": confidence,
        "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
    }


def run_test(name: str, detections: list[dict], checks) -> None:
    """Execute a test case, print its formatted output, and run assertions."""
    print(f"\n=== {name} ===")
    result = assess_compliance(detections)
    print(json.dumps(result, indent=2))
    checks(result)
    print(f"[PASS] {name}")


def main() -> None:
    # 1. Worker with helmet and vest
    def check_case_1(res: dict) -> None:
        assert res["summary"]["total_workers"] == 1
        assert res["summary"]["compliant_workers"] == 1
        assert res["summary"]["violating_workers"] == 0
        assert res["summary"]["inconclusive_workers"] == 0
        assert res["summary"]["compliance_percentage"] == 100.0
        w = res["workers"][0]
        assert w["worker_id"] == "Worker 1"
        assert w["helmet_status"] == "Compliant"
        assert w["vest_status"] == "Compliant"
        assert w["overall_status"] == "Compliant"
        assert len(w["associated_ppe"]) == 2

    run_test(
        "Test 1: Worker with helmet and vest",
        [
            make_detection("Person", 100, 100, 300, 500, 0.95),
            make_detection("helmet", 160, 105, 240, 170, 0.92),
            make_detection("vest", 145, 195, 255, 340, 0.89),
        ],
        check_case_1,
    )

    # 2. Worker without helmet but with vest
    def check_case_2(res: dict) -> None:
        assert res["summary"]["total_workers"] == 1
        assert res["summary"]["violating_workers"] == 1
        assert res["summary"]["helmet_violations"] == 1
        assert res["summary"]["vest_violations"] == 0
        assert res["summary"]["compliance_percentage"] == 0.0
        w = res["workers"][0]
        assert w["helmet_status"] == "Violation"
        assert w["vest_status"] == "Compliant"
        assert w["overall_status"] == "Violation"

    run_test(
        "Test 2: Worker without helmet but with vest",
        [
            make_detection("Person", 100, 100, 300, 500, 0.93),
            make_detection("no_helmet", 165, 110, 235, 175, 0.88),
            make_detection("vest", 145, 195, 255, 340, 0.91),
        ],
        check_case_2,
    )

    # 3. Worker with helmet but without vest
    def check_case_3(res: dict) -> None:
        assert res["summary"]["total_workers"] == 1
        assert res["summary"]["violating_workers"] == 1
        assert res["summary"]["helmet_violations"] == 0
        assert res["summary"]["vest_violations"] == 1
        assert res["summary"]["compliance_percentage"] == 0.0
        w = res["workers"][0]
        assert w["helmet_status"] == "Compliant"
        assert w["vest_status"] == "Violation"
        assert w["overall_status"] == "Violation"

    run_test(
        "Test 3: Worker with helmet but without vest",
        [
            make_detection("Person", 100, 100, 300, 500, 0.94),
            make_detection("helmet", 160, 105, 240, 170, 0.90),
            make_detection("no_vest", 145, 200, 255, 345, 0.87),
        ],
        check_case_3,
    )

    # 4. Worker without helmet and without vest
    def check_case_4(res: dict) -> None:
        assert res["summary"]["total_workers"] == 1
        assert res["summary"]["violating_workers"] == 1
        assert res["summary"]["helmet_violations"] == 1
        assert res["summary"]["vest_violations"] == 1
        assert res["summary"]["compliance_percentage"] == 0.0
        w = res["workers"][0]
        assert w["helmet_status"] == "Violation"
        assert w["vest_status"] == "Violation"
        assert w["overall_status"] == "Violation"

    run_test(
        "Test 4: Worker without helmet and without vest",
        [
            make_detection("Person", 100, 100, 300, 500, 0.91),
            make_detection("no_helmet", 165, 110, 235, 175, 0.86),
            make_detection("no_vest", 145, 200, 255, 345, 0.85),
        ],
        check_case_4,
    )

    # 5. Multiple workers with separate PPE detections (including slight worker overlap)
    def check_case_5(res: dict) -> None:
        assert res["summary"]["total_workers"] == 3
        assert res["summary"]["compliant_workers"] == 1
        assert res["summary"]["violating_workers"] == 1
        assert res["summary"]["inconclusive_workers"] == 1
        assert res["summary"]["helmet_violations"] == 1
        assert res["summary"]["vest_violations"] == 0
        # Conclusive workers = 1 compliant + 1 violating = 2 => 50.0%
        assert res["summary"]["compliance_percentage"] == 50.0

        w1, w2, w3 = res["workers"]
        assert w1["worker_id"] == "Worker 1"
        assert w1["overall_status"] == "Compliant"
        assert w2["worker_id"] == "Worker 2"
        assert w2["helmet_status"] == "Violation"
        assert w2["vest_status"] == "Compliant"
        assert w2["overall_status"] == "Violation"
        assert w3["worker_id"] == "Worker 3"
        assert w3["helmet_status"] == "Compliant"
        assert w3["vest_status"] == "Unknown"
        assert w3["overall_status"] == "Inconclusive"

    run_test(
        "Test 5: Multiple workers with separate PPE detections",
        [
            # Worker 1 (compliant)
            make_detection("Person", 50, 100, 230, 500, 0.95),
            make_detection("helmet", 105, 108, 175, 170, 0.91),
            make_detection("vest", 90, 195, 195, 345, 0.89),
            # Worker 2 (slightly overlaps Worker 1 horizontally; missing helmet, wearing vest)
            make_detection("Person", 210, 100, 390, 500, 0.92),
            make_detection("no_helmet", 265, 110, 335, 175, 0.88),
            make_detection("vest", 250, 200, 355, 345, 0.90),
            # Worker 3 (wearing helmet, vest occluded/undetected -> Inconclusive)
            make_detection("Person", 450, 100, 630, 500, 0.90),
            make_detection("helmet", 505, 108, 575, 172, 0.87),
        ],
        check_case_5,
    )

    # 6. Empty detection list
    def check_case_6(res: dict) -> None:
        assert res["workers"] == []
        assert res["summary"] == {
            "total_workers": 0,
            "compliant_workers": 0,
            "violating_workers": 0,
            "inconclusive_workers": 0,
            "helmet_violations": 0,
            "vest_violations": 0,
            "compliance_percentage": 0.0,
        }

    run_test("Test 6: Empty detection list", [], check_case_6)

    # 7. PPE detections that cannot be confidently associated
    def check_case_7(res: dict) -> None:
        assert res["summary"]["total_workers"] == 1
        assert res["summary"]["compliant_workers"] == 0
        assert res["summary"]["violating_workers"] == 0
        assert res["summary"]["inconclusive_workers"] == 1
        assert res["summary"]["compliance_percentage"] == 0.0
        w = res["workers"][0]
        assert w["helmet_status"] == "Unknown"
        assert w["vest_status"] == "Unknown"
        assert w["overall_status"] == "Inconclusive"
        assert w["associated_ppe"] == []

    run_test(
        "Test 7: Unassociated PPE detections (nearby/misplaced)",
        [
            make_detection("Person", 100, 100, 300, 500, 0.93),
            # Helmet placed on ground / near feet (wrong vertical region)
            make_detection("helmet", 160, 430, 240, 490, 0.90),
            # Vest sitting next to worker outside person bounding box
            make_detection("vest", 320, 210, 420, 350, 0.88),
            # Unrelated no_helmet far away
            make_detection("no_helmet", 500, 110, 570, 175, 0.84),
        ],
        check_case_7,
    )

    print("\nAll 7 compliance test cases passed!")


if __name__ == "__main__":
    main()

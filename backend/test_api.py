"""
Phase 6 – Stages 3 & 5: FastAPI Integration & Validation Test Suite
-----------------------------------------------------------------
Tests all FastAPI endpoints, cross-field validation rules, feature
engineering consistency, 85-column model input alignment, and error handling.
"""

from pathlib import Path
import sys

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

for path in (PROJECT_ROOT, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from backend.main import _build_model_input_dataframe, app  # noqa: E402
from prediction import get_expected_features  # noqa: E402
from backend.schemas import HousePredictionRequest  # noqa: E402


VALID_PAYLOAD = {
    "Neighborhood": "CollgCr",
    "Gr Liv Area": 1710,
    "Total Bsmt SF": 856,
    "Full Bath": 2,
    "Half Bath": 1,
    "Bsmt Full Bath": 1,
    "Bsmt Half Bath": 0,
    "Overall Qual": 7,
    "Overall Cond": 5,
    "Year Built": 2003,
    "Year Remod/Add": 2003,
    "Yr Sold": 2008,
    "Garage Area": 548,
    "Garage Cars": 2,
    "Lot Area": 8450,
    "Open Porch SF": 61,
    "Enclosed Porch": 0,
    "3Ssn Porch": 0,
    "Screen Porch": 0,
    "extra_features": {
        "Kitchen Qual": "Gd",
        "Central Air": "Y",
        "1st Flr SF": 856,
        "2nd Flr SF": 854,
        "Bedroom AbvGr": 3,
    },
}


def run_tests() -> None:
    """Execute all Stage 3 & Stage 5 integration tests."""
    # Verify 85-feature alignment directly
    req = HousePredictionRequest(**VALID_PAYLOAD)
    input_df, eng = _build_model_input_dataframe(req)
    expected_features = get_expected_features()
    assert list(input_df.columns) == expected_features, "85-column order mismatch."
    assert input_df.shape == (1, 85), f"Unexpected shape: {input_df.shape}"
    print("[PASS] Model input schema alignment -> (1, 85) exact column match")

    with TestClient(app) as client:
        # 1. Root & Health & Model-Info endpoints
        assert client.get("/").status_code == 200
        resp_health = client.get("/api/health")
        assert resp_health.status_code == 200 and resp_health.json()["model_loaded"] is True
        resp_info = client.get("/api/model-info")
        assert resp_info.status_code == 200 and resp_info.json()["expected_feature_count"] == 85
        print("[PASS] GET /, /api/health, /api/model-info -> 200 OK")

        # 2. Valid prediction + engineered features verification
        resp_pred1 = client.post("/api/predict", json=VALID_PAYLOAD)
        assert resp_pred1.status_code == 200, resp_pred1.text
        p1 = resp_pred1.json()
        assert p1["engineered_features"] == {
            "total_sf": 2566.0,
            "total_bathrooms": 3.5,
            "total_porch_sf": 61.0,
            "house_age": 5,
            "years_since_remodel": 5,
            "has_garage": 1,
        }
        print(f"[PASS] POST /api/predict (valid #1) -> ${p1['predicted_price']:,.2f}")

        # 3. Repeated prediction with modified values
        payload2 = dict(VALID_PAYLOAD)
        payload2["Gr Liv Area"] = 2200
        payload2["Overall Qual"] = 8
        resp_pred2 = client.post("/api/predict", json=payload2)
        assert resp_pred2.status_code == 200, resp_pred2.text
        p2 = resp_pred2.json()
        assert p2["predicted_price"] != p1["predicted_price"]
        assert p2["engineered_features"]["total_sf"] == 3056.0
        print(f"[PASS] POST /api/predict (repeated #2) -> ${p2['predicted_price']:,.2f}")

        # 4. Invalid year combinations
        bad_year1 = dict(VALID_PAYLOAD, **{"Year Built": 2005, "Year Remod/Add": 2000})
        assert client.post("/api/predict", json=bad_year1).status_code == 422
        bad_year2 = dict(VALID_PAYLOAD, **{"Year Remod/Add": 2009, "Yr Sold": 2008})
        assert client.post("/api/predict", json=bad_year2).status_code == 422
        bad_year3 = dict(VALID_PAYLOAD, **{"Yr Sold": 2015})
        assert client.post("/api/predict", json=bad_year3).status_code == 422
        print("[PASS] Cross-field year validation (Year Built <= Remodel <= Yr Sold in 2006-2010) -> 422")

        # 5. Logically inconsistent garage inputs
        bad_garage1 = dict(VALID_PAYLOAD, **{"Garage Area": 0, "Garage Cars": 2})
        assert client.post("/api/predict", json=bad_garage1).status_code == 422
        bad_garage2 = dict(VALID_PAYLOAD)
        bad_garage2["extra_features"] = {"Garage Type": "None"}
        assert client.post("/api/predict", json=bad_garage2).status_code == 422
        print("[PASS] Cross-field garage consistency validation -> 422")

        # 6. Negative numerical values & out-of-range quality
        bad_num = dict(VALID_PAYLOAD, **{"Gr Liv Area": -100, "Overall Qual": 15})
        assert client.post("/api/predict", json=bad_num).status_code == 422
        bad_bed = dict(VALID_PAYLOAD)
        bad_bed["extra_features"] = {"Bedroom AbvGr": -1}
        assert client.post("/api/predict", json=bad_bed).status_code == 422
        print("[PASS] Negative/out-of-range numerical validation -> 422")

        # 7. Missing required field
        missing = dict(VALID_PAYLOAD)
        missing.pop("Gr Liv Area")
        assert client.post("/api/predict", json=missing).status_code == 422
        print("[PASS] Missing required field -> 422")

        # 8. Invalid categorical & malformed JSON
        assert client.post("/api/predict", json=dict(VALID_PAYLOAD, **{"Neighborhood": "Invalid"})).status_code == 422
        assert client.post(
            "/api/predict",
            content="{bad json",
            headers={"Content-Type": "application/json"},
        ).status_code == 422
        print("[PASS] Invalid category & malformed JSON -> 422")

    print("\nAll Stage 5 integration tests PASSED.")


if __name__ == "__main__":
    run_tests()

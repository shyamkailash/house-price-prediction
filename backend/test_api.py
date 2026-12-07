"""
Phase 6 – Stage 3: FastAPI TestClient Validation Suite
------------------------------------------------------
Tests all FastAPI endpoints, input validation, error handling, and
prediction response format using fastapi.testclient.TestClient.
"""

from pathlib import Path
import sys

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from main import app  # noqa: E402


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
    """Execute all Stage 3 FastAPI endpoint and validation tests."""
    with TestClient(app) as client:
        # 1. Root endpoint
        resp_root = client.get("/")
        assert resp_root.status_code == 200, resp_root.text
        assert "House Price Prediction API" in resp_root.json()["message"]
        print("[PASS] GET / ->", resp_root.json())

        # 2. Health endpoint
        resp_health = client.get("/api/health")
        assert resp_health.status_code == 200, resp_health.text
        health_data = resp_health.json()
        assert health_data["status"] == "healthy"
        assert health_data["model_loaded"] is True
        assert health_data["estimator_type"] == "ExtraTreesRegressor"
        assert health_data["expected_feature_count"] == 85
        print("[PASS] GET /api/health ->", health_data)

        # 3. Model-info endpoint
        resp_info = client.get("/api/model-info")
        assert resp_info.status_code == 200, resp_info.text
        info_data = resp_info.json()
        assert info_data["expected_feature_count"] == 85
        assert info_data["numerical_feature_count"] == 42
        assert info_data["categorical_feature_count"] == 43
        assert "RMSE" in info_data["metrics"]
        print("[PASS] GET /api/model-info ->", {
            "model_name": info_data["model_name"],
            "estimator_type": info_data["estimator_type"],
            "expected_feature_count": info_data["expected_feature_count"],
            "metrics_keys": list(info_data["metrics"].keys()),
        })

        # 4. Valid prediction request
        resp_pred = client.post("/api/predict", json=VALID_PAYLOAD)
        assert resp_pred.status_code == 200, resp_pred.text
        pred_data = resp_pred.json()
        assert isinstance(pred_data["predicted_price"], float)
        assert pred_data["predicted_price"] > 0
        assert pred_data["currency"] == "USD"
        assert pred_data["expected_feature_count"] == 85
        assert pred_data["engineered_features"]["total_sf"] == 2566.0
        assert pred_data["engineered_features"]["total_bathrooms"] == 3.5
        assert pred_data["engineered_features"]["house_age"] == 5
        assert pred_data["engineered_features"]["has_garage"] == 1
        print("[PASS] POST /api/predict (valid) ->", pred_data)

        # 5. Missing required input
        missing_payload = dict(VALID_PAYLOAD)
        missing_payload.pop("Gr Liv Area")
        resp_missing = client.post("/api/predict", json=missing_payload)
        assert resp_missing.status_code == 422, resp_missing.text
        print("[PASS] POST /api/predict (missing required field) -> 422")

        # 6. Invalid numerical values
        bad_num_payload = dict(VALID_PAYLOAD)
        bad_num_payload["Gr Liv Area"] = -100
        bad_num_payload["Overall Qual"] = 99
        resp_bad_num = client.post("/api/predict", json=bad_num_payload)
        assert resp_bad_num.status_code == 422, resp_bad_num.text
        print("[PASS] POST /api/predict (invalid numerical values) -> 422")

        # 7. Invalid categorical value (Neighborhood)
        bad_cat_payload = dict(VALID_PAYLOAD)
        bad_cat_payload["Neighborhood"] = "InvalidNeighborhood"
        resp_bad_cat = client.post("/api/predict", json=bad_cat_payload)
        assert resp_bad_cat.status_code == 422, resp_bad_cat.text
        print("[PASS] POST /api/predict (invalid Neighborhood) -> 422")

        # 8. Invalid categorical value inside extra_features
        bad_extra_payload = dict(VALID_PAYLOAD)
        bad_extra_payload["extra_features"] = {"Kitchen Qual": "InvalidGrade"}
        resp_bad_extra = client.post("/api/predict", json=bad_extra_payload)
        assert resp_bad_extra.status_code == 422, resp_bad_extra.text
        print("[PASS] POST /api/predict (invalid extra_features category) -> 422")

        # 9. Invalid JSON body
        resp_bad_json = client.post(
            "/api/predict",
            content="{invalid json",
            headers={"Content-Type": "application/json"},
        )
        assert resp_bad_json.status_code == 422, resp_bad_json.text
        print("[PASS] POST /api/predict (malformed JSON) -> 422")

    print("\nAll 9 FastAPI Stage 3 tests PASSED.")


if __name__ == "__main__":
    run_tests()

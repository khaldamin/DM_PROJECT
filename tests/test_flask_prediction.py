"""
Unit tests for the Flask /api/predict endpoint and related endpoints.
Uses Flask test client — no server needs to be running.
"""
import json
import io
from types import SimpleNamespace

import numpy as np
import pandas as pd
import sys
import os

import pytest

# Ensure project root is on sys.path (pytest.ini already does this, but be explicit)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Import the Flask app object without triggering load_ml_pipeline at module level
from app import app as flask_app


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    """Create a Flask test client with TESTING mode enabled."""
    flask_app.config["TESTING"] = True
    with flask_app.test_client() as c:
        yield c


VALID_PAYLOAD = {
    "a_age": 28,
    "b_age": 25,
    "a_education": 3,
    "b_education": 3,
    "a_career_ambition": 7,
    "b_career_ambition": 6,
    "a_openness": 8,
    "b_openness": 7,
    "a_extraversion": 6,
    "b_extraversion": 5,
    "a_agreeableness": 7,
    "b_agreeableness": 8,
    "a_conscientiousness": 7,
    "b_conscientiousness": 6,
    "a_chronotype": 5,
    "b_chronotype": 6,
    "a_spontaneity": 6,
    "b_spontaneity": 7,
    "a_emotional_expressiveness": 7,
    "b_emotional_expressiveness": 8,
    "a_location": "Paris",
    "b_location": "Paris",
    "a_career_field": "Engineering",
    "b_career_field": "Science",
    "a_love_language": "Words of Affirmation",
    "b_love_language": "Words of Affirmation",
}


@pytest.fixture
def threshold_artifacts(monkeypatch, tmp_path):
    import app as app_module
    from src.benchmark_data import load_benchmark_summary

    results = tmp_path / "results"
    results.mkdir()
    summary_path = results / "summary.json"
    summary_path.write_text(json.dumps({
        "best_model": "Tuned XGBoost", "metrics": {}, "best_params": {}, "best_threshold": 0.335,
    }), encoding="utf-8")
    monkeypatch.setattr(app_module, "load_benchmark_summary", lambda _root: load_benchmark_summary(tmp_path))

    class FakePreprocessor:
        numerical_raw_cols = app_module.REQUIRED_NUMERIC_FIELDS
        categorical_cols = app_module.REQUIRED_STRING_FIELDS

        def transform(self, frame):
            return frame

        def create_features(self, frame):
            return pd.DataFrame({
                "personality_euclidean_dist": [0.2], "avg_trait_diff": [0.1],
                "big5_harmony_score": [0.9],
            })

    class FakeModel:
        def predict(self, frame):
            return np.zeros(len(frame), dtype=int)

        def predict_proba(self, frame):
            return np.tile([0.6, 0.4], (len(frame), 1))

    preprocessor, model = FakePreprocessor(), FakeModel()
    monkeypatch.setattr(app_module, "PREPROCESSOR", preprocessor)
    monkeypatch.setattr(app_module, "BEST_MODEL", model)
    monkeypatch.setattr(app_module, "EXPLAINER", None)
    monkeypatch.setattr(app_module.joblib, "load", lambda path: preprocessor if path.endswith("preprocessor.pkl") else model)
    monkeypatch.setattr(app_module, "identify_archetype", lambda *_args, **_kwargs: {"id": 0})
    monkeypatch.setattr(app_module, "compute_cross_archetype_affinity", lambda *_args: 0)
    return summary_path


def test_threshold_metadata_preserves_model_decisions(client, threshold_artifacts):
    response = client.post("/api/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.get_json()
    metadata = body["threshold_metadata"]
    assert metadata == {
        "active_threshold": 0.5, "optimal_threshold": 0.335,
        "threshold_status": "unverified", "threshold_source": "results/summary.json:best_threshold",
        "threshold_applied": False, "classification_method": "model.predict",
    }
    assert body["compatibility_score"] == 40
    assert body["compatible"] == 0

    csv_data = pd.DataFrame([VALID_PAYLOAD]).to_csv(index=False).encode()
    batch = client.post("/batch-inference", data={"file": (io.BytesIO(csv_data), "pairs.csv")})
    assert batch.status_code == 200
    assert json.loads(batch.headers["X-Threshold-Metadata"]) == metadata
    assert "Not Compatible" in batch.get_data(as_text=True)


@pytest.mark.parametrize("contents", [None, "{invalid", '{"best_model":"X","metrics":{},"best_threshold":"0.335"}',
                                      '{"best_model":"X","metrics":{},"best_threshold":2}'])
def test_threshold_metadata_unavailable_does_not_block_prediction(client, threshold_artifacts, contents):
    if contents is None:
        threshold_artifacts.unlink()
    else:
        threshold_artifacts.write_text(contents, encoding="utf-8")
    response = client.post("/api/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.get_json()
    assert body["compatible"] == 0
    assert body["threshold_metadata"]["active_threshold"] == 0.5
    assert body["threshold_metadata"]["optimal_threshold"] is None
    assert body["threshold_metadata"]["threshold_applied"] is False


@pytest.mark.parametrize("summary", [None, [], [0.335], "0.335", 42])
def test_invalid_summary_does_not_change_prediction(client, threshold_artifacts, monkeypatch, summary):
    import app as app_module

    monkeypatch.setattr(app_module, "load_benchmark_summary", lambda _root: summary)
    response = client.post("/api/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.get_json()
    assert body["compatible"] == 0
    assert body["compatibility_score"] == 40
    assert body["threshold_metadata"]["active_threshold"] == 0.5
    assert body["threshold_metadata"]["optimal_threshold"] is None
    assert body["threshold_metadata"]["threshold_source"] is None
    assert body["threshold_metadata"]["threshold_applied"] is False


def test_summary_loader_failure_does_not_block_prediction(client, threshold_artifacts, monkeypatch):
    import app as app_module

    def failing_loader(_root):
        raise RuntimeError("summary unavailable")

    monkeypatch.setattr(app_module, "load_benchmark_summary", failing_loader)
    response = client.post("/api/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    assert response.get_json()["compatible"] == 0
    assert response.get_json()["threshold_metadata"]["optimal_threshold"] is None


def test_batch_threshold_header_only_for_predictions(client, threshold_artifacts, monkeypatch):
    import app as app_module

    csv_data = pd.DataFrame([VALID_PAYLOAD]).to_csv(index=False).encode()
    response = client.post("/batch-inference", data={"file": (io.BytesIO(csv_data), "pairs.csv")})
    assert response.status_code == 200
    assert json.loads(response.headers["X-Threshold-Metadata"])["optimal_threshold"] == 0.335

    for response in (
        client.get("/batch-inference"),
        client.post("/batch-inference", data={}),
        client.post("/batch-inference", data={"file": (io.BytesIO(b"invalid"), "pairs.csv")}),
    ):
        assert "X-Threshold-Metadata" not in response.headers

    def failing_load(_path):
        raise OSError("artifact unavailable")

    monkeypatch.setattr(app_module.joblib, "load", failing_load)
    response = client.post("/batch-inference", data={"file": (io.BytesIO(csv_data), "pairs.csv")})
    assert response.status_code == 500
    assert "X-Threshold-Metadata" not in response.headers


def test_experimental_threshold_is_loaded_without_changing_decision(client, threshold_artifacts):
    summary = json.loads(threshold_artifacts.read_text(encoding="utf-8"))
    summary["best_threshold"] = 0.25
    threshold_artifacts.write_text(json.dumps(summary), encoding="utf-8")
    response = client.post("/api/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.get_json()
    assert body["threshold_metadata"]["optimal_threshold"] == 0.25
    assert body["compatible"] == 0


def test_thresholds_displayed_on_index_and_benchmark(client, threshold_artifacts, monkeypatch):
    import app as app_module
    summary = json.loads(threshold_artifacts.read_text(encoding="utf-8"))
    monkeypatch.setattr(app_module, "load_benchmark_data", lambda _root: ([], summary))
    for path in ("/", "/benchmark"):
        response = client.get(path)
        assert response.status_code == 200
        page = response.get_data(as_text=True)
        assert "0.5" in page and "0.335" in page
        assert "non vérifié" in page
        assert "n’est pas utilisé pour les prédictions" in page


# ---------------------------------------------------------------------------
# Tests — /api/predict
# ---------------------------------------------------------------------------

class TestPredictEndpoint:

    def test_valid_payload_returns_200(self, client):
        """A fully-populated payload must yield HTTP 200."""
        response = client.post(
            "/api/predict",
            data=json.dumps(VALID_PAYLOAD),
            content_type="application/json",
        )
        assert response.status_code == 200

    def test_valid_payload_response_structure(self, client):
        """Response JSON must contain all expected keys with correct types."""
        response = client.post(
            "/api/predict",
            data=json.dumps(VALID_PAYLOAD),
            content_type="application/json",
        )
        body = response.get_json()

        assert body is not None, "Response body must be valid JSON"
        assert body.get("success") is True, "success must be True"

        expected_keys = [
            "compatibility_score",
            "compatible",
            "estimated_longevity_months",
            "big5_harmony_score",
            "avg_trait_diff",
            "personality_distance",
        ]
        for key in expected_keys:
            assert key in body, f"Key '{key}' missing from response"

    def test_compatibility_score_in_valid_range(self, client):
        """compatibility_score must be a number between 0 and 100."""
        response = client.post(
            "/api/predict",
            data=json.dumps(VALID_PAYLOAD),
            content_type="application/json",
        )
        body = response.get_json()
        score = body["compatibility_score"]
        assert isinstance(score, (int, float)), "compatibility_score must be numeric"
        assert 0 <= score <= 100, f"compatibility_score out of range: {score}"

    def test_compatible_is_binary(self, client):
        """compatible field must be 0 or 1."""
        response = client.post(
            "/api/predict",
            data=json.dumps(VALID_PAYLOAD),
            content_type="application/json",
        )
        body = response.get_json()
        assert body["compatible"] in (0, 1), (
            f"compatible must be 0 or 1, got {body['compatible']}"
        )

    def test_longevity_in_valid_range(self, client):
        """estimated_longevity_months must be between 3 and 120."""
        response = client.post(
            "/api/predict",
            data=json.dumps(VALID_PAYLOAD),
            content_type="application/json",
        )
        body = response.get_json()
        longevity = body["estimated_longevity_months"]
        assert 3 <= longevity <= 120, f"longevity out of range: {longevity}"

    def test_invalid_payload_returns_400(self, client):
        """Sending an empty JSON object should return HTTP 400."""
        response = client.post(
            "/api/predict",
            data=json.dumps({}),
            content_type="application/json",
        )
        assert response.status_code == 400

    def test_invalid_payload_error_message(self, client):
        """400 response must include a descriptive error field."""
        response = client.post(
            "/api/predict",
            data=json.dumps({}),
            content_type="application/json",
        )
        body = response.get_json()
        assert body is not None
        assert body.get("success") is False
        assert "error" in body

    def test_missing_required_field_returns_400(self, client):
        """Omitting a required numeric field must return HTTP 400."""
        incomplete = {k: v for k, v in VALID_PAYLOAD.items() if k != "a_age"}
        response = client.post(
            "/api/predict",
            data=json.dumps(incomplete),
            content_type="application/json",
        )
        assert response.status_code == 400

    def test_missing_location_returns_400(self, client):
        """Omitting a_location must return HTTP 400."""
        incomplete = {k: v for k, v in VALID_PAYLOAD.items() if k != "a_location"}
        response = client.post(
            "/api/predict",
            data=json.dumps(incomplete),
            content_type="application/json",
        )
        assert response.status_code == 400

    def test_non_json_body_returns_400(self, client):
        """Sending non-JSON body must return HTTP 400."""
        response = client.post(
            "/api/predict",
            data="this is not json",
            content_type="text/plain",
        )
        assert response.status_code == 400

    def test_different_locations_accepted(self, client):
        """Different cities for a and b must still produce a valid response."""
        payload = dict(VALID_PAYLOAD)
        payload["b_location"] = "Lyon"
        response = client.post(
            "/api/predict",
            data=json.dumps(payload),
            content_type="application/json",
        )
        assert response.status_code == 200
        body = response.get_json()
        assert body.get("success") is True

    def test_different_love_languages_accepted(self, client):
        """Mismatched love languages must still produce a valid response."""
        payload = dict(VALID_PAYLOAD)
        payload["b_love_language"] = "Acts of Service"
        response = client.post(
            "/api/predict",
            data=json.dumps(payload),
            content_type="application/json",
        )
        assert response.status_code == 200
        body = response.get_json()
        assert body.get("success") is True

    def test_trait_boundaries_are_normalized_once_before_preprocessing(self, client, monkeypatch):
        import app as app_module

        assert app_module.load_ml_pipeline()
        real_preprocessor = app_module.PREPROCESSOR
        captured = {}

        class PreprocessorSpy:
            feature_names = real_preprocessor.feature_names

            def transform(self, frame):
                captured["frame"] = frame.copy()
                return real_preprocessor.transform(frame)

            def create_features(self, frame):
                return real_preprocessor.create_features(frame)

        def archetype_spy(values, prefix=""):
            captured.setdefault("archetypes", []).append(dict(values))
            return {"id": 0, "name": "test", "description": "test", "confidence_distance": 0.0}

        monkeypatch.setattr(app_module, "PREPROCESSOR", PreprocessorSpy())
        monkeypatch.setattr(app_module, "EXPLAINER", None)
        monkeypatch.setattr(app_module, "identify_archetype", archetype_spy)
        payload = dict(VALID_PAYLOAD)
        payload["a_openness"] = 1
        payload["b_openness"] = 10

        response = client.post("/api/predict", json=payload)

        assert response.status_code == 200
        assert captured["frame"].loc[0, "a_openness"] == pytest.approx(0.1)
        assert captured["frame"].loc[0, "b_openness"] == pytest.approx(1.0)
        assert captured["archetypes"][0]["a_openness"] == pytest.approx(0.1)
        assert captured["archetypes"][1]["b_openness"] == pytest.approx(1.0)

    def test_model_unavailable_returns_503_without_fallback(self, client, monkeypatch):
        import app as app_module

        monkeypatch.setattr(app_module, "BEST_MODEL", None)
        monkeypatch.setattr(app_module, "PREPROCESSOR", None)
        monkeypatch.setattr(app_module, "load_ml_pipeline", lambda: False)

        response = client.post("/api/predict", json=VALID_PAYLOAD)

        assert response.status_code == 503
        assert response.get_json()["success"] is False
        assert "compatibility_score" not in response.get_json()

    def test_shap_failure_does_not_block_model_prediction(self, client, monkeypatch):
        import app as app_module

        assert app_module.load_ml_pipeline()

        class BrokenExplainer:
            def __call__(self, _features):
                raise RuntimeError("SHAP unavailable")

        monkeypatch.setattr(app_module, "EXPLAINER", BrokenExplainer())
        response = client.post("/api/predict", json=VALID_PAYLOAD)

        assert response.status_code == 200
        body = response.get_json()
        assert body["prediction_source"] == "saved_ml_model"
        assert body["estimated_longevity_source"] == "heuristic_estimate"
        assert body["xai_available"] is False
        assert body["xai_breakdown"] == {"strengths": [], "frictions": []}

    def test_import_mode_loads_artifacts_independent_of_working_directory(self, client, monkeypatch, tmp_path):
        import app as app_module

        monkeypatch.setattr(app_module, "BEST_MODEL", None)
        monkeypatch.setattr(app_module, "PREPROCESSOR", None)
        monkeypatch.setattr(app_module, "EXPLAINER", None)
        monkeypatch.chdir(tmp_path)

        response = client.post("/api/predict", json=VALID_PAYLOAD)

        assert response.status_code == 200
        assert response.get_json()["prediction_source"] == "saved_ml_model"

    @pytest.mark.parametrize("field,value", [
        ("a_age", 56), ("a_education", 6), ("a_openness", 0),
        ("a_openness", 11), ("a_location", "   "),
    ])
    def test_out_of_contract_inputs_are_rejected(self, client, field, value):
        payload = dict(VALID_PAYLOAD)
        payload[field] = value
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 400


# ---------------------------------------------------------------------------
# Tests — /api/health
# ---------------------------------------------------------------------------

class TestHealthEndpoint:

    def test_health_returns_200(self, client):
        """GET /api/health must return HTTP 200."""
        response = client.get("/api/health")
        assert response.status_code == 200

    def test_health_response_structure(self, client):
        """Health response must contain status and model_loaded keys."""
        response = client.get("/api/health")
        body = response.get_json()
        assert body is not None
        assert "status" in body
        assert "model_loaded" in body

    def test_health_status_value(self, client):
        """status field must be a recognisable string ('ok', 'healthy', …)."""
        response = client.get("/api/health")
        body = response.get_json()
        assert isinstance(body["status"], str)
        assert body["status"].lower() in ("ok", "healthy", "ready", "degraded")

    def test_health_model_loaded_is_bool(self, client):
        """model_loaded must be a boolean."""
        response = client.get("/api/health")
        body = response.get_json()
        assert isinstance(body["model_loaded"], bool)


# ---------------------------------------------------------------------------
# Tests — /api/model-info
# ---------------------------------------------------------------------------

class TestModelInfoEndpoint:

    def test_model_info_returns_200(self, client):
        """GET /api/model-info must return HTTP 200."""
        response = client.get("/api/model-info")
        assert response.status_code == 200

    def test_model_info_response_structure(self, client):
        """model-info must contain best_model and metrics keys."""
        response = client.get("/api/model-info")
        body = response.get_json()
        assert body is not None
        assert "best_model" in body
        assert "metrics" in body

    def test_model_info_works_without_comparison_csv(self, client, monkeypatch, tmp_path):
        import json

        results_dir = tmp_path / "results"
        results_dir.mkdir()
        expected_summary = {
            "best_model": "Tuned XGBoost",
            "metrics": {"Accuracy": 0.72645},
            "best_params": {"n_estimators": 200},
        }
        (results_dir / "summary.json").write_text(
            json.dumps(expected_summary), encoding="utf-8"
        )
        monkeypatch.setattr(flask_app, "root_path", str(tmp_path))

        response = client.get("/api/model-info")

        assert response.status_code == 200
        assert response.get_json() == expected_summary
        assert not (results_dir / "model_comparison.csv").exists()


class TestModelComparisonSources:

    def test_benchmark_and_api_share_root_csv_and_verification_status(self, client, monkeypatch, tmp_path):
        from src.benchmark_data import load_benchmark_data

        monkeypatch.chdir(tmp_path)
        comparison, summary = load_benchmark_data()
        api_response = client.get("/api/model-comparison")
        page_response = client.get("/benchmark")

        assert api_response.status_code == 200
        body = api_response.get_json()
        assert len(body["models"]) == 8
        assert [row["Model"] for row in body["models"]] == [row["Model"] for row in comparison]
        assert body["models"] == comparison
        assert summary["best_model"] == "Tuned XGBoost"
        assert next(row for row in body["models"] if row["Model"] == summary["best_model"])["independently_re_evaluated"] is True
        assert all(
            row["independently_re_evaluated"] is False
            for row in body["models"] if row["Model"] != summary["best_model"]
        )
        html = page_response.get_data(as_text=True)
        assert 'class="best"' in html
        assert "Tuned XGBoost" in html
        assert "Valeur enregistrée ; non réévaluée indépendamment" in html
        assert "Réévalué depuis le modèle sauvegardé" in html

    def test_comparison_api_returns_safe_error_without_fallback(self, client, monkeypatch, caplog):
        import src.api.enhanced_routes as enhanced_routes

        def unavailable(*_args, **_kwargs):
            raise FileNotFoundError("canonical benchmark files missing")

        monkeypatch.setattr(enhanced_routes, "load_benchmark_data", unavailable)
        response = client.get("/api/model-comparison")
        assert response.status_code == 503
        body = response.get_json()
        assert body["success"] is False
        assert "canonical benchmark files missing" not in body["error"]
        assert "temporairement indisponibles" in body["error"]
        assert "canonical benchmark files missing" in caplog.text
        assert "models" not in body


class TestExploratoryClustering:
    NOTICE = "Analyse exploratoire uniquement — non utilisée par le modèle prédictif (silhouette = 0.0851)"

    def test_available_statistics_include_exploratory_notice(self, client, monkeypatch, tmp_path):
        tables = tmp_path / "results" / "tables"
        tables.mkdir(parents=True)
        (tables / "clustering_comparison.csv").write_text(
            "Algorithm,N_Clusters,Silhouette_Score,Noise_Ratio\n"
            "K-Means,4,0.0851,\nDBSCAN,1,,0.0015\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(flask_app, "root_path", str(tmp_path))

        response = client.get("/api/clustering-stats")
        body = response.get_json()
        assert response.status_code == 200
        assert body["exploratory_only"] is True
        assert body["message"] == self.NOTICE
        assert body["clustering_algorithms"][0]["Silhouette_Score"] == 0.0851
        assert body["clustering_algorithms"][1]["Silhouette_Score"] is None
        assert "NaN" not in response.get_data(as_text=True)

    def test_missing_csv_returns_unavailable_without_statistics(self, client, monkeypatch, tmp_path):
        monkeypatch.setattr(flask_app, "root_path", str(tmp_path))
        response = client.get("/api/clustering-stats")
        body = response.get_json()
        assert response.status_code == 503
        assert body["success"] is False
        assert body["exploratory_only"] is True
        assert body["message"] == self.NOTICE
        assert "indisponibles" in body["error"]
        assert "clustering_algorithms" not in body

    @pytest.mark.parametrize("contents", [b"invalid\nvalue\n", b"\xff\xfe\xff"])
    def test_unreadable_csv_returns_no_statistics(self, client, monkeypatch, tmp_path, contents):
        tables = tmp_path / "results" / "tables"
        tables.mkdir(parents=True)
        (tables / "clustering_comparison.csv").write_bytes(contents)
        monkeypatch.setattr(flask_app, "root_path", str(tmp_path))
        response = client.get("/api/clustering-stats")
        body = response.get_json()
        assert response.status_code == 500
        assert body["success"] is False
        assert body["exploratory_only"] is True
        assert "clustering_algorithms" not in body

    def test_archetypes_page_displays_exploratory_notice(self, client):
        response = client.get("/archetypes")
        assert response.status_code == 200
        assert self.NOTICE in response.get_data(as_text=True)


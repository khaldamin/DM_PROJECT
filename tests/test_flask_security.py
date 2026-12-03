import csv
import html
import io
import json

import numpy as np
import pytest
from werkzeug.exceptions import Forbidden

import app as app_module


@pytest.fixture
def client():
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as test_client:
        yield test_client


def _batch_schema():
    categorical = [
        "a_location", "b_location", "a_career_field", "b_career_field",
        "a_love_language", "b_love_language",
    ]
    numeric = [
        "a_age", "a_education", "a_career_ambition", "a_openness",
        "a_extraversion", "a_agreeableness", "a_conscientiousness",
        "a_chronotype", "a_spontaneity", "a_emotional_expressiveness",
        "b_age", "b_education", "b_career_ambition", "b_openness",
        "b_extraversion", "b_agreeableness", "b_conscientiousness",
        "b_chronotype", "b_spontaneity", "b_emotional_expressiveness",
    ]
    row = {column: "Example" for column in categorical}
    row.update({column: 1.0 for column in numeric})
    row.update({"a_age": 28, "b_age": 30, "a_education": 3, "b_education": 4})
    return categorical, numeric, row


class _FakePreprocessor:
    def __init__(self):
        self.categorical_cols, self.numerical_raw_cols, _ = _batch_schema()
        self.received_frame = None

    def transform(self, frame):
        self.received_frame = frame.copy()
        return frame


class _FakeModel:
    def predict(self, _features):
        return np.array([1])

    def predict_proba(self, _features):
        return np.array([[0.2, 0.8]])


def _stub_batch_artifacts(monkeypatch):
    preprocessor = _FakePreprocessor()
    model = _FakeModel()

    def fake_load(path):
        return preprocessor if path.endswith("preprocessor.pkl") else model

    monkeypatch.setattr(app_module.joblib, "load", fake_load)
    return preprocessor


def test_run_configuration_uses_safe_defaults_and_development_opt_in():
    assert app_module.flask_run_options({}) == {
        "host": "127.0.0.1", "port": 5000, "debug": False,
    }
    assert app_module.flask_run_options({
        "CUPID_ENV": "development", "CUPID_DEBUG": "true",
    })["debug"] is True
    assert app_module.flask_run_options({
        "CUPID_ENV": "production", "CUPID_DEBUG": "true",
    })["debug"] is False
    assert app_module.flask_run_options({"CUPID_HOST": "0.0.0.0"})["host"] == "0.0.0.0"


def test_upload_limit_defaults_to_cover_project_csv_sizes_and_is_configurable():
    assert app_module.max_request_bytes({}) == 25 * 1024 * 1024
    assert app_module.max_request_bytes({"CUPID_MAX_UPLOAD_MB": "32"}) == 32 * 1024 * 1024
    with pytest.raises(ValueError):
        app_module.max_request_bytes({"CUPID_MAX_UPLOAD_MB": "0"})


def test_html_and_api_http_errors_have_safe_content_types(client):
    html_response = client.get("/not-a-real-page")
    api_response = client.get("/api/not-a-real-endpoint")

    assert html_response.status_code == 404
    assert html_response.mimetype == "text/html"
    assert "introuvable" in html_response.get_data(as_text=True)
    assert api_response.status_code == 404
    assert api_response.is_json
    assert api_response.get_json()["success"] is False
    assert "introuvable" in api_response.get_json()["error"]


def test_forbidden_http_error_keeps_403_status_and_safe_message():
    from app import handle_http_error

    with app_module.app.test_request_context("/restricted"):
        body, status = handle_http_error(Forbidden(description="private details"))
    assert status == 403
    assert "private details" not in body


def test_prediction_internal_failure_returns_safe_json_500(client, monkeypatch):
    payload = {
        "a_age": 28, "b_age": 30, "a_education": 3, "b_education": 4,
        "a_location": "Paris", "b_location": "Lyon",
        "a_career_field": "Tech", "b_career_field": "Arts",
        "a_love_language": "Quality Time", "b_love_language": "Acts of Service",
    }
    for trait in app_module.TRAIT_NAMES:
        payload[f"a_{trait}"] = 5
        payload[f"b_{trait}"] = 6

    class FailingPreprocessor:
        def transform(self, _frame):
            raise RuntimeError("private filesystem path C:/private/model.pkl")

    monkeypatch.setattr(app_module, "BEST_MODEL", object())
    monkeypatch.setattr(app_module, "PREPROCESSOR", FailingPreprocessor())
    monkeypatch.setattr(app_module, "EXPLAINER", None)

    response = client.post("/api/predict", json=payload)

    assert response.status_code == 500
    assert response.is_json
    assert "C:/private" not in response.get_data(as_text=True)
    assert response.get_json()["error"] == "Prediction failed due to an internal model error."


def test_internal_errors_are_logged_but_not_returned_to_html_client(
    client, monkeypatch, caplog
):
    def fail_read(*_args, **_kwargs):
        raise RuntimeError("private path C:/private/model-cache")

    monkeypatch.setattr(app_module.pd, "read_csv", fail_read)
    response = client.get("/dataquality")

    assert response.status_code == 500
    assert response.mimetype == "text/html"
    assert "private path" not in response.get_data(as_text=True)
    assert "C:/private/model-cache" in caplog.text


def test_api_error_does_not_expose_internal_paths(client, monkeypatch, caplog):
    def fail_summary(*_args, **_kwargs):
        raise OSError("missing file C:/private/results/summary.json")

    monkeypatch.setattr(app_module, "load_benchmark_summary", fail_summary)
    response = client.get("/api/model-info")

    assert response.status_code == 503
    assert response.is_json
    assert "C:/private" not in response.get_data(as_text=True)
    assert "C:/private/results/summary.json" in caplog.text


def test_benchmark_error_is_safe_html_with_service_status(client, monkeypatch, caplog):
    def fail_benchmark(*_args, **_kwargs):
        raise OSError("cannot read C:/private/results/benchmark.csv")

    monkeypatch.setattr(app_module, "load_benchmark_data", fail_benchmark)
    response = client.get("/benchmark")
    assert response.status_code == 503
    assert response.mimetype == "text/html"
    assert "C:/private" not in response.get_data(as_text=True)
    assert "C:/private/results/benchmark.csv" in caplog.text


def test_clustering_metrics_use_project_root_from_other_working_directory(
    client, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    response = client.get("/api/clustering-stats")
    assert response.status_code == 200
    assert response.get_json()["clustering_algorithms"]


def test_clustering_metrics_error_hides_path_and_logs_details(client, monkeypatch, caplog):
    import src.api.enhanced_routes as enhanced_routes

    def fail_read(*_args, **_kwargs):
        raise OSError("cannot read C:/private/results/clustering.csv")

    monkeypatch.setattr(enhanced_routes.pd, "read_csv", fail_read)
    response = client.get("/api/clustering-stats")

    assert response.status_code == 500
    assert response.is_json
    assert "C:/private" not in response.get_data(as_text=True)
    assert "C:/private/results/clustering.csv" in caplog.text


def test_batch_upload_accepts_csv_with_required_model_columns(client, monkeypatch):
    _stub_batch_artifacts(monkeypatch)
    _, _, row = _batch_schema()
    csv_text = io.StringIO()
    writer = csv.DictWriter(csv_text, fieldnames=list(row))
    writer.writeheader()
    writer.writerow(row)

    response = client.post(
        "/batch-inference",
        data={"file": (
            io.BytesIO(csv_text.getvalue().encode("utf-8")),
            "pairs.csv", "text/plain",
        )},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    response_text = html.unescape(response.get_data(as_text=True))
    assert "Résultats des prédictions" in response_text


def test_batch_upload_assigns_converted_numeric_columns_before_preprocessor(
    client, monkeypatch
):
    preprocessor = _stub_batch_artifacts(monkeypatch)
    _, numeric_columns, row = _batch_schema()
    csv_text = io.StringIO()
    writer = csv.DictWriter(csv_text, fieldnames=list(row))
    writer.writeheader()
    writer.writerow(row)

    read_csv = app_module.pd.read_csv

    def read_all_columns_as_text(stream, **kwargs):
        return read_csv(stream, dtype=str, **kwargs)

    monkeypatch.setattr(app_module.pd, "read_csv", read_all_columns_as_text)
    response = client.post(
        "/batch-inference",
        data={"file": (io.BytesIO(csv_text.getvalue().encode("utf-8")), "pairs.csv")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    assert preprocessor.received_frame is not None
    assert all(
        np.issubdtype(preprocessor.received_frame[column].dtype, np.number)
        for column in numeric_columns
    )


@pytest.mark.parametrize("filename,content", [
    ("pairs.txt", b"a,b\n1,2\n"),
    ("pairs.csv", b'"unterminated field\n'),
    ("pairs.csv", b""),
    ("pairs.csv", b"not,a,model,schema\n1,2,3,4\n"),
])
def test_batch_upload_rejects_invalid_csv_content(client, monkeypatch, filename, content):
    _stub_batch_artifacts(monkeypatch)
    response = client.post(
        "/batch-inference",
        data={"file": (io.BytesIO(content), filename)},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert "Traceback" not in response.get_data(as_text=True)
    assert "FileNotFoundError" not in response.get_data(as_text=True)


@pytest.mark.parametrize("invalid_value", ["NaN", "Infinity", "-Infinity", "not-a-number"])
def test_batch_upload_rejects_non_finite_or_non_numeric_values(
    client, monkeypatch, invalid_value
):
    _stub_batch_artifacts(monkeypatch)
    _, _, row = _batch_schema()
    row["a_age"] = invalid_value
    csv_text = io.StringIO()
    writer = csv.DictWriter(csv_text, fieldnames=list(row))
    writer.writeheader()
    writer.writerow(row)
    response = client.post(
        "/batch-inference",
        data={"file": (io.BytesIO(csv_text.getvalue().encode()), "pairs.csv")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert "nombres finis" in response.get_data(as_text=True)


def test_upload_size_limit_returns_413_for_html_and_json(client, monkeypatch):
    monkeypatch.setitem(app_module.app.config, "MAX_CONTENT_LENGTH", 256)
    oversized = b"x" * 2048

    html_response = client.post(
        "/batch-inference",
        data={"file": (io.BytesIO(oversized), "large.csv")},
        content_type="multipart/form-data",
    )
    api_response = client.post(
        "/api/predict", data=oversized, content_type="application/json"
    )

    assert html_response.status_code == 413
    assert html_response.mimetype == "text/html"
    assert "taille maximale" in html_response.get_data(as_text=True)
    assert api_response.status_code == 413
    assert api_response.is_json
    assert "taille maximale" in api_response.get_json()["error"]


@pytest.mark.parametrize("value", [
    "=1+1", "+SUM(A1:A2)", " -1+cmd", "\t@SUM(A1)",
    "\r\n=HYPERLINK(1)", "\ufeff=1+1",
])
def test_csv_formula_like_text_is_neutralized(value):
    assert app_module.sanitize_csv_cell(value) == "'" + value


def test_csv_sanitizer_preserves_ordinary_text_and_numeric_values():
    assert app_module.sanitize_csv_cell("ordinary value") == "ordinary value"
    assert app_module.sanitize_csv_cell(-12) == -12
    assert app_module.sanitize_csv_cell(0.25) == 0.25


def test_download_export_neutralizes_formula_text_and_preserves_numeric_values(client):
    records = [{
        "formula": " =1+1",
        "control_prefix": "\t@SUM(A1)",
        "ordinary": "Cupid pair",
        "negative_number": -17,
        "numeric_value": 3.5,
    }]
    response = client.post(
        "/download-predictions",
        data={"predictions_json": json.dumps(records)},
    )

    rows = list(csv.DictReader(io.StringIO(response.get_data(as_text=True).lstrip("\ufeff"))))
    assert response.status_code == 200
    assert rows[0]["formula"] == "' =1+1"
    assert rows[0]["control_prefix"] == "'\t@SUM(A1)"
    assert rows[0]["ordinary"] == "Cupid pair"
    assert rows[0]["negative_number"] == "-17"
    assert rows[0]["numeric_value"] == "3.5"


@pytest.mark.parametrize("predictions_json", ["not json", "{}", "[1,2]"])
def test_download_rejects_invalid_payload_as_400_without_exception_details(
    client, predictions_json
):
    response = client.post(
        "/download-predictions", data={"predictions_json": predictions_json}
    )
    assert response.status_code == 400
    assert "Traceback" not in response.get_data(as_text=True)

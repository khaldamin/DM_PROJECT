import hashlib
import importlib
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_FIGURES = (
    "confusion_matrix.png",
    "feature_importance.png",
    "model_comparison.png",
    "roc_curve.png",
)


def _snapshot_files(directory):
    return {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in directory.rglob("*") if path.is_file()
    }


def _snapshot_csvs(directory):
    return {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in directory.rglob("*.csv") if path.is_file()
    }


def _write_valid_comparison(root):
    results = root / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "model_comparison.csv").write_text(
        "Model,Accuracy,Precision,Recall,F1-Score,ROC-AUC\n"
        "Logistic Regression,0.7,0.7,0.7,0.7,0.75\n"
        "Tuned XGBoost,0.8,0.8,0.8,0.8,0.85\n",
        encoding="utf-8",
    )
    (results / "summary.json").write_text(
        '{"best_model":"Tuned XGBoost","metrics":{"F1-Score":0.8}}',
        encoding="utf-8",
    )


def _write_valid_predictions(root):
    tables = root / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    (tables / "logistic_regression_predictions.csv").write_text(
        "test_row,y_true,y_proba,y_pred\n"
        "0,0,0.1,0\n1,1,0.8,1\n2,1,0.4,0\n3,0,0.7,1\n",
        encoding="utf-8",
    )


def _module():
    sys.modules.pop("generate_missing_figures", None)
    return importlib.import_module("generate_missing_figures")


def test_import_does_not_change_any_existing_results_file():
    results = PROJECT_ROOT / "results"
    before = _snapshot_files(results)

    _module()

    assert _snapshot_files(results) == before


def test_generation_uses_canonical_results_and_does_not_write_csvs(tmp_path, capsys):
    _write_valid_comparison(tmp_path)
    _write_valid_predictions(tmp_path)
    tables = tmp_path / "results" / "tables"
    (tables / "tuning_results.csv").write_text(
        "mean_test_score,std_test_score,rank_test_score,params\n"
        "0.66,0.01,1,{}\n",
        encoding="utf-8",
    )
    csv_before = _snapshot_csvs(tmp_path / "results")

    _module().generate_missing_figures(root=tmp_path)

    assert _snapshot_csvs(tmp_path / "results") == csv_before
    figures = tmp_path / "results" / "figures"
    assert (figures / "model_comparison.png").is_file()
    assert (figures / "confusion_matrix.png").is_file()
    assert (figures / "roc_curve.png").is_file()
    assert "provenance" in capsys.readouterr().out


@pytest.mark.parametrize("tuning_content", [None, "not,a,valid,tuning,table\n1,2,3,4,5\n"])
def test_absent_or_invalid_tuning_csv_is_never_fabricated_or_rewritten(
    tmp_path, capsys, tuning_content
):
    _write_valid_comparison(tmp_path)
    tables = tmp_path / "results" / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    tuning_path = tables / "tuning_results.csv"
    if tuning_content is not None:
        tuning_path.write_text(tuning_content, encoding="utf-8")
        original_bytes = tuning_path.read_bytes()
    else:
        original_bytes = None

    _module().generate_missing_figures(root=tmp_path)

    output = capsys.readouterr().out
    if original_bytes is None:
        assert not tuning_path.exists()
        assert "aucun résultat de tuning" in output.lower()
    else:
        assert tuning_path.read_bytes() == original_bytes
        assert "incompatibles" in output.lower()


def test_invalid_comparison_skips_only_comparison_figure(tmp_path, capsys):
    results = tmp_path / "results"
    results.mkdir()
    (results / "model_comparison.csv").write_text(
        "Model,accuracy\nXGBoost,not-a-score\n", encoding="utf-8"
    )
    _write_valid_predictions(tmp_path)

    _module().generate_missing_figures(root=tmp_path)

    figures = results / "figures"
    assert not (figures / "model_comparison.png").exists()
    assert (figures / "confusion_matrix.png").is_file()
    assert (figures / "roc_curve.png").is_file()
    assert "comparaison ignorée" in capsys.readouterr().out.lower()


def test_running_generator_preserves_all_historical_results():
    results = PROJECT_ROOT / "results"
    figures = results / "figures"
    assert all((figures / name).is_file() for name in RESULT_FIGURES)
    before = _snapshot_files(results)

    _module().generate_missing_figures(root=PROJECT_ROOT)

    assert _snapshot_files(results) == before

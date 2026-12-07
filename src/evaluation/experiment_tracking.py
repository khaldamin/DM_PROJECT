"""Atomic, versioned output handling for new ML experiments."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import uuid


def library_versions():
    """Return installed versions for the libraries relevant to this project."""
    versions = {}
    for distribution in ("numpy", "pandas", "scikit-learn", "scipy", "xgboost"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    return versions


def _json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _json_safe(value):
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if hasattr(value, "item"):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


class ExperimentRun:
    """Stage one experiment's outputs, then publish the complete run atomically."""

    REQUIRED_METADATA = {
        "model", "model_params", "preprocessing", "cv", "metrics",
        "train_rows", "test_rows", "seed",
    }

    def __init__(self, root, experiment_name):
        self.root = Path(root).resolve()
        self.experiment_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", experiment_name).strip("_.-")
        if not self.experiment_name:
            raise ValueError("experiment_name must contain at least one safe character")
        self.experiments_dir = self.root / "results" / "experiments" / self.experiment_name
        self.run_id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            + "_" + uuid.uuid4().hex[:8]
        )
        self.staging_dir = self.experiments_dir / ".staging" / self.run_id
        self.final_dir = self.experiments_dir / self.run_id
        self._published = False
        self.staging_dir.mkdir(parents=True, exist_ok=False)

    def path(self, relative_path):
        relative_path = Path(relative_path)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError("Experiment artifact paths must stay inside the run directory")
        path = self.staging_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def write_dataframe(self, relative_path, dataframe, **kwargs):
        path = self.path(relative_path)
        temporary = path.with_name(path.name + ".tmp")
        dataframe.to_csv(temporary, **kwargs)
        os.replace(temporary, path)
        return path

    def write_json(self, relative_path, value):
        path = self.path(relative_path)
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(_json_safe(value), stream, indent=2, ensure_ascii=False,
                      allow_nan=False, default=_json_default)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        return path

    def save_figure(self, relative_path, figure, **kwargs):
        path = self.path(relative_path)
        temporary = path.with_name(path.stem + ".tmp" + path.suffix)
        figure.savefig(temporary, format=path.suffix.lstrip("."), **kwargs)
        os.replace(temporary, path)
        return path

    def write_object(self, relative_path, value):
        """Persist a joblib-compatible model inside the unpublished run stage."""
        import joblib

        path = self.path(relative_path)
        temporary = path.with_name(path.name + ".tmp")
        joblib.dump(value, temporary)
        os.replace(temporary, path)
        return path

    def publish(self, metadata):
        missing = sorted(self.REQUIRED_METADATA - set(metadata))
        if missing:
            raise ValueError(f"Experiment metadata is missing: {', '.join(missing)}")
        artifacts = [
            path for path in self.staging_dir.rglob("*")
            if path.is_file() and path.name != "manifest.json"
        ]
        if not artifacts:
            raise ValueError("Refusing to publish an experiment run without result artifacts")
        temporary_artifacts = [path for path in artifacts if path.name.endswith(".tmp") or ".tmp." in path.name]
        if temporary_artifacts:
            relative = ", ".join(str(path.relative_to(self.staging_dir)) for path in temporary_artifacts)
            raise ValueError(f"Refusing to publish temporary artifacts: {relative}")
        empty_artifacts = [path for path in artifacts if path.stat().st_size == 0]
        if empty_artifacts:
            relative = ", ".join(str(path.relative_to(self.staging_dir)) for path in empty_artifacts)
            raise ValueError(f"Refusing to publish empty result artifacts: {relative}")
        artifact_inventory = []
        for path in sorted(artifacts):
            digest = hashlib.sha256()
            with path.open("rb") as artifact_file:
                for chunk in iter(lambda: artifact_file.read(1024 * 1024), b""):
                    digest.update(chunk)
            artifact_inventory.append({
                "path": path.relative_to(self.staging_dir).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": digest.hexdigest(),
            })
        manifest = {
            "experiment": self.experiment_name,
            "run_id": self.run_id,
            "executed_at_utc": datetime.now(timezone.utc).isoformat(),
            **metadata,
            "library_versions": library_versions(),
            "artifacts": artifact_inventory,
            "artifact_inventory_excludes": "manifest.json (self-referential hash omitted)",
        }
        self.write_json("manifest.json", manifest)
        if not (self.staging_dir / "manifest.json").stat().st_size:
            raise ValueError("Refusing to publish an empty experiment manifest")
        self.final_dir.parent.mkdir(parents=True, exist_ok=True)
        if self.final_dir.exists():
            raise FileExistsError(f"Refusing to overwrite experiment run: {self.final_dir}")
        os.replace(self.staging_dir, self.final_dir)
        self._published = True
        return self.final_dir

    def abort(self):
        """Remove only this run's private staging directory."""
        if self.staging_dir.exists() and not self._published:
            import shutil

            shutil.rmtree(self.staging_dir)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is not None or not self._published:
            self.abort()
        return False

"""Model loading and prediction wrapper."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib

from app.schemas import InsuranceInput
from app.train_fixture import (
    DEFAULT_MODEL_PATH,
    DEFAULT_MODEL_VERSION,
    records_to_matrix,
    train_and_save,
)


class ModelService:
    """Loads the persisted scikit-learn pipeline and serves predictions."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        model_version: str = DEFAULT_MODEL_VERSION,
        auto_train: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.model_version = model_version
        self.auto_train = auto_train
        self._pipeline: Any | None = None
        self._metadata: dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    def load(self) -> None:
        """Load the model artifact, optionally training the synthetic fixture."""
        if not self.model_path.exists():
            if not self.auto_train:
                raise FileNotFoundError(
                    f"Model artifact not found at {self.model_path}"
                )
            if os.getenv("VERCEL"):
                self.model_path = Path("/tmp/model.joblib")
            if not self.model_path.exists():
                try:
                    train_and_save(
                        model_path=self.model_path,
                        model_version=self.model_version,
                    )
                except OSError:
                    # Fallback to /tmp if the target directory is read-only.
                    self.model_path = Path("/tmp/model.joblib")
                    if not self.model_path.exists():
                        train_and_save(
                            model_path=self.model_path,
                            model_version=self.model_version,
                        )

        bundle = joblib.load(self.model_path)
        self._pipeline = bundle["pipeline"]
        self._metadata = dict(bundle["metadata"])
        self.model_version = str(
            self._metadata.get("model_version", self.model_version)
        )

    def predict(self, payload: InsuranceInput) -> float:
        """Return a non-negative predicted annual premium rounded to 2 decimals."""
        if self._pipeline is None:
            raise RuntimeError("Model is not loaded. Call load() first.")
        row = records_to_matrix([payload.model_dump()])
        raw_value = float(self._pipeline.predict(row)[0])
        return round(max(raw_value, 0.0), 2)

    def info(self) -> dict[str, Any]:
        """Return model metadata dictionary."""
        if not self._metadata:
            raise RuntimeError("Model metadata is unavailable. Call load() first.")
        return dict(self._metadata)

"""Unit tests for synthetic training, model loading, and golden inputs."""

from pathlib import Path

import pytest

from app.model import ModelService
from app.schemas import InsuranceInput
from app.train_fixture import ALL_FEATURES, SEED, train_and_save

GOLDEN_NON_SMOKER = InsuranceInput(
    age=32, bmi=24.5, children=1, smoker="no", region="northwest"
)
GOLDEN_SMOKER = InsuranceInput(
    age=32, bmi=24.5, children=1, smoker="yes", region="northwest"
)


def test_train_and_load_metadata(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"
    meta = train_and_save(model_path=model_path, model_version="1.2.3", seed=SEED)

    assert model_path.exists()
    assert model_path.with_suffix(".meta.json").exists()
    assert meta["seed"] == SEED
    assert meta["model_version"] == "1.2.3"
    assert meta["features"] == ALL_FEATURES
    assert meta["n_train"] == 960
    assert meta["n_test"] == 240
    assert meta["r2_test"] > 0.95

    service = ModelService(model_path=model_path, auto_train=False)
    service.load()
    assert service.is_loaded
    assert service.model_version == "1.2.3"
    assert service.info()["trained_on"] == "synthetic insurance premium fixture data"


def test_deterministic_predictions(tmp_path: Path) -> None:
    first = ModelService(model_path=tmp_path / "m1.joblib", auto_train=True)
    second = ModelService(model_path=tmp_path / "m2.joblib", auto_train=True)
    first.load()
    second.load()

    pred_one = first.predict(GOLDEN_NON_SMOKER)
    pred_two = second.predict(GOLDEN_NON_SMOKER)
    assert pred_one == pred_two
    assert 5000.0 <= pred_one <= 20000.0


def test_smoker_costs_more_than_non_smoker(tmp_path: Path) -> None:
    service = ModelService(model_path=tmp_path / "model.joblib", auto_train=True)
    service.load()

    non_smoker_pred = service.predict(GOLDEN_NON_SMOKER)
    smoker_pred = service.predict(GOLDEN_SMOKER)
    assert smoker_pred - non_smoker_pred > 10000.0


def test_auto_train_false_raises_when_missing(tmp_path: Path) -> None:
    service = ModelService(model_path=tmp_path / "missing.joblib", auto_train=False)
    with pytest.raises(FileNotFoundError):
        service.load()


def test_predict_before_load_raises(tmp_path: Path) -> None:
    service = ModelService(model_path=tmp_path / "model.joblib", auto_train=False)
    with pytest.raises(RuntimeError):
        service.predict(GOLDEN_NON_SMOKER)
    with pytest.raises(RuntimeError):
        service.info()

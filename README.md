# model-cicd-pipeline

A small FastAPI service that predicts insurance premiums from **synthetic** sample data, wrapped with automated tests, a hardened Docker build, smoke tests, and a GitHub Actions CI/CD pipeline.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Readiness check (`status`, `model_loaded`, `model_version`) |
| `GET` | `/model-info` | Model type, seed, split sizes, holdout metrics, and feature names |
| `POST` | `/predict` | Returns estimated annual premium (USD, synthetic demo); invalid inputs return `422` |

## Tests

Run locally with:

```bash
python -m pytest -v --cov=app --cov-report=term-missing
```

Latest run: **20 passed in 1.91s**, **99% coverage** across `app/` (`tests/test_api.py` and `tests/test_model.py`).

## What's in the repo so far

- `app/train_fixture.py`: Deterministic trainer (`SEED=42`) generating 1,200 synthetic records and fitting a scikit-learn `ColumnTransformer` + `Ridge` pipeline (`r2_test=0.9957`, `mae_test=354.18` on the 240-row holdout split).
- `app/schemas.py`: Strict Pydantic v2 schemas (`extra="forbid"`, numeric bounds).
- `app/model.py`: Model loader and prediction wrapper.
- `app/main.py`: FastAPI app with lifespan model loading.
- `tests/`: API and model tests covering health, metadata, golden inputs, determinism, boundary values, invalid payloads (`422`), and unloaded-model errors (`503`).

Next milestones: hardened Dockerfile + smoke test, and GitHub Actions workflow.

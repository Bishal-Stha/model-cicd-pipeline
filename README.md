# model-cicd-pipeline

A small FastAPI service that predicts insurance premiums from **synthetic** sample data, wrapped with automated tests, a hardened Docker build, smoke tests, and a GitHub Actions CI/CD pipeline.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Readiness check (`status`, `model_loaded`, `model_version`) |
| `GET` | `/model-info` | Model type, seed, split sizes, holdout metrics, and feature names |
| `POST` | `/predict` | Returns estimated annual premium (USD, synthetic demo); invalid inputs return `422` |

## Container & Smoke Test

- `Dockerfile`: Pinned `python:3.11-slim`, runtime-only dependencies, non-root `app` user, model artifact pre-built during image build (`python -m app.train_fixture`), stdlib `HEALTHCHECK`, and no secrets baked in.
- `.dockerignore`: Excludes tests, caches, `.env`, `.git`, and dev configs from the build context.
- `scripts/smoke_test.py`: Stdlib smoke script verifying `/health`, `/model-info`, golden non-smoker/smoker `/predict` responses (schema, range, smoker > non-smoker), and `422` rejection on invalid input.

```bash
python scripts/smoke_test.py --base-url http://127.0.0.1:8000
```

## Tests

```bash
python -m pytest -v --cov=app --cov-report=term-missing
```

Latest run: **20 passed in 1.91s**, **99% coverage** across `app/`.

Next milestone: GitHub Actions workflow (`ci.yml`) and `pyproject.toml` lint config.

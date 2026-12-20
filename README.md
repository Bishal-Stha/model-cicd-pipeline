# model-cicd-pipeline

A small FastAPI service that predicts insurance premiums from **synthetic** sample data, wrapped with automated tests, a hardened Docker build, smoke tests, and a GitHub Actions CI/CD pipeline.

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Readiness check (`status`, `model_loaded`, `model_version`) |
| `GET` | `/model-info` | Model type, seed, split sizes, holdout metrics, and feature names |
| `POST` | `/predict` | Returns estimated annual premium (USD, synthetic demo); invalid inputs return `422` |

## How the CI/CD pipeline works

Workflow file: `.github/workflows/ci.yml` (runs on pushes and pull requests to `main`).

| Job | Runs on | What it does |
| --- | --- | --- |
| `lint-and-test` | Push & PR | Installs `requirements-dev.txt`, runs `ruff check .`, `ruff format --check .`, and `pytest -v --cov=app` |
| `build-and-smoke-test` | Push & PR (`needs: lint-and-test`) | Builds the Docker image, starts it detached, polls `/health`, runs `scripts/smoke_test.py`, and tears down the container (`if: always()`) |
| `publish` | Push to `main` only (`needs: lint-and-test, build-and-smoke-test`) | Logs into GHCR with `GITHUB_TOKEN` (`packages: write`) and pushes `<sha>` and `latest` tags |

## Local Quick Start

```bash
pip install -r requirements-dev.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Run tests and smoke checks:

```bash
python -m pytest -v --cov=app --cov-report=term-missing
python scripts/smoke_test.py --base-url http://127.0.0.1:8000
```

Next milestone: final verification pass (live local smoke test, exact measured numbers, rollback guide, honest limitations).

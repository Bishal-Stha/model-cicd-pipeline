# model-cicd-pipeline

A small FastAPI service that predicts insurance premiums from **synthetic** sample data, wrapped with automated tests, a hardened Docker build, a golden-input smoke test, and a GitHub Actions CI/CD pipeline.

## Live demo (Vercel)

Live API base URL: `https://model-cicd-pipeline.vercel.app`

```bash
curl https://model-cicd-pipeline.vercel.app/health

curl -X POST https://model-cicd-pipeline.vercel.app/predict \
  -H "Content-Type: application/json" \
  -d '{"age":32,"bmi":24.5,"children":1,"smoker":"no","region":"northwest"}'
```

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Readiness check (`status`, `model_loaded`, `model_version`) |
| `GET` | `/model-info` | Model type, seed, split sizes, holdout metrics, and feature names |
| `POST` | `/predict` | Returns estimated annual premium (USD, synthetic demo); invalid inputs return `422` |

## Quick start

```bash
cp .env.example .env
pip install -r requirements-dev.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Or with Docker:

```bash
docker build -t model-cicd-pipeline:local .
docker run --rm -p 127.0.0.1:8000:8000 model-cicd-pipeline:local
```

## How CI/CD works

Workflow: `.github/workflows/ci.yml` (triggers on push and pull requests to `main`).

| Job | When it runs | What it does |
| --- | --- | --- |
| `lint-and-test` | Push & PR | Installs `requirements-dev.txt`, runs `ruff check .`, `ruff format --check .`, and `pytest -v --cov=app` |
| `build-and-smoke-test` | Push & PR (`needs: lint-and-test`) | Builds the Docker image, starts it detached, waits for `/health`, runs `scripts/smoke_test.py`, and tears down the container (`if: always()`) |
| `publish` | Push to `main` only (`needs: lint-and-test, build-and-smoke-test`) | Logs into GHCR using `GITHUB_TOKEN` (`packages: write`) and pushes `<commit-sha>` and `latest` tags |

The `Dockerfile` uses `python:3.11-slim`, installs runtime-only packages (`requirements.txt`), pre-builds the deterministic synthetic fixture during build, runs as a non-root `app` user, defines a stdlib `HEALTHCHECK`, and bakes in no secrets.

## Verified local results

All checks below were run locally on Python 3.11.15:

- **Lint & format**: `ruff check .` passed; `ruff format --check .` reported 10 files formatted.
- **Unit & API tests** (`python -m pytest -v --cov=app --cov-report=term-missing`): **20 passed in 1.81s**, **99% coverage** across `app/` (`app/main.py`, `app/model.py`, `app/schemas.py` at 100%; `app/train_fixture.py` at 97%).
- **Deterministic model metrics** (`SEED=42`, 960 train / 240 test synthetic rows): `r2_test = 0.9957`, `mae_test = 354.18`.
- **Live smoke test** (`python scripts/smoke_test.py --base-url http://127.0.0.1:8017` against local `uvicorn`):
  - `GET /health` -> `{'status': 'ok', 'model_loaded': True, 'model_version': '1.0.0'}`
  - `GET /model-info` -> `version=1.0.0 r2=0.9957 mae=354.18`
  - `POST /predict` (non-smoker golden input) -> `$10709.54`
  - `POST /predict` (smoker golden input) -> `$25191.69` (delta `$14482.15`)
  - `POST /predict` (invalid payload) -> HTTP `422`

## Rollback

Every push to `main` publishes an immutable commit-SHA tag alongside `latest`. If a release misbehaves, redeploy the previous working SHA tag (never rely only on `latest`):

```bash
docker pull ghcr.io/bishal-stha/model-cicd-pipeline:<previous-sha>
docker rm -f model-api || true
docker run -d --name model-api -p 8000:8000 \
  ghcr.io/bishal-stha/model-cicd-pipeline:<previous-sha>
python scripts/smoke_test.py --base-url http://127.0.0.1:8000
```

## Honest limitations

- **Synthetic data only**: The model is trained on 1,200 generated records and is not valid for real insurance pricing.
- **Local vs. CI execution**: Unit tests, ruff checks, workflow YAML parsing, and the smoke test were executed locally against `uvicorn`. The Docker image build/run was not executed on this machine to avoid filling limited root disk space; it runs in GitHub Actions on push to `main`.
- **No production infra included**: Auth, rate limiting, TLS termination, monitoring/alerting, and CD deployment targets are intentionally out of scope for this small demo.

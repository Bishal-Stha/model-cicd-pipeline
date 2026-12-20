# model-cicd-pipeline

A small FastAPI service that predicts insurance premiums from **synthetic** sample data, wrapped with automated tests, a hardened Docker build, smoke tests, and a GitHub Actions CI/CD pipeline.

## What's in the repo so far

- `app/train_fixture.py`: Deterministic trainer (`SEED=42`) that generates 1,200 synthetic insurance records and fits a scikit-learn `ColumnTransformer` + `Ridge` pipeline.
- `app/schemas.py`: Strict Pydantic v2 schemas for input validation and responses.
- `app/model.py`: Thin wrapper that loads the saved artifact (or builds it on first startup) and serves predictions.

Next milestones: FastAPI endpoints, pytest suite, hardened Dockerfile + smoke test, and GitHub Actions workflow.

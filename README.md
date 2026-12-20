# model-cicd-pipeline

A small FastAPI service that predicts insurance premiums from **synthetic** sample data, wrapped with automated tests, a hardened Docker build, smoke tests, and a GitHub Actions CI/CD pipeline.

## Status

Scaffolding in progress. Upcoming milestones will add:
- Deterministic synthetic training script and Pydantic schemas
- FastAPI inference API (`/health`, `/predict`, `/model-info`)
- Automated pytest suite
- Hardened Dockerfile and smoke test script
- GitHub Actions workflow (lint, test, container smoke test, GHCR publish)

"""Vercel serverless entrypoint for the FastAPI inference service."""

from app.main import app

if not app.state.model_service.is_loaded:
    app.state.model_service.load()

"""FastAPI inference service for synthetic insurance premium estimation."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from app.model import ModelService
from app.schemas import (
    HealthResponse,
    InsuranceInput,
    ModelInfoResponse,
    PredictionResponse,
)


def create_app(model_service: ModelService | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    service = model_service if model_service is not None else ModelService()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if not service.is_loaded:
            service.load()
        application.state.model_service = service
        yield

    application = FastAPI(
        title="Insurance Premium Estimator API (Synthetic Demo)",
        description=(
            "Deterministic scikit-learn regression service built on synthetic "
            "data to demonstrate automated testing, Docker hardening, and CI/CD."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.model_service = service

    @application.get("/health", response_model=HealthResponse, tags=["ops"])
    def health(request: Request) -> HealthResponse:
        svc: ModelService = request.app.state.model_service
        return HealthResponse(
            status="ok",
            model_loaded=svc.is_loaded,
            model_version=svc.model_version,
        )

    @application.get("/model-info", response_model=ModelInfoResponse, tags=["model"])
    def model_info(request: Request) -> ModelInfoResponse:
        svc: ModelService = request.app.state.model_service
        if not svc.is_loaded:
            raise HTTPException(status_code=503, detail="Model is not loaded.")
        return ModelInfoResponse(**svc.info())

    @application.post("/predict", response_model=PredictionResponse, tags=["model"])
    def predict(payload: InsuranceInput, request: Request) -> PredictionResponse:
        svc: ModelService = request.app.state.model_service
        if not svc.is_loaded:
            raise HTTPException(status_code=503, detail="Model is not loaded.")
        estimate = svc.predict(payload)
        return PredictionResponse(
            predicted_premium=estimate,
            model_version=svc.model_version,
        )

    return application


app = create_app()

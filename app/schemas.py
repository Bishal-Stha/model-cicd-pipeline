"""Pydantic request and response schemas for the inference API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Region = Literal["northeast", "northwest", "southeast", "southwest"]
SmokerStatus = Literal["yes", "no"]


class InsuranceInput(BaseModel):
    """Input features for a synthetic insurance premium estimate."""

    model_config = ConfigDict(extra="forbid")

    age: int = Field(..., ge=18, le=100, description="Applicant age in years.")
    bmi: float = Field(..., ge=10.0, le=60.0, description="Body mass index.")
    children: int = Field(..., ge=0, le=10, description="Number of dependents.")
    smoker: SmokerStatus = Field(..., description="Smoking status ('yes' or 'no').")
    region: Region = Field(..., description="Geographic region.")


class PredictionResponse(BaseModel):
    """Predicted annual insurance premium (synthetic demo units)."""

    predicted_premium: float = Field(..., ge=0.0)
    currency: Literal["USD"] = "USD"
    model_version: str
    synthetic_data_notice: str = (
        "Estimate from a deterministic model trained on synthetic sample data."
    )


class HealthResponse(BaseModel):
    """Service readiness and liveness status."""

    status: Literal["ok"]
    model_loaded: bool
    model_version: str


class ModelInfoResponse(BaseModel):
    """Metadata describing the loaded model artifact."""

    model_type: str
    model_version: str
    trained_on: str
    seed: int
    n_train: int
    n_test: int
    r2_test: float
    mae_test: float
    features: list[str]
    target: str

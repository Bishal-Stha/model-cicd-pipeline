"""FastAPI inference service for synthetic insurance premium estimation."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse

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

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        return _DEMO_HTML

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


_DEMO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Insurance Premium Estimator (Synthetic Demo)</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --accent-hover: #0ea5e9;
      --ok: #34d399;
      --err: #f87171;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
      padding: 2rem 1rem;
    }
    .container {
      max-width: 760px;
      margin: 0 auto;
    }
    header {
      margin-bottom: 1.5rem;
    }
    h1 {
      font-size: 1.65rem;
      margin: 0 0 0.4rem;
    }
    .subtitle {
      color: var(--muted);
      margin: 0;
      font-size: 0.95rem;
    }
    .links {
      display: flex;
      flex-wrap: wrap;
      gap: 0.6rem;
      margin-top: 0.9rem;
    }
    .links a {
      color: var(--accent);
      text-decoration: none;
      font-size: 0.85rem;
      padding: 0.3rem 0.7rem;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: var(--card);
    }
    .links a:hover {
      border-color: var(--accent);
    }
    .grid {
      display: grid;
      grid-template-columns: 1fr;
      gap: 1.25rem;
    }
    @media (min-width: 640px) {
      .grid { grid-template-columns: 1.15fr 0.85fr; }
    }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1.25rem;
    }
    .card h2 {
      font-size: 1.05rem;
      margin: 0 0 1rem;
    }
    .field {
      margin-bottom: 0.85rem;
    }
    label {
      display: block;
      font-size: 0.85rem;
      color: var(--muted);
      margin-bottom: 0.25rem;
    }
    input, select {
      width: 100%;
      padding: 0.5rem 0.65rem;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--bg);
      color: var(--text);
      font-size: 0.95rem;
    }
    button {
      width: 100%;
      padding: 0.65rem 1rem;
      border: none;
      border-radius: 6px;
      background: var(--accent);
      color: #0f172a;
      font-weight: 600;
      font-size: 0.95rem;
      cursor: pointer;
      margin-top: 0.4rem;
    }
    button:hover { background: var(--accent-hover); }
    .result {
      margin-top: 1rem;
      padding: 0.9rem;
      border-radius: 8px;
      background: var(--bg);
      border: 1px solid var(--border);
      display: none;
    }
    .result.visible { display: block; }
    .premium {
      font-size: 1.5rem;
      font-weight: 700;
      color: var(--ok);
    }
    .notice {
      font-size: 0.8rem;
      color: var(--muted);
      margin-top: 0.4rem;
    }
    .error { color: var(--err); font-size: 0.9rem; }
    dl {
      margin: 0;
      display: grid;
      grid-template-columns: auto 1fr;
      gap: 0.45rem 0.8rem;
      font-size: 0.88rem;
    }
    dt { color: var(--muted); }
    dd { margin: 0; text-align: right; font-weight: 500; }
    .badge {
      display: inline-block;
      padding: 0.15rem 0.5rem;
      border-radius: 999px;
      font-size: 0.78rem;
      background: rgba(52, 211, 153, 0.15);
      color: var(--ok);
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Insurance Premium Estimator (Synthetic Demo)</h1>
      <p class="subtitle">
        Deterministic scikit-learn regression service for CI/CD &amp; API demo.
      </p>
      <nav class="links">
        <a href="/docs">API Docs (/docs)</a>
        <a href="/health">Health (/health)</a>
        <a href="/model-info">Model Info (/model-info)</a>
      </nav>
    </header>

    <div class="grid">
      <section class="card">
        <h2>Estimate Annual Premium</h2>
        <form id="predict-form">
          <div class="field">
            <label for="age">Age (18-100)</label>
            <input id="age" name="age" type="number" min="18" max="100"
              value="35" required />
          </div>
          <div class="field">
            <label for="bmi">BMI (10.0-60.0)</label>
            <input id="bmi" name="bmi" type="number" min="10" max="60"
              step="0.1" value="26.4" required />
          </div>
          <div class="field">
            <label for="children">Children (0-10)</label>
            <input id="children" name="children" type="number" min="0"
              max="10" value="2" required />
          </div>
          <div class="field">
            <label for="smoker">Smoker</label>
            <select id="smoker" name="smoker">
              <option value="no" selected>no</option>
              <option value="yes">yes</option>
            </select>
          </div>
          <div class="field">
            <label for="region">Region</label>
            <select id="region" name="region">
              <option value="northeast">northeast</option>
              <option value="northwest">northwest</option>
              <option value="southeast" selected>southeast</option>
              <option value="southwest">southwest</option>
            </select>
          </div>
          <button type="submit">Predict Premium</button>
        </form>
        <div id="result" class="result" aria-live="polite"></div>
      </section>

      <aside class="card">
        <h2>Model Status &amp; Metrics</h2>
        <dl id="metrics">
          <dt>Status</dt><dd id="m-status">Loading...</dd>
          <dt>Version</dt><dd id="m-version">-</dd>
          <dt>Model Type</dt><dd id="m-type">-</dd>
          <dt>R2 (test)</dt><dd id="m-r2">-</dd>
          <dt>MAE (test)</dt><dd id="m-mae">-</dd>
          <dt>Samples</dt><dd id="m-samples">-</dd>
        </dl>
        <p class="notice">
          All estimates are generated from a deterministic model trained on
          synthetic sample data.
        </p>
      </aside>
    </div>
  </div>

  <script>
    async function loadMeta() {
      try {
        const [hRes, iRes] = await Promise.all([
          fetch("/health"),
          fetch("/model-info")
        ]);
        if (hRes.ok) {
          const h = await hRes.json();
          const st = h.model_loaded ? "Ready" : "Not loaded";
          document.getElementById("m-status").innerHTML =
            '<span class="badge">' + st + "</span>";
          document.getElementById("m-version").textContent = h.model_version;
        }
        if (iRes.ok) {
          const info = await iRes.json();
          document.getElementById("m-type").textContent = info.model_type;
          document.getElementById("m-r2").textContent =
            Number(info.r2_test).toFixed(4);
          document.getElementById("m-mae").textContent =
            "$" + Number(info.mae_test).toFixed(2);
          document.getElementById("m-samples").textContent =
            info.n_train + " train / " + info.n_test + " test";
        }
      } catch (_err) {
        document.getElementById("m-status").textContent = "Unavailable";
      }
    }

    document.getElementById("predict-form").addEventListener(
      "submit",
      async (e) => {
        e.preventDefault();
        const box = document.getElementById("result");
        box.className = "result visible";
        box.textContent = "Calculating...";
        const payload = {
          age: Number(document.getElementById("age").value),
          bmi: Number(document.getElementById("bmi").value),
          children: Number(document.getElementById("children").value),
          smoker: document.getElementById("smoker").value,
          region: document.getElementById("region").value
        };
        try {
          const res = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload)
          });
          const data = await res.json();
          if (!res.ok) {
            box.innerHTML = '<div class="error">Error: ' +
              (data.detail || res.statusText) + "</div>";
            return;
          }
          const amt = Number(data.predicted_premium).toLocaleString(
            "en-US",
            { minimumFractionDigits: 2, maximumFractionDigits: 2 }
          );
          box.innerHTML =
            '<div class="premium">$' + amt + " " + data.currency + "</div>" +
            '<div class="notice">' + data.synthetic_data_notice + "</div>";
        } catch (err) {
          box.innerHTML = '<div class="error">Request failed: ' +
            err.message + "</div>";
        }
      }
    );

    loadMeta();
  </script>
</body>
</html>
"""


app = create_app()

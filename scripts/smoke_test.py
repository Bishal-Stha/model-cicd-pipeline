"""Golden-input smoke test against a running model service URL.

Uses only the Python standard library so it can run inside CI or locally
without extra HTTP client dependencies.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from typing import Any

GOLDEN_NON_SMOKER = {
    "age": 32,
    "bmi": 24.5,
    "children": 1,
    "smoker": "no",
    "region": "northwest",
}
GOLDEN_SMOKER = {
    "age": 32,
    "bmi": 24.5,
    "children": 1,
    "smoker": "yes",
    "region": "northwest",
}
INVALID_PAYLOAD = {
    "age": 12,
    "bmi": 24.5,
    "children": -1,
    "smoker": "unknown",
    "region": "mars",
}


def request_json(
    url: str,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 5.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"raw": raw}
        return exc.code, body


def run_smoke_test(base_url: str, timeout: float = 5.0) -> None:
    base = base_url.rstrip("/")

    # 1. Health check
    status, health = request_json(f"{base}/health", timeout=timeout)
    assert status == 200, f"/health returned {status}: {health}"
    assert health.get("status") == "ok", f"Unexpected /health status: {health}"
    assert health.get("model_loaded") is True, f"Model not loaded: {health}"
    print(f"[PASS] GET /health -> {health}")

    # 2. Model metadata
    status, info = request_json(f"{base}/model-info", timeout=timeout)
    assert status == 200, f"/model-info returned {status}: {info}"
    assert info.get("seed") == 42, f"Unexpected seed: {info}"
    assert float(info.get("r2_test", 0.0)) > 0.9, f"Low r2_test: {info}"
    print(
        f"[PASS] GET /model-info -> version={info['model_version']} "
        f"r2={info['r2_test']} mae={info['mae_test']}"
    )

    # 3. Golden non-smoker prediction
    status, pred_ns = request_json(
        f"{base}/predict", method="POST", payload=GOLDEN_NON_SMOKER, timeout=timeout
    )
    assert status == 200, f"/predict (non-smoker) returned {status}: {pred_ns}"
    for key in (
        "predicted_premium",
        "currency",
        "model_version",
        "synthetic_data_notice",
    ):
        assert key in pred_ns, f"Missing key '{key}' in {pred_ns}"
    assert pred_ns["currency"] == "USD", f"Unexpected currency: {pred_ns}"
    ns_value = float(pred_ns["predicted_premium"])
    assert 5000.0 <= ns_value <= 20000.0, f"Out-of-range non-smoker value: {ns_value}"
    print(f"[PASS] POST /predict (non-smoker) -> ${ns_value:.2f}")

    # 4. Golden smoker prediction & monotonicity check
    status, pred_sm = request_json(
        f"{base}/predict", method="POST", payload=GOLDEN_SMOKER, timeout=timeout
    )
    assert status == 200, f"/predict (smoker) returned {status}: {pred_sm}"
    sm_value = float(pred_sm["predicted_premium"])
    assert sm_value - ns_value > 10000.0, (
        f"Expected smoker > non-smoker by >10000; got {sm_value} vs {ns_value}"
    )
    delta = sm_value - ns_value
    print(f"[PASS] POST /predict (smoker) -> ${sm_value:.2f} (delta=${delta:.2f})")

    # 5. Invalid payload validation (422)
    status, err_body = request_json(
        f"{base}/predict", method="POST", payload=INVALID_PAYLOAD, timeout=timeout
    )
    assert status == 422, f"Expected 422 on invalid payload, got {status}: {err_body}"
    print("[PASS] POST /predict (invalid payload) -> HTTP 422")

    print("All smoke checks passed.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run golden-input smoke checks against a running model service."
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Base URL of the running FastAPI service (default: http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Per-request timeout in seconds.",
    )
    args = parser.parse_args()
    run_smoke_test(args.base_url, timeout=args.timeout)
    return 0


if __name__ == "__main__":
    sys.exit(main())

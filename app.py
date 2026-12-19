"""OpenAI-compatible chat proxy with provider fallback."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import uvicorn
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

CONFIG_PATH = Path(__file__).with_name("config.yaml")


@dataclass
class Route:
    name: str
    base_url: str
    api_key_env: str
    model: str
    tier: str


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


CONFIG = load_config()
ROUTES: list[Route] = [Route(**r) for r in CONFIG.get("routes", [])]
TIMEOUT = float(CONFIG.get("timeout_seconds", 25))
RETRIES = int(CONFIG.get("retries_per_provider", 1))
COOLDOWN = float(CONFIG.get("cooldown_seconds", 30))

# name -> unix time until which the provider is skipped
_cooldown_until: dict[str, float] = {}

app = FastAPI(title="LLM Router")


def _in_cooldown(name: str) -> bool:
    return time.monotonic() < _cooldown_until.get(name, 0.0)


def _mark_cooled(name: str) -> None:
    _cooldown_until[name] = time.monotonic() + COOLDOWN


def _headers(route: Route) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    key = os.getenv(route.api_key_env) if route.api_key_env else None
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


async def _call_route(client: httpx.AsyncClient, route: Route, payload: dict[str, Any]) -> httpx.Response:
    body = dict(payload)
    body["model"] = route.model
    return await client.post(
        f"{route.base_url.rstrip('/')}/chat/completions",
        json=body,
        headers=_headers(route),
        timeout=TIMEOUT,
    )


async def _try_route(client: httpx.AsyncClient, route: Route, payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Return (response_json, error). Tries 1 + RETRIES times."""
    error: str | None = None
    for _ in range(1 + RETRIES):
        try:
            resp = await _call_route(client, route, payload)
        except httpx.HTTPError as exc:
            error = f"{type(exc).__name__}: {exc}"
            continue
        if resp.status_code < 400:
            try:
                return resp.json(), None
            except ValueError:
                error = "provider returned a non-JSON response"
                continue
        error = f"HTTP {resp.status_code}: {resp.text[:300]}"
        # 4xx other than 429 is a client error; retrying will not help.
        if 400 <= resp.status_code < 500 and resp.status_code != 429:
            break
    return None, error


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "routes": [
            {"name": r.name, "tier": r.tier, "cooldown": _in_cooldown(r.name)}
            for r in ROUTES
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except ValueError:
        return JSONResponse({"error": "request body must be JSON"}, status_code=400)

    errors: list[str] = []
    async with httpx.AsyncClient() as client:
        for route in ROUTES:
            if _in_cooldown(route.name):
                errors.append(f"{route.name}: skipped (cooldown)")
                continue
            key = os.getenv(route.api_key_env) if route.api_key_env else None
            if route.api_key_env and not key:
                errors.append(f"{route.name}: skipped ({route.api_key_env} is not set)")
                continue
            data, err = await _try_route(client, route, payload)
            if data is not None:
                return JSONResponse(data, headers={"X-Provider": route.name})
            _mark_cooled(route.name)
            errors.append(f"{route.name}: {err}")

    return JSONResponse(
        {"error": "all providers failed", "details": errors},
        status_code=502,
    )


if __name__ == "__main__":
    uvicorn.run(app, host=CONFIG.get("host", "127.0.0.1"), port=int(CONFIG.get("port", 8000)))

"""MEDVISION FastAPI application entrypoint.

uv run uvicorn backend.app.main:app --reload
"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.v1 import accounts, analyze, health, kg, reviews, studies
from backend.app.db import get_engine
from medvision.pipeline import get_models

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("medvision")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if os.getenv("MEDVISION_SECURE_COOKIES", "false").lower() == "true":
        if not os.getenv("MEDVISION_PUBLIC_ORIGIN", "").startswith("https://"):
            raise RuntimeError("Set MEDVISION_PUBLIC_ORIGIN to your HTTPS origin in production.")
    logger.info("Loading models (classifier, Grad-CAM, knowledge graph)...")
    get_models()  # warm the process-wide cache so the first request isn't slow
    get_engine()  # create the SQLite tables if they don't exist yet
    logger.info("MEDVISION backend ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="MEDVISION API",
    description="Knowledge-graph anchored vision-reasoning framework for explainable "
    "clinical diagnosis. Research prototype — not for clinical use.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def browser_security(request: Request, call_next):
    if request.method in {"POST", "PATCH", "PUT", "DELETE"}:
        if request.headers.get("X-Medvision-Request") != "1":
            return JSONResponse({"detail": "Request verification failed."}, status_code=403)
        origin = request.headers.get("origin")
        expected = os.getenv("MEDVISION_PUBLIC_ORIGIN", "").rstrip("/")
        allowed = (
            {expected}
            if expected
            else {
                "http://127.0.0.1:5173",
                "http://localhost:5173",
                "http://127.0.0.1:8000",
                "http://localhost:8000",
            }
        )
        if origin and origin.rstrip("/") not in allowed:
            return JSONResponse({"detail": "Untrusted request origin."}, status_code=403)
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
    return response


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api/v1")
app.include_router(accounts.router, prefix="/api/v1")
app.include_router(reviews.router, prefix="/api/v1")
app.include_router(analyze.router, prefix="/api/v1")
app.include_router(kg.router, prefix="/api/v1")

app.include_router(studies.router, prefix="/api/v1")

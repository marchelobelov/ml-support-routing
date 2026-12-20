"""FastAPI service for an explicitly selected local release."""

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import uuid4

import joblib
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, field_validator

from model import clean_text
from pipeline import digest, read_json

logger = logging.getLogger("uvicorn.error")


class PredictInput(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    text: str

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):
        return clean_text(value)


class Prediction(BaseModel):
    category: Literal["delivery", "payment", "return"]
    version: str
    request_id: str


@asynccontextmanager
async def lifespan(app):
    selected = Path(os.getenv("MODEL_PATH", ".state/releases/current"))
    if selected.is_file():
        selected = selected.parent / read_json(selected)["version"]
    release = read_json(selected / "manifest.json")
    model_path = selected / "model.joblib"
    if digest(model_path) != release["model_sha256"]:
        raise RuntimeError("Model artifact checksum mismatch")
    app.state.model = joblib.load(model_path)
    app.state.release = release
    yield


app = FastAPI(title="Support Routing", lifespan=lifespan)


@app.middleware("http")
async def request_log(request: Request, call_next):
    request_id = str(uuid4())
    request.state.request_id = request_id
    start = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        logger.info(json.dumps({
            "request_id": request_id,
            "route": request.scope["route"].path if request.scope.get("route") else "unmatched",
            "status": status,
            "version": request.app.state.release["version"],
            "latency_ms": round((perf_counter() - start) * 1000, 3),
            "category": getattr(request.state, "category", None),
            "input_length": getattr(request.state, "input_length", None),
        }))


@app.exception_handler(RequestValidationError)
async def invalid_input(request: Request, error: RequestValidationError):
    return JSONResponse(status_code=422, content={
        "error": 'Передайте поле "text" с непустой строкой длиной до 500 символов.',
        "request_id": request.state.request_id,
        "version": request.app.state.release["version"],
    })


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def version(request: Request):
    return request.app.state.release


@app.post("/predict", response_model=Prediction)
def predict(data: PredictInput, request: Request):
    request.state.input_length = len(data.text)
    category = str(request.app.state.model.predict([data.text])[0])
    request.state.category = category
    return Prediction(category=category, version=request.app.state.release["version"],
                      request_id=request.state.request_id)

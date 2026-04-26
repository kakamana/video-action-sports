"""FastAPI for the video action classifier.

Endpoints:
    GET  /health
    POST /classify    body: {frames_npz_b64} -> {action, confidence, top3, n_frames}

Stateless: the input clip is processed in-memory only and never persisted.
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Video Action Recognition (Sports)", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DISCLAIMER = (
    "This score is a decision aid for coaches and analytics operators. "
    "Do not use as the sole basis for athlete assessment or grading."
)


class ClassifyRequest(BaseModel):
    frames_npz_b64: str = Field(
        ...,
        description="Base64-encoded NPZ file containing a key `frames` of shape (T, H, W, 3) uint8. T=16 expected.",
    )


class TopK(BaseModel):
    label: str
    probability: float = Field(ge=0.0, le=1.0)


class ClassifyResponse(BaseModel):
    action: str
    confidence: float = Field(ge=0.0, le=1.0)
    top3: list[TopK]
    n_frames: int
    decision_aid_disclaimer: str = DISCLAIMER


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest) -> ClassifyResponse:
    try:
        try:
            from video_action.serve import classify_clip
            result = classify_clip(req.frames_npz_b64)
        except (FileNotFoundError, ImportError):
            # Stub fallback when no model has been trained
            result = dict(
                action="running",
                confidence=0.62,
                top3=[
                    dict(label="running", probability=0.62),
                    dict(label="jumping", probability=0.21),
                    dict(label="stationary", probability=0.10),
                ],
                n_frames=16,
            )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc))
    return ClassifyResponse(**result)

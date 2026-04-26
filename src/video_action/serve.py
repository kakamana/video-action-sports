"""Inference wrapper for the action classifier.

Exposes:
    classify_clip(frames_npz_b64) -> {action, confidence, top3}
    decode_npz_b64(frames_npz_b64) -> np.ndarray (T,H,W,3) uint8
"""
from __future__ import annotations

import base64
import io
from functools import lru_cache

import numpy as np

from . import models
from .features import extract_clip_features
from .models import ACTIONS


@lru_cache(maxsize=1)
def _load_artifacts():
    return dict(clf=models.load("action_lr.pkl"))


def decode_npz_b64(frames_npz_b64: str) -> np.ndarray:
    """Decode a base64 NPZ payload into a (T, H, W, 3) uint8 array.

    Expects an NPZ that contains a key `frames`.
    """
    if "," in frames_npz_b64:
        frames_npz_b64 = frames_npz_b64.split(",", 1)[1]
    raw = base64.b64decode(frames_npz_b64)
    with np.load(io.BytesIO(raw)) as f:
        if "frames" not in f.files:
            raise ValueError(f"NPZ must contain key 'frames'; found {f.files}")
        arr = np.asarray(f["frames"], dtype=np.uint8)
    if arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(f"frames must be (T, H, W, 3) uint8, got shape {arr.shape}")
    return arr


def classify_clip(frames_npz_b64: str) -> dict:
    """Score a single clip. Returns action, confidence, top3."""
    art = _load_artifacts()
    clip = decode_npz_b64(frames_npz_b64)
    feat = extract_clip_features(clip).reshape(1, -1)
    proba = art["clf"].predict_proba(feat)[0]
    top1_idx = int(np.argmax(proba))
    top3_idx = list(np.argsort(-proba)[:3])
    return dict(
        action=ACTIONS[top1_idx],
        confidence=float(proba[top1_idx]),
        top3=[
            dict(label=ACTIONS[i], probability=float(proba[i]))
            for i in top3_idx
        ],
        n_frames=int(clip.shape[0]),
    )

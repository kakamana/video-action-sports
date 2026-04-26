"""Smoke tests for the video-action API + synthetic generator."""
from __future__ import annotations

import base64
import io

import numpy as np
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def _dummy_npz_b64(t: int = 16, size: int = 64) -> str:
    arr = (np.random.RandomState(0).rand(t, size, size, 3) * 255).astype(np.uint8)
    buf = io.BytesIO()
    np.savez_compressed(buf, frames=arr)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_classify_stub():
    r = client.post("/classify", json={"frames_npz_b64": _dummy_npz_b64()})
    assert r.status_code == 200
    body = r.json()
    assert body["action"] in {"running", "spinning", "jumping", "kicking", "stationary"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert isinstance(body["top3"], list) and len(body["top3"]) == 3
    assert body["n_frames"] == 16
    assert "decision_aid_disclaimer" in body


def test_synthetic_generator_deterministic():
    from video_action.data import gen_running, gen_spinning, gen_jumping, gen_kicking, gen_stationary

    a = gen_running(np.random.default_rng(7))
    b = gen_running(np.random.default_rng(7))
    assert a.shape == (16, 64, 64, 3)
    assert (a == b).all(), "gen_running must be deterministic given the seed"
    for fn in (gen_spinning, gen_jumping, gen_kicking, gen_stationary):
        out = fn(np.random.default_rng(0))
        assert out.shape == (16, 64, 64, 3) and out.dtype == np.uint8

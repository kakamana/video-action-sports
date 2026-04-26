"""Synthetic video-clip generator for the action-recognition project.

Produces >= 5,000 short clips encoded as 16-frame stacks of 64x64 RGB images.
Each clip = a procedurally-generated motion pattern that encodes one of five
action labels.

Outputs:
    data/processed/clips/<id>.npz       - np.savez_compressed(frames=arr_(16,64,64,3) uint8)
    data/processed/manifest.csv         - clip_id, npz_path, action_label, seed

Run as:
    python -m video_action.data
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
PROCESSED = DATA_DIR / "processed"
CLIP_DIR = PROCESSED / "clips"

T = 16
H = W = 64
N_PER_CLASS = 1010  # 5 classes -> 5,050 clips total
ACTIONS = ("running", "spinning", "jumping", "kicking", "stationary")
BG = (240, 240, 240)
FG = (60, 100, 200)


@dataclass
class GenConfig:
    n_per_class: int = N_PER_CLASS
    img_size: int = H
    n_frames: int = T
    seed: int = 42


# ---------- Per-frame primitives ----------

def _blank() -> Image.Image:
    return Image.new("RGB", (W, H), BG)


def _draw_circle(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float = 8.0):
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=FG)


def _draw_triangle(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float = 10.0, theta: float = 0):
    pts = [
        (cx + r * np.cos(theta + 2 * np.pi * k / 3),
         cy + r * np.sin(theta + 2 * np.pi * k / 3))
        for k in range(3)
    ]
    draw.polygon(pts, fill=FG)


def _draw_square(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float = 8.0):
    draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=FG)


def _draw_stick(draw: ImageDraw.ImageDraw, cx: float, cy: float, length: float = 18.0,
                width: float = 4.0, theta: float = 0):
    """A thin rectangle pivoting around (cx, cy), at angle theta from vertical."""
    dx, dy = length * np.sin(theta), -length * np.cos(theta)
    # Build a polygon for a rotated thin rectangle from (cx,cy) to (cx+dx, cy+dy)
    perp = (-dy, dx)
    norm = np.hypot(*perp)
    px, py = (perp[0] / norm * width / 2, perp[1] / norm * width / 2)
    p1 = (cx + px, cy + py)
    p2 = (cx - px, cy - py)
    p3 = (cx + dx - px, cy + dy - py)
    p4 = (cx + dx + px, cy + dy + py)
    draw.polygon([p1, p2, p3, p4], fill=FG)


# ---------- Per-class clip generators ----------

def _add_noise(arr: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    if sigma <= 0:
        return arr
    return np.clip(arr.astype(np.int16) + rng.normal(0, sigma, arr.shape).astype(np.int16), 0, 255).astype(np.uint8)


def gen_running(rng: np.random.Generator, n_frames: int = T) -> np.ndarray:
    frames = []
    x_start = rng.uniform(8, 16)
    x_end = W - rng.uniform(8, 16)
    cy_base = H / 2 + rng.uniform(-4, 4)
    for t in range(n_frames):
        img = _blank()
        d = ImageDraw.Draw(img)
        a = t / max(n_frames - 1, 1)
        cx = x_start + a * (x_end - x_start)
        cy = cy_base + 2.0 * np.sin(2 * np.pi * a * 2)  # bob
        _draw_circle(d, cx, cy)
        frames.append(np.asarray(img, dtype=np.uint8))
    return _add_noise(np.stack(frames), 3, rng)


def gen_spinning(rng: np.random.Generator, n_frames: int = T) -> np.ndarray:
    frames = []
    cx = W / 2 + rng.uniform(-3, 3)
    cy = H / 2 + rng.uniform(-3, 3)
    theta0 = rng.uniform(0, 2 * np.pi)
    for t in range(n_frames):
        img = _blank()
        d = ImageDraw.Draw(img)
        theta = theta0 + 2 * np.pi * (t / max(n_frames - 1, 1))
        _draw_triangle(d, cx, cy, r=10.0, theta=theta)
        frames.append(np.asarray(img, dtype=np.uint8))
    return _add_noise(np.stack(frames), 3, rng)


def gen_jumping(rng: np.random.Generator, n_frames: int = T) -> np.ndarray:
    frames = []
    cx = W / 2 + rng.uniform(-3, 3)
    base = H - 14 - rng.uniform(0, 4)
    peak = 14 + rng.uniform(0, 4)
    for t in range(n_frames):
        img = _blank()
        d = ImageDraw.Draw(img)
        a = t / max(n_frames - 1, 1)
        # parabolic arc up-and-down
        arc = 4 * a * (1 - a)
        cy = base - (base - peak) * arc
        _draw_square(d, cx, cy)
        frames.append(np.asarray(img, dtype=np.uint8))
    return _add_noise(np.stack(frames), 3, rng)


def gen_kicking(rng: np.random.Generator, n_frames: int = T) -> np.ndarray:
    frames = []
    cx = W / 2 + rng.uniform(-3, 3)
    cy = H * 0.7 + rng.uniform(-3, 3)
    theta0 = -np.pi / 2 + rng.uniform(-0.3, 0.3)
    theta1 = +np.pi / 6 + rng.uniform(-0.3, 0.3)
    for t in range(n_frames):
        img = _blank()
        d = ImageDraw.Draw(img)
        a = t / max(n_frames - 1, 1)
        # rapid swing: sinusoidal interp so the speed peaks mid-clip
        s = 0.5 * (1 - np.cos(np.pi * a))
        theta = theta0 + (theta1 - theta0) * s
        _draw_stick(d, cx, cy, length=18.0, width=5.0, theta=theta)
        frames.append(np.asarray(img, dtype=np.uint8))
    return _add_noise(np.stack(frames), 3, rng)


def gen_stationary(rng: np.random.Generator, n_frames: int = T) -> np.ndarray:
    frames = []
    cx = W / 2 + rng.uniform(-2, 2)
    cy = H / 2 + rng.uniform(-2, 2)
    shape = rng.integers(0, 4)
    for t in range(n_frames):
        img = _blank()
        d = ImageDraw.Draw(img)
        # imperceptible jitter
        jx, jy = rng.normal(0, 0.4), rng.normal(0, 0.4)
        if shape == 0:
            _draw_circle(d, cx + jx, cy + jy)
        elif shape == 1:
            _draw_triangle(d, cx + jx, cy + jy, theta=0)
        elif shape == 2:
            _draw_square(d, cx + jx, cy + jy)
        else:
            _draw_stick(d, cx + jx, cy + jy, theta=-np.pi / 2)
        frames.append(np.asarray(img, dtype=np.uint8))
    return _add_noise(np.stack(frames), 3, rng)


GEN_FUNCS = {
    "running": gen_running,
    "spinning": gen_spinning,
    "jumping": gen_jumping,
    "kicking": gen_kicking,
    "stationary": gen_stationary,
}


# ---------- Top-level ----------

def generate_synthetic_dataset(cfg: GenConfig | None = None) -> pd.DataFrame:
    cfg = cfg or GenConfig()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    CLIP_DIR.mkdir(parents=True, exist_ok=True)

    master = np.random.default_rng(cfg.seed)
    rows = []
    cid = 0
    for action in ACTIONS:
        gen = GEN_FUNCS[action]
        for _ in range(cfg.n_per_class):
            seed_i = int(master.integers(0, 2**31 - 1))
            rng = np.random.default_rng(seed_i)
            arr = gen(rng, n_frames=cfg.n_frames)
            assert arr.shape == (cfg.n_frames, cfg.img_size, cfg.img_size, 3)
            cid_str = f"{action}_{cid:05d}"
            rel = f"clips/{cid_str}.npz"
            np.savez_compressed(PROCESSED / rel, frames=arr)
            rows.append(dict(
                clip_id=cid_str, npz_path=rel,
                action_label=action, seed=seed_i,
            ))
            cid += 1
    manifest = pd.DataFrame(rows)
    manifest.to_csv(PROCESSED / "manifest.csv", index=False)
    return manifest


def load_manifest() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "manifest.csv")


def load_clip(rel_path: str) -> np.ndarray:
    """Load a clip referenced by manifest.npz_path. Returns uint8 (T, H, W, 3)."""
    with np.load(PROCESSED / rel_path) as f:
        return np.asarray(f["frames"], dtype=np.uint8)


if __name__ == "__main__":
    manifest = generate_synthetic_dataset()
    print(f"wrote {len(manifest):,} synthetic clips -> {PROCESSED}/clips/")
    print(f"manifest -> {PROCESSED}/manifest.csv")
    print(manifest.groupby('action_label').size().to_string())

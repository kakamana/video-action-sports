"""Feature extraction for the video-action fallback model.

Per-frame HOG -> temporal mean+std pooling + cheap motion-signature scalars.
Pure-CPU; built on numpy + skimage.

Exposed:
    extract_clip_features(clip_uint8) -> 1D np.ndarray
    build_feature_matrix(manifest, loader) -> X, y
    HOG_PARAMS dict
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from skimage.color import rgb2gray
from skimage.feature import hog

HOG_PARAMS = dict(
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    feature_vector=True,
)


# ---------- Per-frame primitives ----------

def hog_frame(frame_uint8: np.ndarray) -> np.ndarray:
    gray = rgb2gray(frame_uint8.astype(np.float32) / 255.0)
    return hog(gray, **HOG_PARAMS).astype(np.float32)


def foreground_centroid(frame_uint8: np.ndarray, bg: float = 0.92) -> tuple[float, float]:
    gray = frame_uint8.mean(axis=-1) / 255.0
    mask = gray < bg
    if mask.sum() < 3:
        return float(frame_uint8.shape[1] / 2), float(frame_uint8.shape[0] / 2)
    ys, xs = np.where(mask)
    return float(xs.mean()), float(ys.mean())


# ---------- Clip-level pooling ----------

def temporal_pool(per_frame: np.ndarray) -> np.ndarray:
    """Concatenate temporal mean + std along axis 0."""
    return np.concatenate([per_frame.mean(axis=0), per_frame.std(axis=0)]).astype(np.float32)


def motion_signature(clip_uint8: np.ndarray) -> np.ndarray:
    """Cheap motion scalars: trajectory length, dominant-direction angle, rotational variance, frame-diff energy."""
    T_, H_, W_, _ = clip_uint8.shape
    centroids = np.array([foreground_centroid(clip_uint8[t]) for t in range(T_)])
    diffs = np.diff(centroids, axis=0)
    traj_len = float(np.sqrt((diffs ** 2).sum(axis=1)).sum())

    if len(centroids) >= 2 and centroids.std(axis=0).sum() > 1e-3:
        cov = np.cov(centroids.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        top = eigvecs[:, -1]
        dom_angle = float(np.arctan2(top[1], top[0]))
    else:
        dom_angle = 0.0

    cx = centroids[:, 0].mean(); cy = centroids[:, 1].mean()
    angles = np.arctan2(centroids[:, 1] - cy, centroids[:, 0] - cx)
    angles_unwrapped = np.unwrap(angles)
    rot_var = float(np.var(np.diff(angles_unwrapped))) if len(angles_unwrapped) > 1 else 0.0

    fd = clip_uint8.astype(np.float32) / 255.0
    fd_energy = float(((fd[1:] - fd[:-1]) ** 2).sum(axis=(1, 2, 3)).mean())

    return np.array([traj_len, dom_angle, rot_var, fd_energy], dtype=np.float32)


def extract_clip_features(clip_uint8: np.ndarray) -> np.ndarray:
    """Per-frame HOG -> temporal mean+std + motion-signature scalars."""
    per_frame = np.stack([hog_frame(clip_uint8[t]) for t in range(clip_uint8.shape[0])])
    pooled = temporal_pool(per_frame)
    motion = motion_signature(clip_uint8)
    return np.concatenate([pooled, motion]).astype(np.float32)


def feature_dim(img_size: int = 64, n_frames: int = 16) -> int:
    """Cheap probe of the feature-vector length."""
    probe = np.zeros((n_frames, img_size, img_size, 3), dtype=np.uint8) + 200
    return int(extract_clip_features(probe).shape[0])


def build_feature_matrix(
    manifest: pd.DataFrame,
    loader: Callable[[str], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply `extract_clip_features` to every row in `manifest`. Returns (X, y_label_idx)."""
    label_to_idx = {a: i for i, a in enumerate(["running", "spinning", "jumping", "kicking", "stationary"])}
    feats, labels = [], []
    for _, row in manifest.iterrows():
        clip = loader(row["npz_path"])
        feats.append(extract_clip_features(clip))
        labels.append(label_to_idx[row["action_label"]])
    return np.stack(feats), np.array(labels, dtype=np.int32)

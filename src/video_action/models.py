"""Train + save the HOG + temporal-pooling + LR action classifier.

Run as:
    python -m video_action.models
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import generate_synthetic_dataset, load_clip, load_manifest
from .features import build_feature_matrix

ACTIONS = ("running", "spinning", "jumping", "kicking", "stationary")

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def train_action_classifier(X: np.ndarray, y: np.ndarray, seed: int = 42) -> Pipeline:
    """Calibrated multinomial logistic regression."""
    pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=False)),
            ("lr", CalibratedClassifierCV(
                estimator=LogisticRegression(
                    C=1.0,
                    max_iter=3000,
                    solver="lbfgs",
                    multi_class="multinomial",
                    class_weight="balanced",
                    random_state=seed,
                ),
                method="isotonic",
                cv=3,
            )),
        ]
    )
    pipe.fit(X, y)
    return pipe


def evaluate_classifier(model: Pipeline, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    proba = model.predict_proba(X_test)
    pred = proba.argmax(axis=1)
    return dict(
        top1=float(accuracy_score(y_test, pred)),
        macro_f1=float(f1_score(y_test, pred, average="macro")),
        top3=float(top_k_accuracy_score(y_test, proba, k=3, labels=list(range(len(ACTIONS))))),
        n=int(len(y_test)),
    )


def save(obj, name: str) -> Path:
    path = MODEL_DIR / name
    joblib.dump(obj, path)
    return path


def load(name: str):
    return joblib.load(MODEL_DIR / name)


def train_full_pipeline(seed: int = 42) -> dict:
    """End-to-end: ensure data exists, build features, train classifier, save."""
    try:
        manifest = load_manifest()
    except FileNotFoundError:
        manifest = generate_synthetic_dataset()

    X, y = build_feature_matrix(manifest, load_clip)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)
    clf = train_action_classifier(Xtr, ytr, seed=seed)
    metrics = evaluate_classifier(clf, Xte, yte)

    save(clf, "action_lr.pkl")
    return dict(test=metrics, model_dir=str(MODEL_DIR))


def train_production_pipeline():
    """Stub for the production track (SlowFast + VideoMAE + pose / object fusion)."""
    raise NotImplementedError(
        "Production track (SlowFast + VideoMAE + pose-fusion) is documented in "
        "docs/03_methodology.md but not implemented in this repo. Use "
        "train_full_pipeline() for the Dataiku-friendly notebook fallback."
    )


if __name__ == "__main__":
    out = train_full_pipeline()
    print("trained HOG + temporal-pooling + LR action classifier")
    for k, v in out.items():
        print(f"  {k}: {v}")

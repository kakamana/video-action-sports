# Video Action Recognition — Sports

> **Classify a short sports clip into one of five action labels — running, spinning, jumping, kicking, stationary — without a GPU.** A per-frame HOG + temporal mean+std pooling + sklearn LR fallback (notebook track) and a SlowFast / VideoMAE + pose-fusion production track (documented), with FastAPI scoring and a Next.js clip-upload UI.

![Python](https://img.shields.io/badge/python-3.11-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688) ![Next.js](https://img.shields.io/badge/Next.js-14-black) ![Made in Dubai](https://img.shields.io/badge/made%20in-Dubai-c39b6c)

## Why this project
- Action recognition is the workhorse for sports analytics, gym-form coaching, safety-camera monitoring, and any pipeline that needs to summarise *what is happening* in a short clip.
- The **production track** uses SlowFast + VideoMAE temporal-transformer features, fused with per-frame pose-estimator + object-detector outputs.
- The **notebook track** is a Dataiku-friendly fallback: per-frame HOG → temporal mean+std pooling across the 16-frame stack → sklearn logistic regression. CPU-only, end-to-end runnable in DSS.

## Table of contents
- [Business Requirements](./docs/01_business_requirements.md)
- [Feasibility Study](./docs/02_feasibility_study.md)
- [Methodology — HOG + temporal pooling + sklearn (notebook) · SlowFast + VideoMAE + pose fusion (production)](./docs/03_methodology.md)
- [Evaluation Plan](./docs/04_evaluation.md)
- [Data card](./data/data_card.md) · [Data sources](./data/data_sources.md)
- [Notebooks](./notebooks/) · [Source](./src/video_action/) · [API](./api/main.py) · [UI](./ui/app/page.tsx)
- [CLAUDE.md](./CLAUDE.md) — paste prompt to resume in this folder

## Headline results (target)

| Metric | Single-frame baseline | Notebook fallback (HOG+temporal+LR) | Production target (SlowFast + pose) |
|---|---|---|---|
| Top-1 accuracy (5-class) | 0.32 | **0.78** | 0.92 |
| Macro F1 | 0.28 | **0.76** | 0.91 |
| Top-3 accuracy | 0.62 | **0.96** | 0.99 |
| Per-clip latency (CPU) | ~30 ms | ~120 ms | ~300 ms (CPU)/40 ms (GPU) |

## Quickstart

```bash
pip install -e ".[dev]"
python -m video_action.data        # generate >= 5,000 synthetic 16-frame clips (NPZ) + manifest
python -m video_action.models      # fit HOG + temporal-pooling + LR fallback
jupyter lab notebooks/             # 01_eda -> 02_features -> 03_model -> 04_eval
uvicorn api.main:app --reload
cd ui && npm install && npm run dev
```

## Stack
Python · NumPy · Pillow · scikit-image · scikit-learn · scipy · matplotlib · seaborn · joblib · FastAPI · Pydantic v2 · Next.js 14 · Tailwind · TanStack Query

## Author
Asad — MADS @ University of Michigan · Dubai HR

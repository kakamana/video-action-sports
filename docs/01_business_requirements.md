# Business Requirements — Video Action Recognition (Sports)

## 1. Problem Statement
A coach uploads a 1–2 second clip of an athlete to a self-service portal and wants an automated label: *running, spinning, jumping, kicking, or stationary*. The clip might come from a phone camera, a gym CCTV, or a drone. We need a classifier that returns `{action, confidence, top3}` in under 500 ms on commodity CPU, with the option to swap in a GPU-backed SlowFast / VideoMAE production model where available.

## 2. Stakeholders
| Role | Interest | Success criterion |
|------|----------|-------------------|
| Coach / trainer | Quick clip-tagging for training logs | Top-1 accuracy ≥ 0.78 (notebook), 0.92 (production) |
| Athletics analyst | Action-frequency dashboards | Reliable confidence calibration; top-3 ≥ 0.96 |
| Engineering | Cheap deploy | CPU-only fallback for dev/CI; GPU only for production model |
| Privacy / DPO | Athlete data minimisation | Clip frames are processed in-memory only |

## 3. Business Objectives
1. Classify a 16-frame stack into one of five action labels with **top-1 accuracy ≥ 0.78** (notebook fallback) / **≥ 0.92** (production).
2. Return **top-3** alternative labels with calibrated probabilities for ambiguous clips.
3. **Per-clip latency p95 ≤ 200 ms** on a single CPU core (notebook fallback).
4. The pipeline must run end-to-end in Dataiku DSS without GPU.

## 4. KPIs
| KPI | Definition | Target | Baseline (single-frame) |
|-----|-----------|--------|-------------------------|
| Top-1 accuracy | argmax over 5 classes | ≥ 0.78 (notebook), ≥ 0.92 (production) | 0.32 |
| Macro F1 | per-class F1 averaged equally | ≥ 0.76 | 0.28 |
| Top-3 accuracy | true label in top-3 of softmax | ≥ 0.96 | 0.62 |
| ECE | Expected Calibration Error | ≤ 0.10 | – |
| Latency p95 (CPU) | per-clip scoring | ≤ 200 ms (notebook) | – |

## 5. Scope
**In scope:** classification of fixed-length 16-frame stacks (compact NPZ format) into the five-class action vocabulary. Both single-clip and small-batch endpoints.
**Out of scope:** temporal localisation (start-time / end-time of an action); multi-person tracking; live-stream sliding-window inference; any human-attribute attribute extraction (age, gender, etc.).

## 6. Constraints & Assumptions
- **Privacy:** the API never persists frames or NPZ payloads.
- **Compute:** CPU-only for the fallback, single container, no GPU.
- **Format:** the API accepts a base64-encoded NPZ file containing a single key `frames` of shape `(T=16, 64, 64, 3)` dtype `uint8`.

## 7. Risks
| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Domain shift (gym vs outdoor vs drone footage) | High | High | Production track adds pose-fusion which is camera-invariant |
| Class imbalance in real data | High | Medium | Macro F1 reported alongside accuracy; class-balanced LR weighting |
| Mis-cropped clip (athlete out of frame) | Medium | Medium | Confidence threshold; OOD flag |
| Adversarial clip (e.g. spinning camera vs spinning athlete) | Medium | Low | Documented limitation |

## 8. Timeline
- **Week 1** — synthetic clip generator + manifest + EDA
- **Week 2** — per-frame HOG + temporal pooling + sklearn LR fallback baseline
- **Week 3** — calibration + per-class metrics + temporal-window robustness
- **Week 4** — API + UI + model card; production-track methodology written

# Model Card — Video Action Recognition (Sports)

## Intended use
Classify a fixed-length 16-frame clip into one of `running, spinning, jumping, kicking, stationary` for athletics analytics, training-log enrichment, and small-batch UI demos. **Decision-aid only** — never an automatic basis for athlete assessment or grading.

## Training data
- **Notebook fallback (this repo):** ≥ 5,000 procedurally-generated 16-frame 64×64 NPZ clips. See `data/data_card.md`.
- **Production (documented, not shipped):** Kinetics-400 / Kinetics-700 / UCF101 per their respective EULAs.

## Model family
- Notebook: per-frame HOG (9 orientations, 8×8 cells) → temporal mean+std pooling → motion-signature scalars → calibrated multinomial LR.
- Production: SlowFast (or VideoMAE) backbone + per-frame MediaPipe Pose keypoints + per-frame YOLO object detections, late-fused into the action softmax head.

## Metrics (held-out, to be filled)
| Metric | Target (notebook) | Target (production) |
|--------|-------------------|---------------------|
| Top-1 accuracy | ≥ 0.78 | ≥ 0.92 |
| Macro F1 | ≥ 0.76 | ≥ 0.91 |
| Top-3 accuracy | ≥ 0.96 | ≥ 0.99 |
| ECE | ≤ 0.10 | ≤ 0.05 |
| Latency p95 (CPU) | ≤ 200 ms | n/a |

## Limitations
- The notebook fallback is trained on a synthetic abstraction; cross-dataset generalisation requires the production stack on a real action corpus.
- 5-class taxonomy is much smaller than Kinetics-400; production requires re-training the classifier head.
- The fallback ignores camera motion entirely (it cannot tell a spinning camera from a spinning subject).

## Ethical considerations
- API never persists frames or NPZ payloads (stateless `/classify`).
- Confidence and disclaimer returned on every response.
- Production deployment must verify training-set licensing before going live.

## Retraining
- Notebook fallback: retrains in minutes; refit when synthetic generator changes.
- Production: refits per quarter or on labelled-data growth > 25%.

## Ownership
- On-call DS: Asad
- Runbook: `mlops/runbook.md`

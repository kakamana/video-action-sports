# Evaluation Plan — Video Action Recognition (Sports)

## 1. Held-out test set
- 20% stratified holdout (stratified on `action_label`) is fixed via `random_state=42`.
- The HOG temporal-pooling features are computed on train and test independently.

## 2. Primary scorecard

| Metric | Definition | Target (notebook) | Target (production) |
|--------|-----------|-------------------|---------------------|
| Top-1 accuracy | argmax over 5 classes | ≥ 0.78 | ≥ 0.92 |
| Macro F1 | per-class F1 averaged equally | ≥ 0.76 | ≥ 0.91 |
| Top-3 accuracy | true label in top-3 of softmax | ≥ 0.96 | ≥ 0.99 |
| ECE | Expected Calibration Error | ≤ 0.10 | ≤ 0.05 |
| Latency p95 (CPU) | per-clip scoring | ≤ 200 ms | n/a |

## 3. Calibration
- Reliability diagram per class.
- ECE computed with 10 quantile bins.
- Brier score (multi-class extension).

## 4. Per-class metrics
- Precision / recall / F1 per class.
- 5×5 confusion matrix.
- Top-3 confusion (which two non-true labels appear most often).

## 5. Robustness
- **Frame-rate sub-sample** — drop every other frame (T=16 → T=8) and re-pool; measure accuracy decay.
- **Noise injection** — add Gaussian noise σ ∈ {0.02, 0.05, 0.10}; measure accuracy decay.
- **Temporal shift** — shift frame indices by ±2; measure accuracy.

## 6. Slice analysis
- By `action_label` (per-class accuracy + per-class confidence).
- By clip-difficulty proxy (clips whose centroid-trajectory length is in the bottom 25% — these are the hardest stationary-vs-jumping cases).

## 7. Error analysis
- Confusion matrix at default threshold.
- Five worst false predictions per class — what feature was dominant?

## 8. Final summary
- Bar chart: per-class F1 (notebook fallback).
- Bar chart: ablation of motion-signature features (with vs without).
- One paragraph honest-narrative on production-track gap.

## 9. Deployment readiness checklist
- [ ] Top-1 accuracy ≥ 0.78 on held-out test (notebook fallback)
- [ ] Macro F1 ≥ 0.76
- [ ] Top-3 accuracy ≥ 0.96
- [ ] ECE ≤ 0.10
- [ ] /classify API returns action + confidence + top3 + decision-aid disclaimer
- [ ] UI clip-upload + frame-timeline + verdict
- [ ] No frame persistence in API (verified by integration test)

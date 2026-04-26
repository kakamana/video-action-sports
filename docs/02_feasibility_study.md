# Feasibility Study — Video Action Recognition (Sports)

## 1. Data feasibility

### Public benchmarks (production-track validation)
- **Kinetics-400 / Kinetics-700** — 300k+ labelled clips. https://github.com/cvdfoundation/kinetics-dataset
- **UCF101** — 101 action classes, 13k clips. https://www.crcv.ucf.edu/data/UCF101.php
- **Sports-1M** — 1M YouTube clips, 487 sports classes. https://cs.stanford.edu/people/karpathy/deepvideo/
- **HMDB51** — 51 actions, 6k clips.

### Synthetic primary (this repo, notebook track)
- `src/video_action/data.py::generate_synthetic_dataset` produces ≥ 5,000 16-frame stacks of 64×64 RGB encoded as compact NPZ files (`np.savez_compressed`).
- Each clip = one of five motion patterns:
  - **running** — a circle translating left→right with small vertical bob.
  - **spinning** — a triangle rotating around its centre.
  - **jumping** — a square arc-bobbing up and down (sinusoidal y, no x).
  - **kicking** — a stick (rectangle) pivoting around one end (rapid swing).
  - **stationary** — a shape with imperceptible jitter (negative class).
- Manifest CSV: `clip_id, npz_path, action_label, seed`.
- Reproducible via `seed=42`.

This synthetic protocol gives a clear ground-truth motion signature per class so the per-frame HOG + temporal-pooling pipeline can be benchmarked end-to-end without a GPU or video corpus.

## 2. Technical feasibility

### Notebook fallback (Dataiku-friendly, CPU only)
- **Per-frame features:** HOG (skimage.feature.hog) on each of the 16 frames.
- **Temporal pooling:** mean and std of HOG vectors across the 16 frames → final feature vector of length 2 × HOG-dim.
- **Optional motion-signature features:** centroid trajectory length, dominant-direction angle, rotational variance — cheap derivatives of frame-difference statistics.
- **Classifier:** scikit-learn `LogisticRegression` (multinomial, calibrated by isotonic CV).

### Production track (documented, requires GPU)
- **SlowFast** (Feichtenhofer et al. 2019) — two-pathway 3D CNN.
- **VideoMAE** (Tong et al. 2022) — masked-autoencoder ViT pre-training.
- **Pose / object fusion** — per-frame pose-estimator (MediaPipe Pose / OpenPose) and object-detector outputs concatenated as per-clip features and late-fused.

### Compute
| Track | Training | Inference per clip |
|-------|----------|--------------------|
| Notebook fallback (HOG + LR) | ~2 minutes single CPU | ~120 ms CPU |
| Production (SlowFast / VideoMAE) | hours on GPU | ~40 ms GPU / ~300 ms CPU |

## 3. Economic feasibility
| Line item | Monthly cost |
|-----------|--------------|
| 1× small CPU container | ~$8 |
| Storage (model artifacts) | ~$1 |
| GPU (production inference, optional) | ~$80–250 |
| **Total (CPU-only)** | **~$9 / mo** |

## 4. Operational feasibility
- **Refresh cadence:** the fallback retrains in minutes; production model refits per quarter or on labelled-data growth > 25%.
- **Monitoring:** confidence-distribution drift; per-class F1 trend; OOD flag rate.

## 5. Ethical / legal feasibility
- **Privacy:** the API never persists frames or NPZ payloads (stateless `/classify`).
- **Bias:** in production we'd report per-camera-source and per-athlete-attribute slice metrics. The synthetic notebook track has no demographic dimension by construction.
- **Licensing:** real benchmarks (Kinetics, UCF101) have research-only licences; the synthetic data here is MIT.

## 6. Recommendation
**Go.** The synthetic protocol gives a clean five-class benchmark for the CPU-only HOG + temporal-pooling fallback; the production stack is well-known (SlowFast / VideoMAE are the industry-standard backbones) and the privacy posture is conservative.

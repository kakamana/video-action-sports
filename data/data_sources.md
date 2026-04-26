# Data Sources — Video Action Recognition (Sports)

## Synthetic primary

| # | Source | Description | License |
|---|--------|-------------|---------|
| 1 | `src/video_action/data.py` | ≥ 5,000 procedurally-generated 16-frame 64×64 NPZ clips with 5-class motion-pattern label | MIT (this repo) |

## Public benchmarks (for production-track validation)

| Source | URL | Use | License |
|--------|-----|-----|---------|
| Kinetics-400 / 700 | https://github.com/cvdfoundation/kinetics-dataset | Cross-dataset eval, SlowFast/VideoMAE training | Research |
| UCF101 | https://www.crcv.ucf.edu/data/UCF101.php | 101-class fine-grained action eval | Research |
| Sports-1M | https://cs.stanford.edu/people/karpathy/deepvideo/ | Sports-specific large-scale eval | Research |
| HMDB51 | https://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/ | 51-class small-clip eval | Research |

## Production-stack references

| Source | URL | Use |
|--------|-----|-----|
| SlowFast (Facebook) | https://github.com/facebookresearch/SlowFast | Production backbone |
| VideoMAE | https://github.com/MCG-NJU/VideoMAE | Production backbone |
| MediaPipe Pose | https://developers.google.com/mediapipe/solutions/vision/pose_landmarker | Per-frame pose keypoints |
| YOLO (Ultralytics) | https://github.com/ultralytics/ultralytics | Per-frame object detection |

## How to reproduce locally

```bash
# Notebook track (Dataiku-friendly, no external download)
python -m video_action.data

# Production track (separate, requires GPU + dataset EULA acceptance)
# See docs/03_methodology.md §5 for the SlowFast / VideoMAE / pose-fusion sketch.
```

## Attribution
If you publish results using this pipeline, cite:
- The relevant public benchmark you evaluated on (Kinetics / UCF101 / Sports-1M).
- Feichtenhofer et al. (2019) for SlowFast and Tong et al. (2022) for VideoMAE.

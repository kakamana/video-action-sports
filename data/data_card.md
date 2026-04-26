# Data Card — Video Action Recognition (Sports)

## Dataset composition

| Layer | Source | Volume | Purpose |
|-------|--------|--------|---------|
| Synthetic primary | `src/video_action/data.py::generate_synthetic_dataset` | ≥ 5,000 16-frame NPZ clips (64×64×3) | Reproducible Dataiku-friendly notebook track |
| Public benchmark (production validation) | Kinetics, UCF101, Sports-1M | varies | Cross-dataset generalisation |

## Synthetic generator — class motion rules

| `action_label` | Motion |
|----------------|--------|
| `running` | a circle translates left → right with small vertical bob; sinusoidal x + small sin(2y) |
| `spinning` | a triangle rotates around its centre over the 16-frame window |
| `jumping` | a square moves up then down in a parabolic arc, no x motion |
| `kicking` | a stick (thin rectangle) pivots around one end, rapid sweep |
| `stationary` | a shape sits still with imperceptible (~1px) jitter |

Approximate class mix: ~20% per class (uniform).

## NPZ payload schema

Each clip is saved as `np.savez_compressed(path, frames=arr)` where `arr.shape == (16, 64, 64, 3)` and `arr.dtype == np.uint8`.

## Manifest schema

| Column | Type | Description |
|--------|------|-------------|
| `clip_id` | string | unique identifier |
| `npz_path` | string | relative path under `data/processed/clips/` |
| `action_label` | string | one of `running, spinning, jumping, kicking, stationary` |
| `seed` | int | per-clip RNG seed |

## Known biases / limitations
- The synthetic generator is **not photographic** — it is a clean abstraction with a known motion-pattern rule per class. Excellent for didactic demonstration of the temporal-pooling pipeline; not a substitute for benchmarking on Kinetics or UCF101.
- The generator does not include lighting variation, camera motion, or background clutter — those are the gaps the production track addresses.

## PII
**None.** No people, no faces, no real video.

## Splits
- Train 60% · val 20% · test 20%
- Stratified on `action_label`.

## Reproducing
```bash
python -m video_action.data
```
Deterministic at `seed=42`. Output: `data/processed/clips/*.npz` + `data/processed/manifest.csv`.

## Licensing
- Synthetic data — MIT (this repo).
- Public benchmarks (Kinetics / UCF101 / Sports-1M / HMDB51) cited above are subject to their respective EULAs and are NOT shipped here.

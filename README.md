# DCRM Route Memory and SimWAM Evaluation

This repository contains the layered route-memory construction and injection
pipeline on top of a frozen SimWAM model and the NAVSIM dataset utilities:

- layered route memory built from repeated training traversals, with causal
  retrieval of geometry/motion and visual prototypes;
- video-side spectral memory injection with a learned uncertainty-aware adapter;
- action-side geometry-memory priors evaluated with the official NAVSIM PDMS
  scorer;
- 3D-consensus multi-visit memory fusion using frozen VGGT reconstructions.

## Repository layout

```text
dcrm/                      # installable package
  paths.py                 # every path, env-overridable
  data/                    # NAVSIM dataset interface (official SceneLoader)
  eval/                    # ADE / FDE, video metrics and PDM scoring pool
  experiments/             # config and result-provenance helpers
  host/                    # frozen SimWAM host wrapper
  memory/                  # route-memory build, retrieval, encoding and structure
  memory3d/                # VGGT reconstruction, 3D consensus and multi-visit fusion
  injection/               # video spectral adapter, rollout and action-memory prior
data/                      # dataset downloader (ops script, not imported)
scripts/                   # runnable entry points
configs/                   # YAML presets
tests/                     # unit tests
outputs/                   # local artifacts, git-ignored
```

## Paths

All scripts resolve paths through `dcrm/paths.py`; paths can be overridden with
environment variables so the same code runs on the lab AMAX server, another
machine, or a local checkout.

| Variable | Default | Purpose |
|:--|:--|:--|
| `NAVSIM_DATA_ROOT` | `/opt/data/private/navsim_workspace/dataset` | NAVSIM data root |
| `NAVSIM_V2_DATA_ROOT` | same as `NAVSIM_DATA_ROOT` | second NAVSIM dataset layout / navhard |
| `NAVSIM_METRIC_CACHE` | `<data parent>/metric_cache` | PDM metric cache |
| `NAVSIM_V2_METRIC_CACHE` | `<second data parent>/metric_cache` | second-layout metric cache |
| `SIMWAM_CACHE_ROOT` | `<data parent>/rfwm_cache` | SimWAM assets and checkpoints |
| `SIMWAM_CHECKPOINT` | `<cache>/simwam_ckpt/SimWAM.pt` | frozen SimWAM checkpoint |
| `SIMWAM_ASSETS` | `<cache>/simwam_assets` | model assets and cached text embeddings |
| `VGGT_ROOT` | `<repo>/third_party/VGGT` | VGGT source checkout |
| `VGGT_CHECKPOINT` | `<cache>/vggt_ckpt/model.pt` | frozen VGGT checkpoint |
| `EXPERIMENT_OUTPUTS_ROOT` | `<repo>/outputs` | indexes and experiment outputs |
| `EXPERIMENT_PROJECT_ROOT` | repo root | code root |

On the AMAX server both code and data live under `/opt/data/private`:

```bash
export NAVSIM_DATA_ROOT=/opt/data/private/navsim_workspace/dataset
export SIMWAM_CACHE_ROOT=/opt/data/private/navsim_workspace/rfwm_cache
```

## Artifacts policy

- `outputs/` is git-ignored; indexes and evaluation outputs belong there or on
  the data disk, not in the repository.
- Canonical output locations:
  - base memory banks: `outputs/memory/trainval` (multi-visit trainval build) and
    `outputs/memory/trainval_layered` (single/multi-visit build with
    `min_visits_per_segment=1`)
  - multi-visit static-scene SSM memory bank: `outputs/memory/trainval_3d_ssm_active`
  - unified single/multi-visit 3D SSM memory bank:
    `outputs/memory/trainval_3d_ssm_unified`
  - video evaluation (base / SSM): `outputs/evaluation/navtest_video_3d_ssm_active_base`
    and `outputs/evaluation/navtest_video_3d_ssm_active`
  - action evaluation: `outputs/evaluation/navtest_action` (multi-visit SSM memory,
    validated recipe) and `outputs/evaluation/navtest_action_unified` (unified 3D
    memory)
  - baseline reference rows: `outputs/baseline/navtest_video/rows.jsonl` and
    `outputs/baseline/navtest_action/rows.jsonl`
- Smoke / validation runs write to `/tmp/<name>/` on the server and are deleted
  once the numbers are read.

## Reproducibility

- Result files written through `dcrm.experiments.provenance.save_json` carry a
  `meta` block with the git commit (and dirty flag), python/torch/CUDA versions,
  the full config and the split size.
- `dcrm.experiments.config` merges a YAML preset into an argparse parser, so a
  script can accept `--config path/to/preset.yaml` and explicit CLI flags still
  override YAML values.

## Dataset preparation

The downloader supports a ModelScope mirror:

```bash
python data/download_navsim.py --split trainval navtrain test navhard_two_stage maps \
  --source modelscope --cameras cam_f0 --extract-jobs 16 --keep-downloads
```

`--cameras cam_f0` keeps only the front camera (about 8x less extracted data);
`maps` is mandatory because the devkit builds a map API for every scene. Use
`--list` to inspect the archive plan before downloading.

Build a per-frame index for a split:

```bash
python scripts/build_clip_index.py --split trainval
```

The dataset layer supports the two official NAVSIM devkit layouts (`navsim` and
`navsim_v2`); pass the matching `--version` to `build_clip_index.py` and run one
layout per process because both expose the top-level `navsim` package.

## Layered route memory

`dcrm/memory` implements the layered route-memory schema and causal retrieval:
geometry/motion are robustly fused across visits while visual appearance stays
as medoid prototypes. Build the canonical trainval memory bank and run causal
retrieval on test frames with:

```bash
python scripts/build_memory.py --config configs/memory/build.yaml
python scripts/retrieve_memory.py --config configs/memory/retrieve.yaml
```

## Video-side memory injection

`dcrm/injection` implements an uncertainty-aware spectral memory adapter:
retrieved visual prototypes are anchored on the current frame latent, optionally
retimed along retrieved progress, corrected by a low-rank residual, and split
into radial spatial-frequency bands. Learned per-band/per-frame gains implement
a Wiener/Kalman-style blending operator, while `beta` predicts the memory weight
of a rectified-flow initialization state `x_sigma0 = beta * prior + (1-beta)*eps`
with `sigma0 = 1 - beta`. Optional band-wise guidance is applied only above the
configured `sigma_stop`.

```bash
# full trainval memory bank, retrieval pairs, adapter training and navtest evaluation
python scripts/build_memory.py --config configs/memory/build.yaml
python scripts/build_injection_pairs.py --config configs/injection/build_pairs.yaml
python scripts/train_memory_adapter.py --config configs/injection/train_adapter.yaml
python scripts/eval_memory_injection.py --config configs/evaluation/eval_video.yaml
```

## Action-side memory prior and PDMS evaluation

The current action-side memory framework keeps the frozen SimWAM action
proposal as a base-anchored predictor and learns a lightweight cross-modal
residual refiner from the retrieved SSM memory:

- `dcrm.injection.action_memory` builds the uncertainty-aware geometric prior
  from retrieved canonical route geometry (`x_mean/z_mean/yaw_mean`, speed
  quantiles, geometry standard deviations and consistency) and computes the
  cross-modal SSM scene quality (`mean_reliability`, `latent_coverage`,
  geometry consistency and retrieval/progress confidence);
- `dcrm.injection.action_refiner` converts the retimed, reliability-weighted
  SSM fused memory latent (`latents [48,3,24,42]` + `reliability [3,24,42]`)
  into a 7,035-D multi-scale memory feature vector (reliability-weighted
  latent and delta-latent pooling, reliability statistics, sidecar static
  quality, retrieval/geometry uncertainty and ego state);
- `BaseAnchoredActionRefiner` (about 2.08M parameters) takes the memory
  features, the frozen SimWAM proposal, the geometric prior and per-horizon
  prior weights, and predicts a bounded physical ego-frame residual
  `Delta [8,3]` plus a per-horizon predictive log-variance. The residual is
  scaled by the SSM/geometry scene quality and calibrated with `refine_blend`.
  Training uses heteroscedastic Gaussian NLL + ADE + FDE + heading losses in
  physical trajectory space on the 4,646 memory-active trainval scenes
  (4,069 train / 577 validation by log). Residual heads are zero-initialized
  so the model starts exactly at the frozen baseline proposal.

The final base-anchored refinement pipeline is reproduced by:

```bash
# frozen SimWAM baseline proposals on trainval memory-active scenes
python scripts/infer_action_baseline.py --config configs/injection/infer_action_baseline.yaml
# train the base-anchored cross-modal action refiner
python scripts/train_action_refiner.py --config configs/injection/train_action_refiner.yaml
# refine the full navtest proposals and score all 12,146 scenes
python scripts/eval_action_posthoc.py --config configs/evaluation/eval_action_posthoc.yaml
python scripts/score_official_pdm.py \
  --eval-dir outputs/evaluation/navtest_action --workers 8
```

On the full `navtest` split (12,146 predictions: 5,666 memory-active scenes
and 6,480 baseline-fallback scenes) the final refiner reaches PDMS `0.90163`
versus `0.90048` for the no-memory baseline, with NC `0.98497` vs `0.98567`,
DAC `0.98024` vs `0.97884`, EP `0.84170` vs `0.83918`, TTC `0.95431` vs
`0.95587` and comfort `0.99984` vs `0.99984`. On the 5,666 memory-active scenes
the paired PDMS delta is `+0.002462` (SE `0.001219`,
2607/1552/1507 wins/losses/ties), EP delta `+0.005408` (SE `0.001159`), DAC
delta `+0.003000`, NC delta `-0.001500` and TTC delta `-0.003353`. On the
held-out trainval validation logs the refiner improves ADE from `0.5376` to
`0.5119`, FDE from `1.3284` to `1.2572`, and validation PDM from `0.91145` to
`0.91200` (before the `refine_blend=0.75` blend calibration). The previous
coupled flow-injection result (`0.9010` full / `0.90224` active) is retained in
code history for reference.

## Static-scene SSM memory extraction and reliable injection

The SSM framework extracts static-scene memory from trainval route segments and
removes dynamic-scene distractors before injection:

- `dcrm.memory3d.reconstruction` runs frozen VGGT on sampled frames of each
  visit, aligns predicted cameras/depth to the known ego trajectory with a
  similarity transform, and builds metric point clouds in the canonical
  segment frame;
- `dcrm.memory3d.visibility` z-buffers each visit's point cloud into per-camera
  depth maps, projects occupied voxels into all visits' depth maps to separate
  surface support, free-space conflict, occlusion and unknown observations, and
  outputs per-point static weights plus visibility-consensus diagnostics;
- `dcrm.memory3d.surfel` aggregates only static-weighted points into
  latent-cell surfels with confidence-weighted positions, spatial plus
  measurement variance, quality and latent features, clusters surfels on the
  canonical voxel grid, fuses them across visits with inverse-variance
  appearance weights and robust Mahalanobis reweighting, and renders the fused
  static surface into the prototype camera view, aligning residual lateral/yaw
  offsets between visits;
- `dcrm.memory3d.static_memory` composes the SSM clip: geometrically supported
  cells take the full-spectrum static rendered latent, unsupported cells fall
  back to the prototype latent, and a per-cell static reliability map is stored
  with the fused clip;
- `dcrm.injection.action_memory` and `dcrm.injection.action_refiner` convert
  retrieved canonical route geometry and SSM fused memory latents into a
  reliability-gated action residual refinement on top of the frozen SimWAM
  proposal, evaluated end-to-end with the official NAVSIM PDMS scorer;
- single-visit segments are handled by the same pipeline
  (`min_valid_visits=1`, `single_visit_3d=1`): the reconstructed VGGT frames of
  one visit are treated as intra-visit pseudo-views
  (`dcrm.memory3d.alignment.slot_camera_frames`), the same depth-map
  visibility/free-space consensus runs within the visit
  (`evidence_mode=intra_visit`), and the resulting static reliability is scaled
  by `single_visit_static_reliability_scale=0.5` (with
  `single_visit_min_static_views=2`, `single_visit_min_static_fraction=0.25`).
  Multi-visit segments keep cross-visit visibility (`evidence_mode=cross_visit`,
  scale `1.0`), so both tiers share the same fused clip schema
  (`latents [48,3,24,42]` + `reliability [3,24,42]`) and sidecar format;
- `scripts/eval_memory_injection.py` reads the reliability map and passes it to
  `dcrm.injection.adapter.SpectralMemoryAdapter`; the adapter explicitly masks
  the anchored memory, low-rank residual correction, spectral prior and
  reliability summary features with the static reliability map, and both the
  initialization weight `beta * reliability` and spectral guidance are gated
  so remembered dynamic regions fall back to the current observation / base
  model. Single- and multi-visit segments go through the same reliability-gated
  path because the unified 3D pipeline produces a fused clip with a reliability
  map for each single-visit segment as well. `scripts/train_memory_adapter.py`
  reads reliability maps directly from fused clip files and trains the
  reliability-conditioned adapter through the same rollout/prior objective;
  `scripts/build_injection_pairs.py` supports `--require-fused-clips` to build
  training pairs only for SSM memory clips that contain reliability maps.

```bash
# build unified single/multi-visit 3D static memories for trainval segments
python -m dcrm.memory3d.pipeline --config configs/memory/build_3d.yaml
# evaluate video metrics with the unified 3D memory root
python scripts/eval_memory_injection.py \
  --config configs/evaluation/eval_video.yaml \
  --memory outputs/memory/trainval_3d_ssm_unified/memory_index.json \
  --out outputs/evaluation/navtest_video_3d_ssm_unified
```

The SSM memory root reuses the base `memory_index.json` (hardlinked or copied)
and writes fused clips with `latents` and `reliability` under `fused_clips/`,
so retrieval works unchanged. The pipeline caches VGGT
depth/confidence/cameras per visit and writes a per-segment sidecar JSONL with
visibility and static-memory diagnostics.

On the full trainval split the base memory with `min_visits_per_segment=1`
contains 10,563 segments (7,317 multi-visit + 3,246 single-visit, 52,642 visits,
17,846 prototypes). The unified 3D build adds 3,246 single-visit fused
prototypes (`mean_reliability=0.1823`, `mean_static_fraction=0.5402`, 3,245 of
3,246 segments with static memory applied) to the multi-visit SSM fused clips,
giving 6,241 fused clip files and 4,526 sidecar rows in total. With the
base-anchored action refiner the unified memory reaches full-navtest PDMS
`0.90159` (baseline `0.90048`) and memory-active PDMS `0.90149` over 5,957
active scenes versus `0.89922` for the baseline (paired `+0.002270`, SE
`0.001171`, 2815/1580/1562 wins/losses/ties; EP `+0.005039`, DAC `+0.002686`,
NC `-0.001427`, TTC `-0.003022`), compared with `0.90163` full PDMS for the
multi-visit-only SSM memory (`outputs/evaluation/navtest_action`).

Two additional directions were evaluated on the complete split and then removed
from the code base because they did not improve the validated results: a
two-stage cross-attention reliability-aware action decoder reached full-navtest
PDMS `0.8998` (below the base-anchored refiner), and training the video
spectral adapter longer (8 epochs, cosine decay, early stopping) on
unified-memory pairs gave validation rollout `0.27030` versus `0.26968` for the
base model. The validated recipe remains the 2-epoch spectral adapter and the
base-anchored action refiner.

On the 30-segment high-repeat SSM pilot (83 static-memory prototypes, mean
reliability coverage `0.793`, mean reliability `0.558`) evaluated on all 817
memory-active navtest scenes matching those segments, the SSM memory with the
reliability-gated injection adapter reached PSNR `19.5680`, SSIM `0.55333` and
LPIPS `0.27243`. Paired against the current rebuilt base memory on the same
817 scenes it improved PSNR by `+0.0392` (SE `0.0070`, 524/212/81
wins/losses/ties), SSIM by `+0.00095` (SE `0.00020`, 504/232/81) and LPIPS by
`-0.00059` (SE `0.00034`, 482/254/81).

On the full memory-active navtest subset (5,691 scenes, 1,280 segments), the
complete SSM memory (2,922 static-memory prototypes) with reliability-gated
injection reached PSNR `19.44143`, SSIM `0.53937` and LPIPS `0.30159` versus
current rebuilt base memory at PSNR `19.39373`, SSIM `0.53791` and LPIPS
`0.30318`. Paired deltas were PSNR `+0.04771` (SE `0.00315`,
  3877/1539/275 wins/losses/ties), SSIM `+0.00146` (SE `0.00008`,
  3950/1466/275) and LPIPS `-0.00159` (SE `0.00015`, 3936/1480/275). Results
are written under `outputs/evaluation/navtest_video_3d_ssm_active/` and
`outputs/evaluation/navtest_video_3d_ssm_active_base/`.

## Dense trainval improvements

The current research iteration adds three coordinated improvements aimed at
larger decision and video gains while keeping all configs reproducible:

- **Behaviour-aware memory construction.** Each route segment now stores
  deterministic lane/speed trajectory modes (`trajectory_modes`,
  `trajectory_mode_distance`, `trajectory_mode_speed_weight`). Retrieval returns
  the primary modes and a ranked list of `segment_candidates` across neighbouring
  grid cells so downstream consumers can fuse multi-segment and multi-mode
  evidence. The full trainval bank is rebuilt with
  `python scripts/build_memory.py --config configs/memory/build_layered.yaml`;
  prototype clip paths are unchanged so existing SSM fused clips remain valid.
- **Action-side multi-modal injection.** `memory_action_prior_modes` builds
  weighted priors from retrieved route modes and candidate segments, and
  `behavior_feature_vector` summarises mode spread, speed consistency and
  candidate agreement as fixed behaviour features. The refiner aggregates
  latent features over the top-K retrieved prototypes, uses per-horizon
  predicted `log_var` as an optional uncertainty gate, and can ensemble
  log-grouped cross-validation fold checkpoints (`cv_folds > 1`).
- **Video-side spatial spectral gains.** `SpectralMemoryAdapter` supports
  optional spatial gain maps (`spatial_gains: 1`) applied per frequency band and
  latent cell, and the dense adapter is trained on the full trainval retrieval
  pairs (`stride=20`, `configs/injection/build_pairs_dense.yaml`).

Dense full-trainval pipeline:

```bash
python scripts/build_memory.py --config configs/memory/build_layered.yaml
python scripts/train_action_refiner.py \
  --config configs/injection/train_action_refiner_dense.yaml --cache-only 1 --rebuild-cache 1
python scripts/infer_action_baseline.py \
  --config configs/injection/infer_action_baseline_dense.yaml
python scripts/train_action_refiner.py \
  --config configs/injection/train_action_refiner_dense.yaml
python scripts/eval_action_posthoc.py \
  --config configs/evaluation/eval_action_posthoc_dense.yaml
python scripts/score_official_pdm.py \
  --eval-dir outputs/evaluation/navtest_action_dense --workers 8
python scripts/score_trainval_pdm.py \
  --cache outputs/injection/action_refiner_dense/trainval_features.npz \
  --baseline-dir outputs/injection/action_trainval_baseline_dense \
  --memory-dir outputs/injection/action_refiner_dense \
  --out outputs/evaluation/trainval_action_dense_oof --workers 8
python scripts/build_injection_pairs.py \
  --config configs/injection/build_pairs_dense.yaml
python scripts/train_memory_adapter.py \
  --config configs/injection/train_adapter_dense.yaml
python scripts/eval_memory_injection.py \
  --config configs/evaluation/eval_video_dense.yaml
# reliability stratification and high-reliability retraining
python scripts/stratify_memory_samples.py \
  --config configs/injection/stratify_dense.yaml
python scripts/train_action_refiner.py \
  --config configs/injection/train_action_refiner_dense_high.yaml
python scripts/eval_action_posthoc.py \
  --config configs/evaluation/eval_action_posthoc_dense_high.yaml
python scripts/score_official_pdm.py \
  --eval-dir outputs/evaluation/navtest_action_dense_high --workers 10
python scripts/train_memory_adapter.py \
  --config configs/injection/train_adapter_dense_high.yaml
python scripts/eval_memory_injection.py \
  --config configs/evaluation/eval_video_dense_high.yaml
```

### Full-trainval dense results

All dense artifacts are built from the complete trainval split (1,310 logs):

- Behaviour-aware memory bank (`outputs/memory/trainval_layered_v2/memory_index.json`,
  copied to `trainval_3d_ssm_unified`): 10,563 segments, 52,642 visits and
  17,846 prototypes; 3,415 segments carry 2-4 trajectory modes (mode count
  histogram 7,148 / 2,289 / 743 / 383).
- Dense action cache (`outputs/injection/action_refiner_dense/trainval_features.npz`,
  stride 5): 20,798 retrieved memory-active training scenes, of which 16,050
  have frozen baseline actions (4,748 missing baseline), with 7,055-dimensional
  features including behaviour features.
- Log-grouped 5-fold out-of-fold action refinement over the 16,050 trainval
  scenes (validation logs 220 / 219 / 219 / 219 / 219):

| Metric | Baseline OOF | Refiner OOF | Delta |
| --- | --- | --- | --- |
| ADE (m) | 0.51766 | 0.49595 | -4.18% |
| FDE (m) | 1.26225 | 1.20248 | -4.74% |
| Heading (rad) | 0.01080 | 0.01071 | -0.83% |

- Dense navtest action evaluation with the official PDMS scorer (full 12,146
  scenes; `outputs/evaluation/navtest_action_dense*`):

| Variant | Active | PDMS | NC | DAC | EP | TTC | Comfort |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline `SimWAM.pt` | - | 0.9005 | 0.9857 | 0.9788 | 0.8392 | 0.9559 | 0.9998 |
| Previous SSM refiner (`navtest_action`) | 5,957 | 0.9016 | 0.9850 | 0.9802 | 0.8417 | 0.9543 | 0.9998 |
| Previous unified refiner (`navtest_action_unified`) | 5,957 | 0.9016 | 0.9850 | 0.9802 | 0.8417 | 0.9544 | 0.9998 |
| Dense 5-fold ensemble + log-var gate | 5,992 | 0.9006 | 0.9857 | 0.9788 | 0.8399 | 0.9555 | 0.9998 |
| Dense 5-fold ensemble, no gate | 5,992 | 0.9003 | 0.9854 | 0.9786 | 0.8400 | 0.9550 | 0.9998 |
| Dense fold 1 only | 5,992 | 0.8814 | 0.9853 | 0.9653 | 0.8255 | 0.9414 | 0.9999 |

Paired deltas over the 5,989 active scenes matched between baseline and dense
predictions:

| Variant | dPDMS (SE) | dNC | dDAC | dEP | dTTC |
| --- | --- | --- | --- | --- | --- |
| Ensemble + log-var gate | +0.000196 (0.000672) | 0.000000 | -0.000167 | +0.001430 | -0.000668 |
| Ensemble, no gate | -0.000428 (0.000759) | -0.000584 | -0.000501 | +0.001754 | -0.001837 |
| Fold 1 only | -0.038747 (0.002467) | -0.000835 | -0.027551 | -0.027837 | -0.029387 |

- Dense video pairs (`outputs/injection/pairs_trainval_dense.json`): 5,142
  pairs (4,170 train / 972 validation) with targets under
  `outputs/injection/targets_trainval_dense/`. The spatial-gain adapter
  (`outputs/injection/train_adapter_dense/adapter.pt`, 565,590 parameters) was
  trained for 2 epochs: best validation rollout `0.28891` versus base rollout
  `0.28895`, while the injection weight beta decayed from `0.06168` to
  `0.01199` (validation beta `0.02948` -> `0.00134`), i.e. the adapter leaned
  towards disabling memory injection on the dense pairs.
- Navtest video evaluation of the dense adapter
  (`outputs/evaluation/navtest_video_dense`, 12,146 scored, 5,992 memory-active
  scenes): on the memory subset the base model reaches PSNR `19.14033`, SSIM
  `0.53146`, LPIPS `0.32318` and the guided model reaches PSNR `19.23901`,
  SSIM `0.53437`, LPIPS `0.31205` (paired dPSNR `+0.09867`, SE `0.01069`,
  1,829 wins / 4,163 losses / 0 ties; dSSIM `+0.00291`, SE `0.00025`; dLPIPS
  `-0.01114`, SE `0.00042`, 5,107/885/0). Over all 12,146 scenes the guided
  model reaches PSNR `19.11481`, SSIM `0.53309`, LPIPS `0.31850` versus
  `19.06613` / `0.53165` / `0.32399` for the base model.
- On the 5,548 memory-active scenes shared with the previous SSM adapter
  (`outputs/evaluation/navtest_video_3d_ssm_active`), the dense adapter is
  worse than the validated adapter: guide PSNR `19.31032` versus `19.45336`
  (paired `-0.14304`, SE `0.00410`, 964 wins / 4,584 losses), SSIM `0.53721`
  versus `0.53902` (`-0.00181`) and LPIPS `0.30805` versus `0.30196`
  (`+0.00609`). The dense spatial adapter improves over the base model but
  does not replace the validated spectral adapter, whose recipe remains the
  choice; the dense pairs contain many low-reliability memories that explain
  the beta collapse and the smaller gain.

### Reliability-stratified retraining

`scripts/stratify_memory_samples.py` scores dense action samples and video
pairs with retrieval-time reliability signals (gate quality, geometry and
retrieval confidence, SSM static reliability and coverage, frame confidence,
fused-clip reliability and query-memory alignment) and keeps the
high-reliability tier defined in `configs/injection/stratify_dense.yaml`:

- Action samples: 7,052 / 20,798 kept (33.9%; 5,471 have baseline actions);
  mean gate quality rises from `0.5876` to `0.7136` and mean retrieval score
  from `0.4630` to `0.5778`.
- Video pairs: 1,643 / 5,142 kept (32.0%); mean frame confidence rises from
  `0.6411` to `0.7141` with clip coverage `>= 0.5`.

Retraining the log-grouped 5-fold action refiner only on the high-reliability
subset (`outputs/injection/action_refiner_dense_high`) yields a new best on
the full official navtest split:

| Model (navtest, 12,146 scenes) | PDMS | NC | DAC | EP | TTC | Active dPDMS (SE) |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline `SimWAM.pt` | 0.9005 | 0.9857 | 0.9788 | 0.8392 | 0.9559 | - |
| Dense all-data 5-fold | 0.9006 | 0.9857 | 0.9788 | 0.8399 | 0.9555 | +0.000196 (0.000672) |
| Previous unified refiner | 0.9016 | 0.9850 | 0.9802 | 0.8417 | 0.9544 | +0.002252 (0.001165) |
| High-reliability 5-fold | **0.9023** | 0.9860 | 0.9807 | 0.8405 | 0.9561 | **+0.003674 (0.001320)** |

Over the 5,989 matched memory-active navtest scenes the high-reliability
refiner improves every sub-score against the baseline (NC `+0.000584`, DAC
`+0.003673`, EP `+0.002714`, TTC `+0.000501`; 1,554 wins / 2,879 losses /
1,556 ties) and dominates the dense all-data model with paired `+0.003479`
PDMS (SE `0.001325`, DAC `+0.003840`, EP `+0.001284`, TTC `+0.001169`). On the
5,471 high-reliability trainval scenes its out-of-fold ADE is `0.46996` and
FDE `1.12170` versus `0.48841` / `1.17711` for the baseline and `0.46523` /
`1.11426` for the dense all-data model. The all-data model is slightly better
in open-loop error, yet the high-reliability model transfers better to
official PDMS, so reliability filtering mainly improves the decision-relevant
residual behaviour rather than raw trajectory regression.

Retraining the spatial-gain video adapter on the 1,643 high-reliability pairs
(1,242 train / 401 validation, `outputs/injection/train_adapter_dense_high`)
still shows validation rollout `0.27803` against base rollout `0.27775`, with
beta decaying to `0.00856`. On the full navtest memory subset (5,992 scenes) it
reaches PSNR `19.25052`, SSIM `0.53456`, LPIPS `0.31085` versus base
`19.14033` / `0.53146` / `0.32318` (paired dPSNR `+0.11018`, SE `0.01067`,
2,002 wins / 3,990 losses; dSSIM `+0.00310`; dLPIPS `-0.01233`, 5,472/520).
Reliability filtering improves over the dense all-data adapter on every metric
and nearly every scene (paired dPSNR `+0.01151`, SE `0.00117`, 3,752/2,240;
dSSIM `+0.00019`; dLPIPS `-0.00119`, 4,929/1,063), but it still trails the
previous validated SSM adapter on the 5,548 shared active scenes (PSNR
`19.31973` versus `19.45336`, paired `-0.13362`, SE `0.00392`; SSIM
`-0.00166`; LPIPS `+0.00496`). On the video side reliability filtering reduces
the damage from dense pairs but does not fix the beta collapse or outperform
the previous adapter recipe, which remains the best choice.

## Official SimWAM evaluation

Base-model numbers come from the released SimWAM entry point, never from a
hand-rolled rollout: the dataset, action normalisation and PDM scorer have to be
the official ones, otherwise the trajectories are not comparable with the paper.

```bash
# trajectories: official eval_navsim.py (navtest, action-only, 20 steps, seed 0)
bash scripts/run_official_navtest_eval.sh        # 4 token chunks -> pred_actions/

# PDMS: official PDM scorer (trajectory 8 x 0.5 s, proposals 40 x 0.1 s)
python scripts/warm_pdm_cache.py --workers 20    # one-off metric-cache warm-up
python scripts/score_official_pdm.py \
  --eval-dir outputs/official_eval/navtest --workers 8
```

- `run_official_navtest_eval.sh` only sets paths and calls
  `third_party/SimWAM/experiments/navsim/eval_navsim.py` unchanged. Scenes are
  enumerated by the official `SceneLoader` with the `navtest.yaml` scene filter
  (4 history / 10 future frames, interval 1, routes) intersected with the split's
  `test_logs`, i.e. the official 12,146 scenes over 136 logs. The token list is
  split into four chunk filters so a crash costs one chunk, not the run;
  `SKIP_DONE=1` leaves out scenes that already have a prediction, so a restart
  resumes.
- `EVAL_IO_MODE=current_only` (default) sets `video_frame_mode=current_only,
  num_frames=1`. Action-only inference consumes `video[:, 0]` only, so the saved
  trajectories are bit-identical to the official nine-frame configuration
  (verified on navtest scenes) while the dataset reads 1/9 of the images; the
  shared filesystem, not the GPU, is the bottleneck here. Set
  `EVAL_IO_MODE=official` to load all nine frames.
- Predictions are written as ego-frame `[8, 3]` x, y, heading through
  `dataset.denormalize_action`, exactly what the PDM simulator consumes.
- `score_official_pdm.py` re-scores those poses with `navsim.evaluate.pdm_score`
  because the released evaluator only reports ADE/FDE. It keeps the predicted
  heading (not an x/y delta heading) and reads the official metric cache, which
  `warm_pdm_cache.py` builds log-by-log so each map is loaded once per worker.

Environment traps:

- `OMP_NUM_THREADS` must be set (the launcher uses 8). With many visible cores
  torch spawns too many threads and the data loader becomes the bottleneck.
- The text context must be the official cached T5 prompt embedding
  (`NAVSIM_TEXT_EMBED_CACHE`, built by
  `third_party/SimWAM/scripts/precompute_navsim_text_embeds.py`). A zero context
  drops PDMS to 0.73-0.77 instead of ~0.90.
- Token scene filters must quote tokens: OmegaConf reads an unquoted token such
  as `02015675e4585611` as a float, and those scenes silently disappear.

### Released-checkpoint result (`navtest`, 12,146 / 12,146 scenes)

| Checkpoint | NC | DAC | EP | TTC | C | PDMS |
| --- | --- | --- | --- | --- | --- | --- |
| `SimWAM.pt` (supervised, step 44000), reproduced | 98.6 | 97.9 | 83.9 | 95.6 | 99.98 | **90.05** |
| Paper, "+ future-video supervision" (supervised) | 98.6 | 98.0 | 84.0 | 95.8 | 99.9 | 90.3 |
| Paper, "+ RL" (`SimWAM-RL.pt`, headline) | 98.5 | 99.1 | 86.5 | 96.1 | 99.8 | 91.9 |

ADE 0.575 m / FDE 1.376 m over the 9,466 scenes whose chunk summary was written.
`outputs/baseline/navtest_action/` holds `summary_pdm.json`, the per-scene
`rows.jsonl` and the four chunk summaries.

## Server environment

```bash
bash scripts/setup_server_env.sh
```

The script creates the Python environment with torch, nuplan-devkit and the test
dependencies, then prints the CUDA status. The NAVSIM devkit sources are
expected under `third_party/SimWAM/{navsim,navsim_v2}`.

## Server sync

Code and results are produced on the AMAX server (SSH host alias `amax`, port
25901). Push local code and pull results back with:

```powershell
powershell -File scripts/sync_to_server.ps1 -RemoteHost amax
powershell -File scripts/sync_from_server.ps1 -What code
powershell -File scripts/sync_from_server.ps1 -What results
```

The server root defaults to `/opt/data/private/experiment`; override it with
`-RemoteRoot` or `EXPERIMENT_SERVER_ROOT`. Pull sync is server to local:
same-name files are overwritten and local `__pycache__` directories are removed.
Push sync is local to server: same-name files are overwritten.

## Quick start

```bash
pip install -e .
pytest tests -q
```

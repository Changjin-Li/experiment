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
  - base memory bank: `outputs/memory/trainval`
  - static-scene SSM memory bank: `outputs/memory/trainval_3d_ssm_active`
  - video evaluation (base / SSM): `outputs/evaluation/navtest_video_3d_ssm_active_base`
    and `outputs/evaluation/navtest_video_3d_ssm_active`
  - action evaluation: `outputs/evaluation/navtest_action`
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

`dcrm/injection/action_memory.py` converts retrieved canonical route geometry
into an eight-step ego-frame trajectory prior and injects it into SimWAM's
action flow latent with a cross-modal reliability-aware scheme:

- `memory_action_prior_uncertainty` fuses the current ego speed/acceleration
  with the retrieved cross-visit speed distribution (`speed_q10`/`speed_q90`)
  by inverse variance, integrates along the canonical geometry, and converts
  the per-step lateral/heading/speed uncertainty (`x_std`, `z_std`, `yaw_std`,
  speed variance and consistency) into a confidence weight in `(0, 1]`;
- `load_static_memory_quality` and `scene_injection_gate` read the SSM sidecar
  (`mean_reliability`, `latent_coverage`, `applied`) for the retrieved
  prototype and combine it with geometry consistency and retrieval/progress
  confidence into a scene injection gate with floor `beta_floor`;
- the normalized prior is injected as
  `x_sigma0 = beta * prior_norm + (1 - beta) * eps` with `sigma0 = 1 - beta` and
  `beta = max(beta_min, beta_max * gate * mean(prior_weights))`, and during
  denoising the prior is re-applied with per-horizon weight
  (`guidance_weight`, `guidance_stop_sigma`) while `sigma_next` stays above the
  stop threshold. `beta_min` prevents over-attenuation when both the SSM gate
  and step weights are small.

SimWAM's action-only inference is otherwise unchanged (isolated attention and
prefill from the condition frame). Scenes without a retrieved memory prior use
the official baseline action predictions.

```bash
# memory-conditioned action predictions for the full navtest split
python scripts/eval_memory_action.py --config configs/evaluation/eval_action.yaml
# official NAVSIM PDMS scorer over all 12,146 predictions
python scripts/score_official_pdm.py \
  --eval-dir outputs/evaluation/navtest_action --workers 8
```

Full `navtest` action evaluation with the SSM-active trainval memory bank
(12,146 predictions: 5,699 memory-active scenes and 6,447 baseline-fallback
scenes) scored by the official PDM scorer reaches PDMS `0.9010` versus `0.9005`
for the no-memory baseline, with NC `0.9854` vs `0.9857`, DAC `0.9791` vs
`0.9788`, EP `0.8400` vs `0.8392`, TTC `0.9561` vs `0.9559` and comfort
`0.9998` vs `0.9998`. On the 5,699 memory-active scenes the paired PDMS delta
is `+0.00101` (SE `0.00076`, 3390/750/1559 wins/losses/ties) and the EP delta
is `+0.00173` (SE `0.00069`, 3387/745/1567); NC/DAC/TTC deltas are `-0.00053`,
`+0.00053`, `+0.00053`.

## Static-scene SSM memory extraction and reliable injection

The SSM framework extracts static-scene memory from repeated trainval route
segments and removes dynamic-scene distractors before injection:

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
- `dcrm.injection.action_memory` converts retrieved canonical route geometry
  into an ego-frame trajectory prior for navigation planning; the action-only
  SimWAM inference initializes the action flow latent with the uncertainty-aware
  prior and cross-modal SSM reliability gate (see above), then applies
  per-horizon weighted guidance and is evaluated end-to-end with the official
  NAVSIM PDMS scorer;
- `scripts/eval_memory_injection.py` reads the reliability map and passes it to
  `dcrm.injection.adapter.SpectralMemoryAdapter`; the adapter explicitly masks
  the anchored memory, low-rank residual correction, spectral prior and
  reliability summary features with the static reliability map, and both the
  initialization weight `beta * reliability` and spectral guidance are gated
  so remembered dynamic regions fall back to the current observation / base
  model. `scripts/train_memory_adapter.py` reads reliability maps directly from
  fused clip files and trains the reliability-conditioned adapter through the
  same rollout/prior objective; `scripts/build_injection_pairs.py` supports
  `--require-fused-clips` to build training pairs only for SSM memory clips
  that contain reliability maps.

```bash
# build SSM static memories for selected trainval route segments
python -m dcrm.memory3d.pipeline --config configs/memory/build_3d.yaml
# evaluate video metrics with the SSM memory root
python scripts/eval_memory_injection.py \
  --config configs/evaluation/eval_video.yaml \
  --memory outputs/memory/trainval_3d_ssm/memory_index.json \
  --out outputs/evaluation/navtest_video_3d_ssm
```

The SSM memory root reuses the base `memory_index.json` (hardlinked or copied)
and writes fused clips with `latents` and `reliability` under `fused_clips/`,
so retrieval works unchanged. The pipeline caches VGGT
depth/confidence/cameras per visit and writes a per-segment sidecar JSONL with
visibility and static-memory diagnostics.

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

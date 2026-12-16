# SimWAM Baseline and NAVSIM Dataset Utilities

This repository contains the frozen SimWAM baseline evaluation pipeline (official
navtest rollout and PDMS scoring) and the NAVSIM v1/v2 dataset interface and
downloading utilities. The earlier route-familiarity memory-injection framework
has been removed; only the baseline and dataset pieces remain.

## Repository layout

```text
dcrm/                      # installable package
  paths.py                 # every path, env-overridable
  data/                    # NAVSIM v1/v2 interface (official SceneLoader)
  eval/                    # ADE / FDE and PDM scoring pool
  experiments/             # config and result-provenance helpers
  host/                    # frozen SimWAM host wrapper
  memory/                  # layered route-memory construction and retrieval
data/                      # dataset downloader (ops script, not imported)
scripts/                   # runnable entry points
configs/                   # YAML presets
tests/                     # unit tests
outputs/                   # local artifacts, git-ignored (see below)
```

## Paths

All scripts resolve paths through `dcrm/paths.py`; every path can be overridden
with an environment variable, so the same code runs on the lab AMAX server,
the previous autodl machine, or a local checkout.

| Variable | Default | Purpose |
|:--|:--|:--|
| `NAVSIM_DATA_ROOT` | `/opt/data/private/navsim_workspace/dataset` | NAVSIM v1 logs + sensor blobs |
| `NAVSIM_V2_DATA_ROOT` | same as `NAVSIM_DATA_ROOT` | NAVSIM v2 logs, sensor blobs and navhard scenes |
| `NAVSIM_METRIC_CACHE` | `<data parent>/metric_cache` | v1 PDM metric cache |
| `NAVSIM_V2_METRIC_CACHE` | `<v2 data parent>/metric_cache` | v2 PDM metric cache |
| `SIMWAM_CACHE_ROOT` | `<data parent>/rfwm_cache` | SimWAM assets and checkpoints |
| `EXPERIMENT_OUTPUTS_ROOT` | `<repo>/outputs` | clip indexes and evaluation outputs |
| `SIMWAM_ROOT` | `<repo>/third_party/SimWAM` | SimWAM and NAVSIM devkits |
| `SIMWAM_CHECKPOINT` | `<cache>/simwam_ckpt/SimWAM.pt` | frozen SimWAM checkpoint |
| `SIMWAM_ASSETS` | `<cache>/simwam_assets` | model assets and cached text embeddings |
| `EXPERIMENT_PROJECT_ROOT` | repo root | code root |

On the AMAX server both code and data live under `/opt/data/private`:

```bash
export NAVSIM_DATA_ROOT=/opt/data/private/navsim_workspace/dataset
export SIMWAM_CACHE_ROOT=/opt/data/private/navsim_workspace/rfwm_cache
```

## Artifacts policy

- `outputs/` is git-ignored; indexes and evaluation outputs belong there or on
  the data disk, not in the repository.
- Formal runs write to `outputs/official_eval/navtest` and are pulled back with
  `sync_from_server.ps1 -What results` when needed.
- Smoke / validation runs write to `/tmp/navsim_smoke/<name>/` on the server and
  are deleted once the numbers are read.

## Reproducibility

- Result files written through `dcrm.experiments.provenance.save_json` carry a
  `meta` block with the git commit (and dirty flag), python/torch/CUDA versions,
  the full config and the split size (logs / sensor directories).
- `dcrm.experiments.config` merges a YAML preset into an argparse parser, so a
  script can accept `--config path/to/preset.yaml` and explicit CLI flags still
  override YAML values.

## Dataset preparation

The platform has no NAVSIM data and `huggingface.co` is unreachable from the
lab network, so the downloader supports a ModelScope mirror:

```bash
python data/download_navsim.py --split trainval navtrain test navhard_two_stage maps \
  --source modelscope --cameras cam_f0 --extract-jobs 16 --keep-downloads
```

`--cameras cam_f0` keeps only the front camera (about 8x less extracted data);
`maps` is mandatory because the devkit builds a map API for every scene. Use
`--list` to inspect the archive plan before downloading.

Build a per-frame index for a split (used by dataset inspection tools):

```bash
python scripts/build_clip_index.py --split trainval
```

## Layered route memory

`dcrm/memory` implements the layered route-memory schema and causal retrieval:
geometry/motion are robustly fused across visits while visual appearance stays
as multiple medoid prototypes. Build the training-split memory bank and run
retrieval on test-split frames with:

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
# full trainval memory bank, retrieval pairs, adapter training and navtest eval
python scripts/build_memory.py --config configs/memory/build_full.yaml
python scripts/build_injection_pairs.py --config configs/injection/build_pairs_trainval.yaml
python scripts/train_memory_adapter.py --config configs/injection/train_adapter_full.yaml
python scripts/eval_memory_injection.py --config configs/evaluation/eval_navtest_full.yaml
```

Smaller smoke presets are `configs/memory/build.yaml`, `configs/injection/build_pairs.yaml`
and `configs/injection/train_adapter.yaml`.

## Action-side memory prior and PDMS evaluation

`dcrm/injection/action_memory.py` converts retrieved canonical route geometry
into an eight-step ego-frame trajectory prior normalized with SimWAM's official
`norm_odo` bounds, and initializes the action flow latent as
`x_sigma0 = beta * prior + (1 - beta) * eps` with `sigma0 = 1 - beta`.
SimWAM's action-only inference is otherwise unchanged (isolated attention and
prefill from the condition frame).

```bash
# memory-conditioned action predictions for the full navtest split
python scripts/eval_memory_action.py --config configs/evaluation/eval_memory_action.yaml
# official NAVSIM PDMS scorer over all 12,146 predictions
python scripts/score_official_pdm.py --eval-dir outputs/evaluation/navtest_action_memory --workers 8
```

## 3D-consensus multi-visit memory fusion

High-repeat route segments store many visits, but the historical visual memory
fused at most three visits and weighted them only by latent residuals, so
additional repeated observations did not necessarily improve the memory. The
`dcrm_3D` package adds an optional 3D-reconstruction consensus stage:

- `dcrm_3D.reconstruction` runs frozen VGGT on sampled frames of every visit,
  aligns the predicted cameras/depth to the known ego trajectory with a
  similarity transform, and builds metric point clouds in the canonical segment
  frame;
- `dcrm_3D.consensus` voxelizes all visits together, keeps voxels observed by
  multiple distinct visits, and projects per-point 3D static support into
  per-visit `[T, h, w]` latent support maps;
- `dcrm_3D.fusion` combines all selected visits with 3D-support weights,
  robust per-element reweighting, effective-visit confidence, and prototype
  appearance weighting before the spectral prototype blend.

```bash
# high-repeat segments -> fused clips mirroring the original memory index
python -m dcrm_3D.pipeline --config configs/memory/build_3d_fusion.yaml
# evaluate video metrics with the new memory root
python scripts/eval_memory_injection.py \
  --config configs/evaluation/eval_navtest_full.yaml \
  --memory outputs/memory/trainval_full_v4_3d/memory_index.json \
  --out outputs/evaluation/navtest_full_3d
```

The new memory root reuses the original `memory_index.json` (hardlinked or
copied) and writes only 3D-fused clips under `fused_clips/`, so existing
retrieval, adapter training and evaluation code works unchanged. The pipeline
caches VGGT depth/confidence/cameras per visit and saves static clouds plus a
per-segment sidecar JSONL for inspection.

Pilot validation on the 30 highest-frequency high-repeat segments (`12` valid
visits, 54 prototypes, 817 navtest memory scenes) used all 12 visits per
segment instead of the old cap of 3; the mean effective visit count was 9.04
with mean 3D static mass 0.689. On the same 817 scenes the 3D-consensus memory
improved over the original fused memory on all three video metrics:
paired new-old PSNR `+0.013705` (SE `0.008508`, 431/372/14 wins/losses/ties),
SSIM `+0.000247` (SE `0.000190`, 408/395/14), LPIPS `-0.000362` (SE `0.000315`,
428/375/14); with respect to base the memory gains rose from
PSNR `+0.243546` to `+0.257251`, SSIM `+0.004997` to `+0.005244`, and LPIPS
`-0.014737` to `-0.015098`. Results and sidecars are under
`outputs/evaluation/navtest_high_repeat_3d_pilot/` and
`outputs/memory/trainval_full_v4_3d_pilot/`.

## Server environment

```bash
bash scripts/setup_server_env.sh
```

The script creates `/root/navsim_venvs/navsim_v1` with torch 2.5.1 + cu124,
nuplan-devkit v1.2 and the test dependencies, then prints the CUDA status. The
NAVSIM v1/v2 sources are expected under `third_party/SimWAM/{navsim,navsim_v2}`.

## Server sync

Code and results are produced on the AMAX server (SSH host alias `amax`, port
25901). Push local code and pull results back with:

```powershell
powershell -File scripts/sync_to_server.ps1 -RemoteHost amax
powershell -File scripts/sync_from_server.ps1 -What code
powershell -File scripts/sync_from_server.ps1 -What results
```

The server root defaults to `/opt/data/private/experiment`; override it with
`-RemoteRoot` or `RFWM_SERVER_ROOT`. Pull sync is server to local: same-name
files are overwritten and local `__pycache__` directories are removed. Push sync
is local to server: same-name files are overwritten.

## Quick start

```bash
pip install -e .
pytest tests -q
```

## NAVSIM v1 / v2

`dcrm/data` wraps the official NAVSIM `SceneLoader` for both versions. v1 and v2
both expose a package named `navsim`, so a process loads exactly one version;
run v1 and v2 commands in separate processes.

```bash
# v1 (default)
python scripts/build_clip_index.py --version v1 --split mini

# v2
python scripts/build_clip_index.py --version v2 --split navtest
```

Split names: v1 `mini`, `trainval`, `navtrain`, `navtest`; v2 `navtest`,
`navhard_two_stage`. `navtest` defaults to v1, so pass `--version v2` explicitly.
An optional `--scene-filter path/to/scene_filter.yaml` applies the official scene
filter. v2 PDM scoring is not implemented yet; the metric-cache index only
resolves tokens and cached payloads.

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
  heading (not a x/y delta heading) and reads the official metric cache, which
  `warm_pdm_cache.py` builds log-by-log so each map is loaded once per worker.

Two environment traps:

- `OMP_NUM_THREADS` must be set (the launcher uses 8). With 255 visible cores
  torch spawns 255 threads and a 1080p `to_tensor` takes 1.4 s instead of 17 ms,
  which makes the data loader, not the GPU, the bottleneck.
- The text context must be the official cached T5 prompt embedding
  (`NAVSIM_TEXT_EMBED_CACHE`, built by
  `third_party/SimWAM/scripts/precompute_navsim_text_embeds.py`). A zero context
  drops PDMS to 0.73-0.77 instead of ~0.90.

Token chunk filters must quote the tokens: OmegaConf reads an unquoted token such
as `02015675e4585611` as a float, and those scenes then silently disappear from
the dataset (21 scenes here).

### Released-checkpoint result (`navtest`, 12,146 / 12,146 scenes)

| Checkpoint | NC | DAC | EP | TTC | C | PDMS |
| --- | --- | --- | --- | --- | --- | --- |
| `SimWAM.pt` (supervised, step 44000), reproduced | 98.6 | 97.9 | 83.9 | 95.6 | 99.98 | **90.05** |
| Paper, "+ future-video supervision" (supervised) | 98.6 | 98.0 | 84.0 | 95.8 | 99.9 | 90.3 |
| Paper, "+ RL" (`SimWAM-RL.pt`, headline) | 98.5 | 99.1 | 86.5 | 96.1 | 99.8 | 91.9 |

ADE 0.575 m / FDE 1.376 m over the 9,466 scenes whose chunk summary was written.
`outputs/rfwm/results/official_navtest/` holds `summary_pdm.json`, the per-scene
`rows.jsonl` and the four chunk summaries.

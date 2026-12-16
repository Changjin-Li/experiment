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
  - 3D-consensus memory bank: `outputs/memory/trainval_3d`
  - video evaluation: `outputs/evaluation/navtest_video`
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
into an eight-step ego-frame trajectory prior normalized with SimWAM's official
`norm_odo` bounds, and initializes the action flow latent as
`x_sigma0 = beta * prior + (1 - beta) * eps` with `sigma0 = 1 - beta`.
SimWAM's action-only inference is otherwise unchanged (isolated attention and
prefill from the condition frame).

```bash
# memory-conditioned action predictions for the full navtest split
python scripts/eval_memory_action.py --config configs/evaluation/eval_action.yaml
# official NAVSIM PDMS scorer over all 12,146 predictions
python scripts/score_official_pdm.py \
  --eval-dir outputs/evaluation/navtest_action --workers 8
```

## 3D-consensus multi-visit memory fusion

High-repeat route segments store many visits, but the base structure fusion uses
at most three visits and weights them only by latent residuals. `dcrm/memory3d`
adds a 3D-reconstruction consensus stage:

- `dcrm.memory3d.reconstruction` runs frozen VGGT on sampled frames of every
  visit, aligns the predicted cameras/depth to the known ego trajectory with a
  similarity transform, and builds metric point clouds in the canonical segment
  frame;
- `dcrm.memory3d.consensus` voxelizes all visits together, keeps voxels observed
  by multiple distinct visits, and projects per-point 3D static support into
  per-visit `[T, h, w]` latent support maps;
- `dcrm.memory3d.fusion` combines all selected visits with 3D-support weights,
  robust per-element reweighting, effective-visit confidence, and prototype
  appearance weighting before the spectral prototype blend.

High-repeat construction improvements on top of the first prototype:

- the memory builder keeps up to 24 visits per segment, clusters prototypes from
  up to 12 visual candidates, stores prototype cluster members, and samples
  structure visits across traversal time;
- VGGT depth/intrinsics are combined with the known ego trajectory in a hybrid
  unprojection mode, per-point depth confidence weights voxel consensus, and the
  number of required supporting visits scales with the number of visits;
- per-visit static maps are separated from observed-coverage maps so dynamic
  conflicts are suppressed without suppressing unobserved regions, and only the
  low radial bands are updated by 3D structure while high-frequency appearance
  stays anchored to the prototype;
- prototype member lists and a sharper appearance weighting reduce mixing
  between appearance modes;
- `dcrm.memory3d.alignment` builds a dense static geometry source from all
  consensus-supported visit points, renders it into the prototype's 9-frame
  camera trajectory on a finer grid (`alignment_scale=2`, e.g. `48x84` for a
  `24x42` latent grid), and reprojects each visit with bilinear latent sampling
  per target cell (`view_alignment: 1`; experimental and disabled by default);
- `dcrm.memory3d.rgbd` samples RGB colors for consensus-supported static points
  from source visit frames, aggregates them into a weighted colored voxel
  surface (`rgbd_voxel_size`), z-buffer renders the surface into the prototype's
  9-frame trajectory at configurable resolution (`rgbd_render_scale`), fills
  holes with a multi-resolution pyramid, encodes the rendered clip with the
  frozen VAE, and fuses it with the prototype latent (`static_render: 1`;
  experimental and disabled by default);
- `dcrm.memory3d.surfel` implements uncertainty-aware surfel feature fusion
  (`surfel_fusion: 1`, experimental and disabled by default): each visit's
  VGGT points are aggregated into latent-cell surfels with confidence-weighted
  positions, spatial plus measurement variance, quality and latent features;
  surfels of prototype-member visits are clustered on a canonical voxel grid
  and fused with inverse-variance appearance weights and robust Mahalanobis
  reweighting; the fused surfels are projected into the prototype's latent
  camera trajectory with z-buffer depth gating and Gaussian depth weighting,
  then blended into the prototype low-frequency bands;
- `dcrm.memory3d.visibility` implements visibility/free-space constrained
  multi-visit consistency (`visibility_consensus: 1`, experimental and disabled
  by default): every visit z-buffers its point cloud into per-camera depth maps,
  every occupied voxel is projected into those maps to separate surface
  support, free-space conflict, occlusion and unknown observations, voxels need
  enough supported visits and few free-space conflicts to stay static, and
  cross-visit centroid dispersion plus per-point distance to the robust voxel
  centroid down-weight depth-error outliers in the static maps;
- `dcrm.memory3d.attention` implements geometry-conditioned cross-visit latent
  attention fusion (`attention_fusion: 1`, experimental and disabled by
  default): a small per-cell attention module combines low-frequency latent
  features with static/observed geometry channels and visit appearance/quality
  scalars to mix visit structures and estimate confidence, and is trained
  self-supervised with leave-one-visit-out reconstruction by
  `scripts/train_attention_fusion.py` using samples exported from the 3D
  pipeline (`export_attention_dir`);
- `dcrm.memory3d.static_memory` implements static-scene memory extraction
  (`static_memory: 1`, experimental and disabled by default): visibility
  consensus zeroes dynamic/conflicting VGGT points before surfel aggregation,
  static surfels are fused in the shared canonical 3D frame (aligning residual
  lateral/yaw offsets between visits) and rendered into the prototype camera
  view, and the rendered latent replaces only geometrically supported cells of
  the prototype while producing a per-cell static reliability map. The fused
  clip stores this reliability map, and `eval_memory_injection.py` passes it
  into the adapter so both the initialization weight `beta * reliability` and
  the spectral guidance are suppressed where no static memory exists.

```bash
# high-repeat segments -> fused clips mirroring the original memory index
python -m dcrm.memory3d.pipeline --config configs/memory/build_3d.yaml
# evaluate video metrics with the 3D memory root
python scripts/eval_memory_injection.py \
  --config configs/evaluation/eval_video.yaml \
  --memory outputs/memory/trainval_3d/memory_index.json \
  --out outputs/evaluation/navtest_video_3d
# optional: export attention samples, train the geometry attention fusion module
python -m dcrm.memory3d.pipeline --config configs/memory/build_3d.yaml \
  --visibility-consensus 1 \
  --export-attention-dir outputs/memory/trainval_3d_attention_samples
python scripts/train_attention_fusion.py \
  --config configs/memory/train_attention.yaml
```

The 3D memory root reuses the base `memory_index.json` (hardlinked or copied)
and writes only 3D-fused clips under `fused_clips/`, so retrieval, adapter
training and evaluation code works unchanged. The pipeline caches VGGT
depth/confidence/cameras per visit and saves static clouds plus a per-segment
sidecar JSONL for inspection.

The full trainval memory bank was rebuilt with the updated configuration:
49,396 visits and 14,600 prototypes (previously 40,210 visits and 11,942
prototypes). Pilot validation processed 30 high-repeat segments from this bank:
mean 20.97 visits reconstructed per segment (range 13-24), 83 prototypes with
prototype-member filtering (mean 9.72 matched members), mean voxel threshold
5.5 supporting visits, and mean fusion confidence 0.7635.

On a 273-scene subset of the same pilot scenes (269 with an active memory
match), the rebuilt base memory already improved over the video baseline
(PSNR `19.1828 → 19.4910`, SSIM `0.54569 → 0.55188`, LPIPS
`0.28958 → 0.27382`). The 3D-consensus memory remained slightly below the
rebuilt base fused memory on this subset:

- PSNR: `-0.003634` (SE `0.004301`, 128/113/32 wins/losses/ties)
- SSIM: `-0.000176` (SE `0.000108`, 123/118/32)
- LPIPS: `+0.000341` (SE `0.000168`, 112/129/32)

The prototype-view alignment prototype was evaluated on the same 273 scenes in
two variants. The latent-grid variant (target coverage `0.99`, warp coverage
`0.89`) scored PSNR `-0.0088` (SE `0.0082`) vs the previous 3D fusion. Switching
to dense consensus-supported geometry (capped at 400k points), a `48x84` render
grid and bilinear per-cell sampling gave target coverage `0.802` and warp
coverage `0.760`, and PSNR `-0.0113` vs the previous 3D fusion
(`-0.0025` vs the latent-grid variant, SE `0.0030`), SSIM `-0.00026` and LPIPS
`+0.00039`. Alignment therefore remains disabled by default; the limiting
factor appears to be geometry/occlusion accuracy and latent feature
correspondence rather than render resolution alone.

The RGB-D voxel-surface render path was also evaluated on the same 273 scenes:
mean colored static points `369,498`, surface voxels `124,801`, render coverage
`0.45`, latent coverage `0.446` (`rgbd_render_scale=2`, `rgbd_voxel_size=0.15`).
It scored PSNR `-0.0083` (SE `0.0096`) vs the previous 3D fusion, SSIM
`-0.00019`, LPIPS `+0.00048`; relative to the rebuilt base memory it scored
PSNR `-0.0119`, SSIM `-0.00037`, LPIPS `+0.00082`. This path also stays
disabled by default (`static_render: 0`); its main remaining loss is the hole
filling / synthetic appearance mismatch against the frozen adapter prior.

The uncertainty-aware surfel fusion path was evaluated on the same 30-segment
pilot and 273 scenes (83 prototypes, mean selected visits `9.72`, latent
coverage `0.910`, mean confidence `0.460`, mean visit support `1.269`, average
fused surfels `17,699` per prototype). It scored PSNR `19.4804`, SSIM `0.55144`
and LPIPS `0.27453`; paired against the rebuilt base memory it scored PSNR
`-0.0106` (SE `0.0096`, 116/125/32 wins/losses/ties), SSIM `-0.00044` and
LPIPS `+0.00070`. It remains disabled by default (`surfel_fusion: 0`) and its
results and sidecars are under
`outputs/evaluation/navtest_video_3d_surfel_pilot/` and
`outputs/memory/trainval_3d_surfel_pilot/`.

The visibility/free-space consensus path was evaluated on the same 30-segment
pilot and 273 scenes (83 prototypes, mean selected visits `9.72`, `42.4%` static
voxel fraction, mean visibility confidence `0.824`, mean free-space conflicts
`3.10` per voxel, mean occluded visits `9.45`, `37,257` voxels rejected by
visibility constraints, mean static map mass `0.414`, fusion confidence
`0.760`). It scored PSNR `19.4889`, SSIM `0.55175` and LPIPS `0.27419`; paired
against the rebuilt base memory it scored PSNR `-0.0022` (SE `0.0041`,
129/112/32 wins/losses/ties), SSIM `-0.00014` and LPIPS `+0.00036`. This is the
closest 3D variant to the rebuilt base memory so far, but it still trails it
slightly and stays disabled by default (`visibility_consensus: 0`). Results and
sidecars are under `outputs/evaluation/navtest_video_3d_visibility_pilot/` and
`outputs/memory/trainval_3d_visibility_pilot/`.

The geometry-conditioned attention fusion path was trained on the 30-segment
pilot samples (83 prototypes, `9,697` parameters, 80 epochs) and evaluated on
the same 273 scenes together with the visibility consensus geometry. The
learned attention stayed close to uniform (mean normalized entropy `0.990`,
mean max attention `0.230`, fusion confidence `0.774`) and it scored PSNR
`19.4808`, SSIM `0.55155`, LPIPS `0.27443`; paired against the rebuilt base
memory it scored PSNR `-0.0102` (SE `0.0066`, 116/125/32 wins/losses/ties),
SSIM `-0.00034`, LPIPS `+0.00061`. It therefore also stays disabled by default
(`attention_fusion: 0`); artifacts are under
`outputs/evaluation/navtest_video_3d_attention_pilot/`,
`outputs/memory/trainval_3d_attention_pilot/` and
`outputs/injection/train_3d_attention/`.

The rebuilt memory bank is at `outputs/memory/trainval/`; validation results
and sidecars are under `outputs/evaluation/navtest_video_3d_pilot/` and
`outputs/memory/trainval_3d_pilot/`.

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

# RF-WM: Route-Familiarity World Models

RF-WM studies a human-like capability for rollout-based world models: after
repeatedly traversing the same place, the model should **decide faster and
better** by consolidating experience into a route prior, instead of imagining
every frame from scratch.

## Idea in one paragraph

Episodic memory injection makes a rollout more consistent only where the past is
predictive, and that region has little planning headroom. Human route
familiarity is different: it is a *consolidated* place-level schema that enables
recognition-primed, few-step imagination. RF-WM implements it as a **schema
memory prior**: a decision-theoretic gate maps scenario statistics to a strength
candidate (including exact abstention) and a low-rank memory correction, and the
frozen world model is guided toward the remembered clip after each Euler step
through the shared operator in `dcrm/rfwm/injection/delivery.py`. The current
frame is still pinned as latent frame 0, so the gate only supplies the future
prior. The remembered clip can be retimed onto the planner's own route and only
its coarse spatial structure is kept; the current status, caveats and numbers are
recorded in `docs/RF-WM-Implementation.md`.

## Repository layout

```text
dcrm/                      # installable package
  paths.py                 # every path, env-overridable
  data/                    # NAVSIM v1/v2 interface (official SceneLoader)
  eval/                    # ADE / FDE, latent and decoded-frame video metrics
  experiments/             # VAE clip encoding, provenance, YAML presets
  host/                    # frozen SimWAM host
  rollout/                 # video / action rollout primitives
  rfwm/                    # route unit, conformal control, memory injection
data/                      # dataset downloader (ops script, not imported)
scripts/                   # main pipeline entry points only
configs/                   # experiment presets (YAML)
experiment/                # side studies and diagnostics (not main pipeline)
tests/                     # unit tests
docs/                      # design notes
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
| `RFWM_CACHE_ROOT` | `<data parent>/rfwm_cache` | latents, video memory, assets |
| `RFWM_OUTPUTS_ROOT` | `<repo>/outputs` | clip and place indexes |
| `RFWM_RESULTS_ROOT` | `<repo>/outputs/rfwm/results` | evaluation JSONs |
| `SIMWAM_ROOT` | `<repo>/third_party/SimWAM` | SimWAM and NAVSIM devkits |
| `SIMWAM_CHECKPOINT` | `<cache>/simwam_ckpt/SimWAM.pt` | frozen SimWAM checkpoint |
| `RFWM_PROJECT_ROOT` | repo root | code root |

On the AMAX server both code and data live under `/opt/data/private`:

```bash
export NAVSIM_DATA_ROOT=/opt/data/private/navsim_workspace/dataset
export RFWM_CACHE_ROOT=/opt/data/private/navsim_workspace/rfwm_cache
```

## Artifacts policy

- `outputs/` is git-ignored and only keeps small results under
  `outputs/rfwm/results`; indexes and encoded latents belong on the data disk
  (`RFWM_CACHE_ROOT`), not in the repository.
- On a local workstation the large artifacts moved out of the repository live in
  `~/.cache/rfwm`; set `RFWM_CACHE_ROOT` there when running locally.
- Formal runs write to `outputs/rfwm/results/<experiment>/<date>/` and are
  pulled back with `sync_from_server.ps1 -What results`.
- Smoke / validation runs write to `/tmp/navsim_smoke/<name>/` on the server and
  are deleted once the numbers are read.

## Reproducibility

- Result files written through `dcrm.experiments.provenance.save_json` carry a
  `meta` block with the git commit (and dirty flag), python/torch/CUDA versions,
  the full config and the split size (logs / sensor directories).
- `dcrm.experiments.config` merges a YAML preset into an argparse parser, so a
  script can accept `--config path/to/preset.yaml` and explicit CLI flags still
  override YAML values. Presets live in `configs/schema_gate/`; every experiment
  script prints the resolved configuration into its run log.

## Dataset preparation

The platform has no NAVSIM data and `huggingface.co` is unreachable from the
lab network, so the downloader supports a ModelScope mirror:

```bash
python data/download_navsim.py --split trainval navtrain test navhard_two_stage maps \
  --source modelscope --cameras cam_f0 --extract-jobs 16 --keep-downloads
```

`--cameras cam_f0` keeps only the front camera used by RF-WM (about 8x less
extracted data); `maps` is mandatory because the devkit builds a map API for
every scene. Use `--list` to inspect the archive plan before downloading.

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

# 1. indexes and memory bank (server; one pass per split)
python scripts/build_clip_index.py --split trainval
python scripts/build_place_index.py --split trainval
python scripts/encode_place_visits.py --split trainval

# 2. static revisits and the training pairs
python scripts/build_schema_pairs.py \
  --out outputs/rfwm/data/schema_pairs_trainval_mem-trainval.json

# 3. train the policy gate, then compare on the test split
python scripts/train_schema_gate.py --config configs/schema_gate/train.yaml
python scripts/eval_schema_init.py --config configs/schema_gate/eval.yaml
```

Evaluation presets: `configs/schema_gate/eval.yaml` (head-to-head / paired
comparison), `configs/schema_gate/eval_pair.yaml` (compact paired run),
`configs/schema_gate/eval_video_navtest.yaml` (full-split navtest video
evaluation), and `configs/schema_gate/ablate_schedule.yaml` (delivery-schedule
ablation).

For the test split, point `build_schema_pairs.py --target-split test
--memory-split trainval` at the same bank: a test visit is initialised from the
*training* visit of the same grid place, so the gate never sees its own future.

The first question is still whether the data contains enough repeated places:
`build_place_index.py` reports `places_ge2`, `places_ge3`, `places_ge5`.

## NAVSIM v1 / v2

`dcrm/data` wraps the official NAVSIM `SceneLoader` for both versions. v1 and v2
both expose a package named `navsim`, so a process loads exactly one version;
run v1 and v2 commands in separate processes.

```bash
# v1 (default)
python scripts/build_clip_index.py --version v1 --split mini
python scripts/place_exposure_stats.py --version v1 --split trainval

# v2
python scripts/build_clip_index.py --version v2 --split navtest
python scripts/place_exposure_stats.py --version v2 --split navhard_two_stage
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

## Memory-gated action prior

The released mask is `isolated`: action tokens never see future video tokens, so a
memory injected into the video rollout cannot change the plan. The remembered visit
therefore enters the *action* sampler as its start state,

    x = lambda * a_mem + (1 - lambda) * eps,   start_sigma = 1 - lambda,

with `a_mem` the remembered visit's real 4 s future re-anchored in the target ego
frame. Everything else stays the released planner (same checkpoint, 20 steps,
seed 0, same frame and 8-D ego state), so a gated scene differs from the base run
only in the start state.

```bash
python experiment/build_action_pairs.py --mode eval --split navtest ...  # 11,273 scenes with a memory
python experiment/build_action_pairs.py --mode train --split trainval ... # 1,274 pairs
python experiment/train_action_gate.py --pairs ... --out outputs/rfwm/results/action_gate/train
python experiment/eval_action_gate_pdm.py --pairs ... --checkpoint ... --out ...
python scripts/score_official_pdm.py --eval-dir ...
python scripts/compare_pdm_rows.py --left <gate> --right outputs/official_eval/navtest
```

`dcrm/rollout/action.py` reproduces `SimWAM.infer_action` at `strength=0` to
1e-6 m (checked on navtest scenes), which is what makes the comparison exact.

### Result (`navtest`, the 11,273 scenes that have a remembered visit)

| | NC | DAC | EP | TTC | C | PDMS |
| --- | --- | --- | --- | --- | --- | --- |
| base (`SimWAM.pt`, official route) | 98.53 | 97.97 | 84.08 | 95.55 | 99.99 | 0.9014 |
| gate, `lambda` mean 0.062 (median 0.021) | 98.53 | 98.04 | 84.22 | 95.57 | 99.98 | **0.9025** |
| paired delta (n=11,273) | +0.0000 | +0.0007 | +0.0014 | +0.0003 | -0.0001 | **+0.0011** (se 0.0005; 4,785 wins / 2,572 losses / 3,916 ties) |

The effect is real but tiny (+0.11 PDMS points): the gate mostly abstains on
cross-split memories, whose trajectory error is ~15x the base error
(`e_mem` median 0.0275 vs `e_base` 0.0016 in normalised units), so `lambda` sits at
0.02 for 71% of the scenes. Two controls say the ceiling is low: the per-scene
grid `E(lambda)` is flat (0.003249 at `lambda=0` to 0.003226 at 0.7, paired
difference -2.4e-5 with se 2.7e-5 over 120 training pairs), and a fixed
`lambda=0.3` on a 300-scene test slice gives +0.13 PDMS points (se 0.57), i.e. the
same order as the gate. A memory prior at the flow start changes the sampled
trajectory by ~0.13 m, which is below what PDMS resolves.

Training summary (`outputs/rfwm/results/action_gate/train/summary.json`): 1,274
trainval pairs, 17,794 parameters, `lambda` mean 0.125 on trainval, learned
log-variances correlate 0.87 with the memory error and 0.33 with the base error.

## Status

- **Core package**: `dcrm/rfwm` (numpy-first, unit-tested) holds the place unit,
  scenario descriptor, split-conformal risk control, policy gate, delivery
  operator, appearance preparation and geometry alignment. `dcrm/rollout` holds
  the frozen video and action rollout primitives; `dcrm/host` loads SimWAM.
- **Video memory branch (current)**: `dcrm/rfwm/injection/policy.py`
  (`PolicyGate`) maps the 9-D scenario descriptor to a strength grid including
  exact abstention and a low-rank correction `delta`;
  `dcrm/rfwm/injection/delivery.py` (`denoise_with_memory`) is the shared
  operator used for label generation, training and evaluation; the frozen DiT
  runs in `dcrm/rollout/video.py`. `dcrm/rfwm/injection/gate.py` is the older
  inverse-variance gate kept only for the action prior.
- **Policy gate result (56-place test set, 310 trainval pairs)**: latent rel-L2
  `guide@4` 0.5927 vs `base@4` 0.6263 (-0.0336, se 0.0030, 54/56 wins); decoded
  PSNR 19.57 vs 19.10, SSIM 0.639 vs 0.620, warp 10.50 vs 11.83. On the 44 scenes
  with a memory, PSNR improves +0.303 (40/44 wins) and SSIM +0.005, but **LPIPS
  degrades +0.026 (0/44 wins)**; this perceptual trade-off is unresolved.
- **Delivery schedule**: configs currently use the `budget` schedule, but the
  ablation on the 56-place test set (`experiment/ablate_injection_schedule.py`,
  `configs/schema_gate/ablate_schedule.yaml`) shows `constant` per-step guidance
  is stronger at fixed strength 0.3: rel-L2 0.5843 vs 0.6075, PSNR +0.429 vs
  +0.263. Switching or re-calibrating the gate under `constant` is an open
  decision. Both schedules still degrade LPIPS relative to the base rollout.
- **Full-split navtest video evaluation**: the run with the older `train_all`
  checkpoint (12,146 scenes, 11,273 with memory) degraded PSNR -0.134, SSIM
  -0.012 and LPIPS +0.089. The `PolicyGate` full-split run is pending; use
  `experiment/eval_video_gate_navtest.py --config
  configs/schema_gate/eval_video_navtest.yaml`.
- **Earlier evidence kept reproducible**: mechanism diagnostic
  (`experiment/diag_memory_mechanism.py`), clip alignment and plan-guided
  retiming (`experiment/align_memory_clip.py`,
  `experiment/plan_target_tracks.py`), low-pass appearance preparation
  (`dcrm/rfwm/injection/appearance.py`). Before the policy gate, low-passed
  `guide@4` reached rel-L2 0.5863 vs base 0.6263 (-0.0400, se 0.0045, 53/56
  wins). Full-data bank supports 636 pairs over 318 places.
- **Action-prior branch**: `experiment/build_action_pairs.py`,
  `experiment/train_action_gate.py`, `experiment/eval_action_gate_pdm.py`;
  paired PDMS +0.0011 (se 0.0005), a real but very small effect.
- **VGGT static-memory prototype (exploratory)**: `experiment/static_memory_vggt.py`
  and `experiment/eval_static_memory_quality.py` fuse multiple visits into a
  static 3D memory; it currently trails a single remembered clip on PSNR, SSIM
  and LPIPS, so it is not part of the main pipeline.
- `experiment/` holds the side studies and diagnostics only; obsolete one-off
  scripts and retired rollout paths were removed so the main pipeline is
  `dcrm/` + `scripts/` + `configs/`.

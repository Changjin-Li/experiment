# RF-WM: Route-Familiarity World Models

RF-WM studies a human-like capability for rollout-based world models: after
repeatedly traversing the same place, the model should **decide faster and
better** by consolidating experience into a route prior, instead of imagining
every frame from scratch.

## Idea in one paragraph

Episodic memory injection makes a rollout more consistent only where the past is
predictive, and that region has little planning headroom. Human route
familiarity is different: it is a *consolidated* place-level schema that enables
recognition-primed, few-step imagination. RF-WM implements it as a **static
schema initialisation**: a gate maps place-level statistics to an injection
strength and a low-rank memory correction, and the frozen world model starts its
rollout from `lambda (m + delta) + (1 - lambda) eps` instead of pure noise, with
`lambda = 1 / (1 + s^2)` derived from the predicted memory error. The current
frame is still pinned as latent frame 0, so the gate only supplies the future
prior. The same strength can be re-applied after every Euler step
(`memory_guidance`) instead of only at the start state, the remembered clip is
retimed onto the planner's own route, and only its coarse spatial structure is
kept; all three are measured in `docs/RF-WM-Implementation.md`.

## Repository layout

```text
dcrm/                      # installable package
  paths.py                 # every path, env-overridable
  data/                    # NAVSIM v1/v2 interface (official SceneLoader)
  eval/                    # ADE / FDE, latent and decoded-frame video metrics
  experiments/             # VAE clip encoding, provenance, YAML presets
  host/                    # frozen SimWAM host
  rollout/                 # video / joint rollout primitives
  rfwm/                    # route unit, conformal control, schema injection
data/                      # dataset downloader (ops script, not imported)
scripts/                   # runnable entry points only
configs/                   # experiment presets (YAML)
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

Code and results are produced on the AMAX server. Pull them back locally with:

```powershell
powershell -File scripts/sync_from_server.ps1 -What code
powershell -File scripts/sync_from_server.ps1 -What results
```

The server root defaults to `/opt/data/private/experiment`; override it with
`-RemoteRoot` or `RFWM_SERVER_ROOT`. Sync is server to local: same-name files are
overwritten and local `__pycache__` directories are removed.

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
  --out outputs/rfwm/data/schema_pairs_trainval.json

# 3. train the schema gate, then compare on the test split
python scripts/train_schema_gate.py --config configs/schema_gate/train.yaml
python scripts/eval_schema_init.py --config configs/schema_gate/eval.yaml
```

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
  (`NAVSIM_TEXT_EMBED_CACHE`, built by `scripts/precompute_navsim_text_embeds.py`).
  A zero context drops PDMS to 0.73-0.77 instead of ~0.90.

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

- Core package: `dcrm/rfwm` (numpy-first, unit-tested): place unit, static
  schema descriptor, split-conformal risk control.
- Memory initialisation: `dcrm/rfwm/injection/gate.py` maps 10 place-level
  static features to an injection strength and a low-rank latent correction;
  `dcrm/rollout/video.py` runs the frozen DiT from the resulting noise level and
  also provides `memory_guidance`, the per-step form of the same prior.
  `dcrm/rfwm/injection/geometry.py` holds the ego-track, arc-length retiming and
  road-plane homography used to align a remembered clip with the current visit.
- Scripts: clip index, place index, memory bank, pairs, gate training and the
  test-set comparison (`train_schema_gate.py`, `eval_schema_init.py`), which
  reports the start-state (`gate@K`) and the per-step (`guide@K`) delivery of the
  same gate: on the 56-place test set `guide@4` rel-L2 is 0.6123 against 0.6263
  for the base model (-0.0140, se 0.0058, 33/56 wins) and 0.6208 for `gate@4`.
  Retiming the memory clips onto each target's planner waypoints
  (`experiment/align_memory_clip.py --target plan`) takes it to 0.6096
  (-0.0167, se 0.0053) with `base@4` unchanged, and `--memory-appearance lowpass4`
  takes it to 0.5863 (see the appearance bullet below).
- `experiment/` holds the side studies and diagnostics that are not part of the
  pipeline: the action-side memory prior (`build_action_pairs.py`,
  `train_action_gate.py`, `eval_action_gate_pdm.py`), the mechanism diagnostics
  (`diag_memory_mechanism.py`) and retired scripts under `experiment/legacy/`.
- Mechanism diagnostic (P0, 310 trainval pairs): step-wise guidance toward the
  real future reaches 0.069 normalised error against 0.395 for the base rollout,
  while the same guidance fed the real memory clip only reaches 0.369 and loses
  its gain as the weight grows. The injection mechanism is not the limit; the
  memory clip is (see `docs/RF-WM-Implementation.md`).
- Memory alignment (P1, `experiment/align_memory_clip.py`): retiming the clip by
  arc length cuts the pixel error 9.1% (289/310 wins) and the latent memory error
  1.9%; re-projecting into the target viewpoint adds a further 0.9% on top of
  retiming but is useless on its own. With the aligned bank the start-state
  injection turns from harmful (+0.0057) to useful (-0.0118) and the guided gain
  grows from -0.0259 to -0.0334.
- Plan-guided alignment (P1b, `experiment/plan_target_tracks.py`): the frozen
  planner's own 8 waypoints land 1.61 m from the real endpoint after 32 m, and
  retiming onto them recovers 90% of the oracle gain on the memory error
  (-0.0080 of -0.0089) and lifts the guided gain from -0.0259 to -0.0292. The
  oracle ceiling is a 29% stronger gain, because most of the memory mismatch is
  appearance, not pose.
- Appearance (P2, `dcrm/rfwm/injection/appearance.py`): low-passing the remembered
  clip (area-downsample 4x, upsample back) cuts its error 41% and strengthens the
  guided gain 74% (-0.029 -> -0.051, 299/310 records); per-channel moment matching
  adds almost nothing and hurts on top of the low-pass. On the 56-place test set
  `guide@4` with a low-passed clip is 0.5863 against 0.6263 for the base model
  (-0.0400, se 0.0045, 53/56 wins), with or without plan retiming.
- Full-data retraining: the bank supports 636 pairs over 318 places (was 310/155).
  Two trainer defects are fixed on the way: the preference term was a constant
  (no gradient) and the gate initialised `lambda` at the clamp instead of 0.2.
  The retrained gate moves `gate@4` on the low-passed clip from 0.6118 to 0.6068
  and leaves `guide@4` where it was (0.5869, -0.0394, se 0.0043, 53/56 wins).
- Retired and removed from the tree: episodic / decision-conditioned memory, the
  alpha and video-bias gates, and the fixed-sigma initialisation without a
  learned correction.

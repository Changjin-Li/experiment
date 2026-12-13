# RF-WM: Route-Familiarity World Models

RF-WM studies a human-like capability for rollout-based world models: after
repeatedly traversing the same place, the model should **decide faster and
better** by consolidating experience into a route prior, instead of imagining
every frame from scratch.

## Idea in one paragraph

Episodic memory injection makes a rollout more consistent only where the past is
predictive, and that region has little planning headroom. Human route
familiarity is different: it is a *consolidated* place-level schema that enables
recognition-primed, few-step imagination and anticipatory hazard handling. RF-WM
implements this as a dual-system world model: a **fast path** (place prototype +
few denoising steps + optional residual adapter) on familiar places, and a
**slow path** (full rollout) elsewhere, with a conformal familiarity gate.

## Repository layout

```text
dcrm/                      # installable package
  paths.py                 # every path, env-overridable
  data/                    # NAVSIM v1/v2 interface (official SceneLoader)
  eval/                    # shared ADE / FDE and latent video metrics
  experiments/             # VAE clip encoding, provenance, YAML presets
  host/                    # frozen SimWAM host
  rollout/                 # KV / joint rollout primitives
  rfwm/                    # route / memory / familiarity / decision
data/                      # dataset downloader (ops script, not imported)
scripts/                   # runnable entry points only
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
  override YAML values. Presets land next to the experiment that first uses
  them; every evaluation script also prints its arguments into the run log.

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

# P0 on the data server (PATH defaults come from dcrm/paths.py)
python scripts/build_clip_index.py --version v1 --split trainval
python scripts/build_place_index.py --split trainval
python scripts/build_video_memory.py      # or encode_place_visits.py, both write a latent bank
python scripts/eval_place_unit.py --latent-dir "$RFWM_VIDEO_MEMORY"
```

`eval_place_unit.py` compares encoded future clips, so it needs one latent bank
on disk; `find_latent` accepts both bank layouts.

The first P0 question is whether the data contains enough repeated places:
`build_place_index.py` reports `places_ge2`, `places_ge3`, `places_ge5`. If the
counts are too low, use a coarser grid (larger `--cell-size`, fewer
`--heading-bins`) or switch to map-based matching.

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

## Status

- Core package: `dcrm/rfwm` (numpy-only, unit-tested): place unit, place
  memory, familiarity gate, conformal threshold, hazard prior, risk ranking.
- P0 scripts: clip index, place index, place-unit validation.
- Memory-conditioned rollout: `dcrm/rollout/kv.py` (video only) and
  `dcrm/rollout/joint.py` (video + action), measured by
  `scripts/eval_video_init.py` and `scripts/eval_joint_memory.py`.
- Retired and removed from the tree: episodic / decision-conditioned memory
  policy, the alpha and video-bias gates, and the fixed-sigma latent
  initialisation of the video ODE. Only the attention-context memory path is
  live.

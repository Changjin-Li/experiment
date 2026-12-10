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
dcrm/
  host.py, schema.py          # host contract
  host_simwam.py              # frozen SimWAM host
  rollout_kv.py, rollout_joint.py, video_adapter.py
  rfwm/
    route/                    # place ids, canonical frames, segmentation, viterbi
    memory/                   # place prototypes, outcome/hazard/maneuver stats
    familiarity/              # features, logistic gate, split conformal
    rollout/                  # prototype warm start, fast path
    decision/                 # hazard timing prior, CVaR risk ranking
scripts/                      # runnable entry points
  build_place_index.py        # P0: grid place index + exposure stats
  eval_place_unit.py          # P0: same-place vs different-place validation
  build_clip_index.py, build_video_memory.py, encode_place_visits.py, ...
  eval_*.py, train_*.py       # evaluation and training scripts
outputs/
  rfwm/data/                  # encoded latents + clip indexes (local copy)
  rfwm/results/               # evaluation JSONs and run logs
archive/old_idea/             # previous DCRM experiments (kept for reference)
archive/old_idea/scripts/     # previous experiment entry points
docs/RF-WM-Overview.md
docs/RF-WM-Implementation.md
docs/history/autonomy_log.md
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
python scripts/build_place_index.py
python scripts/eval_place_unit.py
```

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

- Core package: `dcrm/rfwm` (numpy-only, unit-tested).
- P0 scripts: place index + place-unit validation.
- Reusable SimWAM / data / PDM infrastructure retained from the previous work.
- The old decision-conditioned memory experiments are archived, not deleted.

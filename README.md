# MemWAM: Memory-Augmented World-Action Model

Memory-seeded latent initialization for the frozen SimWAM world-action model on
NAVSIM. The repository is organized into two layers:

- `memwam/` implements the model, memory construction and evaluation libraries;
- `scripts/` contains runnable data-preparation, training and evaluation entry
  points grouped by stage (`build/`, `train/`, `eval/`, `tools/`).

The current mainline has two branches:

- **Video branch (static-only memory).** A static-scene SSM memory bank is built
  from repeated trainval traversals with frozen VGGT reconstructions and 3D
  visibility/surfel fusion. A spectral-anchored memory initializer predicts the
  future latent spectral residual relative to the current frame and supplies the
  frozen SimWAM video rollout with a memory-weighted flow initial state.
- **Action branch (dynamic memory).** The frozen SimWAM action proposal is kept
  as the base. Dynamic memory from ego motion history and retrieved multimodal
  behaviour modes enters an action policy with familiarity-calibrated gating and
  bounded physical residuals. The latest full-navtest evaluation of this branch
  was negative; details and logs are recorded below.

## Repository layout

```text
memwam/
  __init__.py
  paths.py                 # env-overridable path resolution
  data/                    # NAVSIM dataset interface, clip index and metric cache
  eval/                    # metrics, official PDM pool and video metrics
  experiments/             # YAML config merging and result provenance
  host/                    # frozen SimWAM host wrapper
  memory/                  # layered route-memory construction and causal retrieval
  memory3d/                # VGGT static SSM posterior memory construction
  memflow/                 # current world-action memory architecture
    action_utils.py        # action-space normalization, schedules and retiming
    data.py                # joint dataset loaders and packed memmap cache
    flow_model.py          # MAC-Flow coupled video/action flow prior
    transformer.py         # dual-stream flow blocks and condition encoder
    spectral.py            # radial spatial-frequency band utilities
    spectral_initializer.py# one-step spectral memory initializer
    objectives.py          # flow matching and spectral initializer losses
    rollout.py             # frozen SimWAM video/action rollouts
    familiar_dynamic_memory.py # dynamic memory action policy
scripts/
  build/                   # clip index, route/3D memory, memflow dataset and action-memory builders
  train/                   # memflow and dynamic action memory training entry points
  eval/                    # memflow / dynamic action evaluation and official PDM scoring
  tools/                   # PDM cache warming and server environment setup
  sync_to_server.ps1       # push code and configs to the AMAX server
  sync_from_server.ps1     # pull code or results from the AMAX server
configs/
  memory/                  # route-memory, retrieval and 3D posterior memory presets
  memflow/                 # dataset, spectral/video, action-memory and evaluation presets
tests/                     # unit tests
data/                      # NAVSIM downloader (ops script)
third_party/               # SimWAM, VGGT and NAVSIM devkit sources
outputs/                   # local artifacts (git-ignored)
```

## Paths

All scripts resolve paths through `memwam/paths.py`; paths can be overridden
with environment variables so the same code runs on the lab server or a local
checkout.

| Variable | Default | Purpose |
|:--|:--|:--|
| `NAVSIM_DATA_ROOT` | `/opt/data/private/navsim_workspace/dataset` | NAVSIM data root |
| `NAVSIM_V2_DATA_ROOT` | same as `NAVSIM_DATA_ROOT` | second NAVSIM layout / navhard |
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

## Reproducibility and artifacts

- Scripts accept `--config configs/...yaml`; `memwam.experiments.config`
  merges YAML defaults into argparse so explicit CLI flags still override.
- Result JSON files written with `memwam.experiments.provenance.save_json`
  include git/runtime/config metadata.
- `outputs/` is git-ignored. Canonical current artifacts:
  - route-memory bank: `outputs/memory/trainval_layered`
  - static-scene SSM posterior memory: `outputs/memory/trainval_3d_ssm_posterior`
  - memflow joint records/targets: `outputs/memflow/joint_trainval.json`,
    `outputs/injection/targets_trainval`
  - memflow navtest records: `outputs/memflow/navtest_records.json`
  - baseline video/action rows: `outputs/baseline/navtest_{video,action}/rows.jsonl`
  - precomputed static action-feature caches consumed by the dynamic action
    memory policy: `outputs/injection/action_refiner/trainval_features.npz`,
    `outputs/evaluation/navtest_action_features.npz`
  - official predictions: `outputs/official_eval/navtest/pred_actions`
- Formal experiments must use the complete NAVSIM split (full navtest: 12,146
  scenes). Subsets are disposable smoke tests only and must be labelled as such.
- When an improvement experiment is negative, remove checkpoints, predictions,
  caches and summaries promptly and keep only logs.

## Dataset and memory construction

```bash
python data/download_navsim.py --split trainval navtrain test navhard_two_stage maps \
  --source modelscope --cameras cam_f0 --extract-jobs 16 --keep-downloads
python scripts/build/build_clip_index.py --split trainval
# behavior-aware layered route memory and causal retrieval
python scripts/build/build_memory.py --config configs/memory/build.yaml
python scripts/build/retrieve_memory.py --config configs/memory/retrieve.yaml
# VGGT static-scene SSM memory
python -m memwam.memory3d.pipeline --config configs/memory/build_3d.yaml
# full-trainval posterior bank: seed, list missing, shard, merge
python -m memwam.memory3d.merge seed \
  --source-root outputs/memory/trainval_3d_ssm_unified \
  --out-root outputs/memory/trainval_3d_ssm_posterior
python -m memwam.memory3d.merge list-missing \
  --out-root outputs/memory/trainval_3d_ssm_posterior
bash scripts/build/supervise_static_memory.sh
python -m memwam.memory3d.merge merge \
  --out-root outputs/memory/trainval_3d_ssm_posterior
```

## MAC-Flow and static video memory

`memwam/memflow/` implements the memory-anchored coupled video-action flow
prior and its spectral memory initializer. `build_memflow_dataset.py` builds
full-trainval joint records and cached target latents; `pack_cache.py` packs
records into local memmaps; `train_memflow.py` trains flow or spectral
initializers; `build_memflow_navtest.py` builds active navtest records from the
posterior memory bank; `evaluate_memflow.py` runs two-stage video/action
evaluation with the frozen SimWAM model and official PDMS scoring.

```bash
python scripts/build/build_memflow_dataset.py --config configs/memflow/build_dataset.yaml
python scripts/build/pack_cache.py --records outputs/memflow/joint_trainval.json \
  --out /tmp/memflow_packed
python scripts/train/train_memflow.py --config configs/memflow/train_joint.yaml \
  --packed-cache /tmp/memflow_packed
python scripts/train/train_memflow.py --config configs/memflow/train_spectral.yaml \
  --packed-cache /tmp/memflow_packed
python scripts/build/build_memflow_navtest.py --config configs/memflow/build_navtest.yaml
python scripts/eval/evaluate_memflow.py --config configs/memflow/eval_navtest.yaml
python scripts/eval/evaluate_memflow.py --config configs/memflow/eval_spectral.yaml
```

The spectral video initializer improves full-navtest video metrics
(`PSNR +0.0989`, `SSIM +0.00128`, `LPIPS -0.00697` on 12,146 scenes).

## Dynamic memory action policy

`memwam/memflow/familiar_dynamic_memory.py` keeps the frozen SimWAM action
proposal as its base and predicts bounded physical residuals from dynamic
memory: ego motion history, a kinematic anchor, retrieved multimodal behaviour
modes and a familiarity vector/gate. Its data pipeline builds ego-history
tokens, structured history priors, discrete prototype action memory and a
memory prior decoder with the scripts under `scripts/build/` and
`scripts/train/train_memory_prior_decoder.py`:

```bash
python scripts/build/build_history_tokens.py --split trainval \
  --index outputs/clip_index_trainval.json \
  --out outputs/memflow/history_tokens_trainval.npz
python scripts/build/build_history_tokens.py --split navtest \
  --index outputs/clip_index_test.json \
  --out outputs/memflow/history_tokens_navtest.npz
python scripts/build/build_structured_history_prior.py \
  --config configs/memflow/structured_history_prior.yaml
python scripts/build/build_discrete_action_memory.py \
  --config configs/memflow/discrete_action_memory.yaml
python scripts/train/train_memory_prior_decoder.py \
  --config configs/memflow/memory_prior_decoder.yaml
python scripts/train/train_familiar_dynamic_memory.py \
  --config configs/memflow/train_familiar_dynamic_memory.yaml
python scripts/eval/eval_familiar_dynamic_memory.py \
  --config configs/memflow/eval_familiar_dynamic_memory.yaml
```

Random seed `0`, log-disjoint trainval split: validation ADE improved
(`0.4731` vs base `0.5096`), but the full-navtest PDMS result was negative:

| Model | Full-navtest PDMS | Delta vs base (SE) |
| --- | ---: | ---: |
| Baseline `SimWAM.pt` | 0.90048 | - |
| Dynamic memory policy + geometric guard (2,550/5,992 applied) | 0.90000 | -0.000482 (0.000190) |

Memory-active subset delta is `-0.000977` (SE `0.000384`); applied subset delta
is `-0.002296`. EP improves slightly (`+0.000210` full), but rare TTC/DAC
regressions dominate. All checkpoints, predictions, rows and summaries were
cleaned; only logs remain at
`outputs/memflow/familiar_dynamic_memory/train.log` and
`outputs/evaluation/navtest_familiar_dynamic_memory/eval.log`. The main lesson
is that lower ADE plus familiarity gating is not sufficient for PDMS:
long-tail safety corrections need a PDM-aligned/counterfactual objective before
full-navtest evaluation.

## Official PDMS scoring

```bash
# score predictions with the official NAVSIM PDM scorer
python scripts/eval/score_official_pdm.py \
  --eval-dir outputs/evaluation/navtest_memflow_spectral --workers 10
# optional PDM cache warm-up
python scripts/tools/warm_pdm_cache.py --help
python scripts/tools/warm_trainval_pdm_cache.py --help
```

## Server environment and sync

The AMAX server code root is `/opt/data/private/experiment`; the NAVSIM
environment is `/root/navsim_venvs/navsim_v1/bin/python` and the usual launch
pattern is `PYTHONPATH=/opt/data/private/experiment`. Setup script:
`scripts/tools/setup_server_env.sh`.

`scripts/sync_to_server.ps1` pushes code and YAML configs (without outputs);
`scripts/sync_from_server.ps1 -What code|results` pulls code or selected
results back locally.

```powershell
powershell -File scripts/sync_to_server.ps1 -RemoteHost amax
powershell -File scripts/sync_from_server.ps1 -RemoteHost amax -What code
```

## Tests

```bash
python -m pytest tests -q
```

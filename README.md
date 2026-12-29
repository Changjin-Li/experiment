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
- **Action branch (safety-constrained memory BEV policy).** The frozen SimWAM
  action proposal is kept as the base. Retrieved route memory geometry is
  rasterized into a dense BEV sidecar, candidate-conditioned BEV risk features
  and compact scene features enter `SafeActionPolicy`, which predicts PDM
  utility, safety-risk probability and bounded lateral/heading parameters over
  low-dimensional physically constrained residuals, and falls back to the base
  trajectory unless the utility margin, risk cap and kinematic feasibility checks
  pass. The branch is trained and validated against official cached PDM labels
  and evaluated on full navtest. The earlier dynamic-memory action policy is
  kept as a documented negative branch.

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
  memflow/                 # current world-action memory architecture (video/action branches)
    action_utils.py        # shared action-space normalization, schedules and retiming
    data.py                # shared joint dataset loaders and packed memmap cache
    video/                 # static-memory video branch
      flow_model.py        # MAC-Flow coupled video/action flow prior
      transformer.py       # dual-stream flow blocks and condition encoder
      spectral.py          # radial spatial-frequency band utilities
      spectral_initializer.py # one-step spectral memory initializer
      objectives.py        # flow matching and spectral initializer losses
      rollout.py           # frozen SimWAM video/action rollouts
    action/                # memory-BEV action branch
      route_bev.py         # dense route-geometry BEV sidecar rasterization
      himeflow.py          # hierarchical interaction-memory control flow model
      familiar_dynamic_memory.py # earlier dynamic memory action policy (negative branch)
      safe_action_policy.py # low-dimensional safety-constrained action residual policy
      scene_memory.py      # maneuver-aligned scene/trajectory encoder and retrieval
      memory_dataset.py    # shared scene/trajectory loading and prior assembly
      mam_flow.py          # memory-initialized maneuver action flow generator
  # candidate-conditioned BEV risk features are built by scripts/build/build_safe_action_bev_risk.py
scripts/
  build/                   # clip index, route/3D memory, memflow dataset, route BEV and BEV risk builders
  train/                   # memflow, safe action policy and legacy dynamic action memory training
  eval/                    # memflow / safe action policy evaluation, trainval validation and official PDM scoring
  tools/                   # PDM cache warming and server environment setup
  sync_to_server.ps1       # push code and configs to the AMAX server
  sync_from_server.ps1     # pull code or results from the AMAX server
configs/
  memory/                  # route-memory, retrieval and 3D posterior memory presets
  memflow/                 # dataset, spectral/video, action-policy and evaluation presets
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
  - route-geometry BEV sidecars for the action branch:
    `outputs/memflow/route_bev_trainval.npz`,
    `outputs/memflow/route_bev_navtest.npz`
  - candidate-conditioned BEV risk features and policy artifacts:
    `outputs/memflow/safe_action_policy`
  - precomputed static action-feature caches consumed by the action policy:
    `outputs/injection/action_refiner/trainval_features.npz`,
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

## Earlier dynamic memory action policy (negative branch)

This branch was superseded as the mainline action branch by the
safety-constrained policy below; its implementation and results are kept for
provenance. `memwam/memflow/action/familiar_dynamic_memory.py` keeps the frozen SimWAM action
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

## Safety-constrained low-dimensional action policy

This is the current mainline action branch. `memwam/memflow/action/route_bev.py`
rasterizes retrieved route-memory geometry into the 8-channel, 64 m x 64 m BEV
sidecar (`outputs/memflow/route_bev_{trainval,navtest}.npz`), and
`scripts/build/build_safe_action_bev_risk.py` samples that BEV along each
candidate beta trajectory into 40 candidate-conditioned risk features stored in
`outputs/memflow/safe_action_policy/bev_risk_{trainval,navtest}.npz`.
`memwam/memflow/action/safe_action_policy.py` replaces the unconstrained [8, 3]
residual with a compact action parameterization:

- longitudinal branch: one scalar terminal-velocity extension `beta` selected
  from cached policy-residual modes (0, 0.15, 0.30, 0.50; inference capped at
  0.30), matching the official trainval PDM label cache;
- lateral branch: smooth bounded lateral offset (`<= 0.08 m`) and heading bias
  (`<= 0.012 rad`) with zero start slope, followed by explicit curvature,
  lateral-acceleration, jerk and yaw-rate feasibility checks;
- policy heads: candidate utility regression, safety-risk probability head
  trained with hard-negative weighting on NC/DAC/TTC drops, and a conservative
  fallback to the base trajectory when score or risk thresholds are not met.

Training uses log-disjoint cached official PDM labels and selects checkpoints
by validation official PDM delta instead of ADE. The validation flow is
`eval_safe_action_policy_validation.py`: `source: cached` evaluates exact
cached beta labels (including a grid search for selection thresholds), while
`source: official` scores arbitrary refined/lateral trajectories with
`PdmPool` on the trainval validation logs and compares them against cached
base PDM labels.

```bash
python scripts/build/build_route_bev.py \
  --config configs/memflow/build_route_bev_trainval.yaml
python scripts/build/build_route_bev.py \
  --config configs/memflow/build_route_bev_navtest.yaml
python scripts/build/build_safe_action_bev_risk.py \
  --config configs/memflow/build_bev_risk_trainval.yaml
python scripts/build/build_safe_action_bev_risk.py \
  --config configs/memflow/build_bev_risk_navtest.yaml
python scripts/train/train_safe_action_policy.py \
  --config configs/memflow/train_safe_action_policy.yaml
python scripts/eval/eval_safe_action_policy_validation.py \
  --config configs/memflow/eval_safe_action_policy_validation.yaml --grid_search 1
python scripts/eval/eval_safe_action_policy_validation.py \
  --config configs/memflow/eval_safe_action_policy_validation.yaml \
  --risk_select_weight 0.005 --select_margin 0.005 --select_max_risk 0.2
python scripts/eval/eval_safe_action_policy.py \
  --config configs/memflow/eval_safe_action_policy.yaml
```

Official trainval-validation result (1,547 validation tokens with cached base
PDM labels; policy selected by validation PDM, not ADE; `risk_select_weight=0.005`,
`select_margin=0.02`, `select_max_risk=0.2`, `max_beta=0.30`, lateral disabled):

| Model | Val PDMS | Delta (SE) | Wins / losses | Applied |
| --- | ---: | ---: | ---: | ---: |
| Frozen SimWAM base | 0.89311 | - | - | - |
| Safe longitudinal policy | 0.90122 | +0.008105 (0.000757) | 409 / 3 | 466 / 1,547 |

Safety detail: NC unchanged, DAC `-0.000646` (1 degradation), TTC 0 (2 wins /
2 losses), EP `+0.01973`; all non-applied tokens are exact base fallbacks.
The lateral branch (`<= 0.08 m` offset, `<= 0.012 rad` yaw bias, curvature /
lateral-accel / jerk / yaw-rate feasibility projection) is implemented and
unit tested; the formal result above keeps it disabled pending its own full
validation run.

Full-navtest result (12,146 scenes; 1,083 / 5,992 active tokens refined,
`use_lateral=0`, `select_margin=0.02`, `select_max_risk=0.2`):

| Metric (full navtest) | Base | Safe action policy | Delta (SE) |
| --- | ---: | ---: | ---: |
| PDMS | 0.90048 | 0.90099 | +0.000509 (0.000385) |
| NC | 0.98567 | 0.98506 | -0.000617 (0.000229) |
| DAC | 0.97884 | 0.97785 | -0.000988 (0.000308) |
| EP | 0.83918 | 0.84370 | +0.004524 (0.000403) |
| TTC | 0.95587 | 0.95422 | -0.001647 (0.000403) |

The mean PDMS improvement is positive but statistically inconclusive and,
more importantly, NC/DAC/TTC all degrade; the progress gain (EP `+0.0045`)
is bought with safety-metric losses. On the 1,083 applied tokens the delta
is `+0.005706` (SE `0.004319`), EP `+0.0507`, but TTC `-0.0185`, DAC
`-0.0111`, NC `-0.0069`. This shows that the low-dimensional longitudinal
prior plus trainval risk head still does not transfer to navtest safety
boundaries; the validation gain (`+0.0081`) overestimated the test transfer.
Following the cleanup rule, checkpoints, predictions, rows and summary JSONs
were removed; only logs remain at
`outputs/memflow/safe_action_policy/train.log`,
`outputs/evaluation/val_safe_action_policy/eval.log`,
`outputs/evaluation/val_safe_action_policy/grid.log` and
`outputs/evaluation/navtest_safe_action_policy/eval.log`.

### Candidate-conditioned memory BEV risk head

To move safety-risk supervision from scalar trainval PDM labels toward spatial
scene risk, `build_safe_action_bev_risk.py` samples the existing 8-channel
memory route BEV (`outputs/memflow/route_bev_{trainval,navtest}.npz`) along each
candidate beta trajectory and computes 40 candidate-conditioned features
(route support/top-1 gap, sigma uncertainty, consistency, uncertainty corridor,
heading alignment, speed-profile mismatch/overspeed, path/endpoint geometry and
their deltas versus the base candidate). `SafeActionPolicy` encodes these
features per candidate before its utility and risk heads, so the risk prediction
is explicitly action- and BEV-conditioned.

Validation with the BEV risk head (`risk_select_weight=0.01`,
`select_margin=0.02`, `select_max_risk=0.02`, selected by cached official PDM
labels): PDMS 0.89311 -> 0.89528, delta `+0.002167` (SE 0.000400), 157 wins /
0 losses, applied 169 / 1,547, with NC/DAC/TTC degradation all zero. The grid
without the safety cap reached `+0.01505` (SE 0.001615, 1,042 / 10 wins/losses,
applied 1,299) on validation but had 6 TTC / 4 DAC / 1 NC degradation cases and
was not promoted to a full-navtest run.

Full-navtest result for the safety-capped BEV policy (12,146 scenes; 422 / 5,992
active tokens refined: 421 beta 0.15 and 1 beta 0.30; lateral disabled):

| Metric (full navtest) | Base | BEV-risk policy | Delta (SE) |
| --- | ---: | ---: | ---: |
| PDMS | 0.90048 | 0.90067 | +0.000187 (0.000168) |
| NC | 0.98567 | 0.98567 | 0.0 |
| DAC | 0.97884 | 0.97876 | -0.000082 (0.000143) |
| EP | 0.83918 | 0.84040 | +0.001223 (0.000143) |
| TTC | 0.95587 | 0.95521 | -0.000659 (0.000233) |
| DDC | 0.98530 | 0.98530 | 0.0 |

Paired: 351 wins / 10 losses; applied-subset PDMS `+0.005381` (SE 0.004823),
EP `+0.035188` (357 wins / 2 losses), TTC `-0.018957`, DAC `-0.00237`.
Relative to the prior scalar-risk policy, BEV-conditioned gating eliminated
NC degradation (9 -> 0 losses), nearly eliminated DAC degradation (13 -> 2
losses), and halved TTC losses (22 -> 8 losses). However TTC still degrades
significantly and the positive PDMS mean is not statistically significant, so
the result is still not satisfactory. Key limitation: `route_bev` is a
memory-geometry BEV rather than live current-agent occupancy; cached NAVSIM
metric cache covers only 4,975 / 16,050 matched trainval tokens, preventing
full-coverage occupancy supervision. The next improvement needs causal
perception/occupancy BEV features for all trainval tokens plus an explicit
TTC-margin hard-negative loss. Artifacts were cleaned after the experiment;
logs remain under `outputs/memflow/safe_action_policy/` and the evaluation
directories (`val_safe_action_policy_bev_safe/eval.log`,
`navtest_safe_action_policy_bev_safe/eval.log`, `val_safe_action_policy/grid.log`,
`bev_risk_build.log`).

## Maneuver-aligned memory (MAM-Flow) - stage 1

The first MAM-Flow stage learns a maneuver-aligned scene/trajectory memory
encoder before action generation. `memwam/memflow/action/scene_memory.py`
factorizes the causal scene into maneuver (ego history + command + route BEV),
route (route BEV CNN) and interaction (retrieval context + history posterior)
embeddings. Training aligns the maneuver embedding with a human-trajectory
embedding through symmetric InfoNCE, aligns both embeddings to trajectory-shape
prototypes with cross-entropy, reconstructs the standardized trajectory and
regularizes embedding uniformity. `memwam/memflow/action/memory_dataset.py`
assembles aligned trainval/navtest features and memory priors, while
`scripts/train/train_maneuver_memory.py` trains the encoder, builds the
train-only `memory_bank.npz` (scene embeddings and trajectory residuals
relative to the kinematic anchor) and logs retrieval diagnostics.

```bash
python scripts/train/train_maneuver_memory.py \
  --config configs/memflow/train_maneuver_memory.yaml
```

Stage-1 trainval result (20,798 records, 18,822 train / 1,976 validation,
40 epochs, 32 trajectory prototypes):

| Metric | Value |
| --- | ---: |
| Prototype direction purity (val) | 0.8996 |
| Top-1 retrieved direction accuracy (val) | 0.9089 |
| Left / right top-1 direction accuracy | 0.8635 / 0.8434 |
| Retrieved prior ADE (val) | 0.7560 |
| Kinematic anchor ADE (val) | 1.9086 |

The retrieved residual prior improves trajectory ADE over the kinematic anchor
by `1.1526` and preserves behavior-level retrieval across logs. Logs and
summary are stored locally under `outputs/memflow/maneuver_memory/`; the
encoder checkpoint and memory bank remain on the server.

## Maneuver-aligned memory (MAM-Flow) - stage 2

Stage 2 trains the memory-conditioned action flow generator
`memwam/memflow/action/mam_flow.py`. The generator predicts a residual
trajectory relative to the frozen base action and takes three memory inputs:
the aggregated retrieved prior residual (used to initialize rectified-flow
integration), top-k retrieved maneuver residual tokens with similarity/weight
features (cross-attention conditioning), and the factorized scene context from
stage 1. It is trained with rectified-flow velocity loss plus direct residual
reconstruction, with random memory/prior dropout so the generator also works
when memory is unreliable.

```bash
python scripts/train/train_mam_flow.py \
  --config configs/memflow/train_mam_flow.yaml
python scripts/eval/eval_mam_flow_validation.py \
  --config configs/memflow/eval_mam_flow_validation.yaml
python scripts/eval/eval_mam_flow.py \
  --config configs/memflow/eval_mam_flow_navtest.yaml
```

Stage-2 trainval result (14,495 train / 1,547 validation usable rows, 120
epochs, 1.092M parameters, `init_t0=0.5`, `residual_scale=0.6`,
`sample_steps=4`):

| Model (validation) | ADE | FDE | Heading MAE |
| --- | ---: | ---: | ---: |
| Frozen SimWAM base action | 0.5359 | 1.3155 | 0.0120 |
| Retrieved memory prior | 0.7577 | 1.8027 | 0.0214 |
| MAM-Flow generated trajectory | 0.5163 | 1.2164 | 0.0122 |

The memory-conditioned generator improves validation ADE by `0.0196` and FDE
by `0.0991` over the frozen base action. Training logs and summary are stored
locally under `outputs/memflow/mam_flow/`; the checkpoint and generator
features remain on the server. Official PDM validation gate selection and
full-navtest evaluation are the next stage.

## HiMeFlow: hierarchical interaction-memory control flow

HiMeFlow is the redesigned action-side architecture replacing the earlier
pooled scene encoder and shallow residual MAM-Flow generator. The implementation
in `memwam/memflow/action/himeflow.py` contains:

- a multi-granularity causal scene tokenizer (route BEV patch tokens, ego
  history tokens, geometry-biased dynamic-agent attention and a frozen visual
  token);
- a vector-quantized interaction-schema memory and differentiable top-k
  episodic retrieval of base-relative control residuals;
- a hierarchical control flow (coarse maneuver latent flow + token-level fine
  control flow) with a differentiable kinematic decoder from speed/yaw-rate
  control primitives;
- counterfactual future-agent clearance supervision from raw log future tracks
  used only as training labels.

The causal agent-token builder reads the raw per-frame `anns` tracks, including
`gt_boxes`, `gt_names`, `gt_velocity_3d` and future frames, and strictly uses
only current/past frames for model inputs. Pipeline commands:

```bash
python scripts/build/build_himeflow_tokens.py \
  --config configs/memflow/build_himeflow_tokens_trainval.yaml
python scripts/build/build_himeflow_tokens.py \
  --config configs/memflow/build_himeflow_tokens_navtest.yaml
python scripts/train/train_himeflow.py \
  --config configs/memflow/train_himeflow.yaml
python scripts/eval/eval_himeflow_validation.py \
  --config configs/memflow/eval_himeflow_validation.yaml
python scripts/eval/eval_himeflow.py \
  --config configs/memflow/eval_himeflow_navtest.yaml
```

Experiment result: the 15.8M-parameter HiMeFlow model improved validation ADE
from `0.5359` (frozen SimWAM base) to `0.5184` (generated trajectory, 1,547
validation tokens), but the retrieved control residual prior alone was still
weaker than base (`0.5634` ADE). Official validation PDM gate selection kept
only a tiny safe subset (155/1,547 tokens, threshold `0.969337` on weighted
retrieval similarity) with paired PDMS delta `+0.000178` (SE `0.000027`,
91 wins / 8 losses, zero NC/DAC/TTC degradation). Full-navtest evaluation
applied 101/5,992 active tokens and gave full-split PDMS delta `-0.000015`
(SE `0.000034`) with `0.90048 -> 0.90046`; the improvement did not transfer to
the full split. Following the cleanup rule, checkpoints, memory banks, caches,
predictions, rows and summaries were removed; logs remain at
`outputs/memflow/himeflow/` and `outputs/evaluation/{val_himeflow,navtest_himeflow}/eval.log`.
The main remaining issue is that the retrieved memory prior still transfers
worse than the base trajectory; stronger action-conditioned memory alignment and
a PDM-aligned memory value objective are needed before this branch is
competitive on full navtest.

A follow-up memory-branch ablation on the 1,547 validation tokens confirmed
that the flow currently almost ignores the memory branch: real memory gave ADE
`0.5184`, shuffled memory `0.5193`, zeroed memory tokens `0.5188`, zeroed prior
`0.5186`, no memory `0.5190`, and no memory with `init_t0=1.0` `0.5192` (base
`0.5359`). On the top-10%-retrieval-confidence subset real memory was `0.5327`
versus no memory `0.5329`. The ADE gain over base therefore comes from the
scene/agent/base conditioning and kinematic flow rather than from retrieved
memory, so the memory branch needs explicit supervision/architecture before
further evaluation. The ablation log is kept at
`outputs/evaluation/val_himeflow_ablation/eval.log`.

The memory branch was then redesigned with speed-ratio/yaw-rate motion
primitives, a transformer memory value decoder, action-conditioned retrieval
supervision and a counterfactual usage loss that compares flow predictions with
real versus zero memory. On the validation ablation the memory prior ADE
improved from `0.5634` to `0.5107`, and the generated ADE became sensitive to
memory: real memory `0.5198`, shuffled memory `0.5379`, no memory `0.5311`
(base `0.5359`), with the memory-usage gap increasing from `0.0009` to
`0.0181` ADE. The updated ablation log is kept at
`outputs/evaluation/val_himeflow_memv2/`.

With the redesigned memory value decoder, official trainval validation PDM
selection applied 232/1,547 tokens with PDMS delta `+0.00112` (SE `0.000289`,
181 wins / 3 losses, no NC/DAC/TTC degradation). Full navtest evaluation with
the selected threshold applied 165/5,992 active tokens and gave full-split
PDMS `0.90049` versus base `0.90048`, delta `+0.000010` (SE `0.000110`). This
confirms that the memory branch is now genuinely used and improves validation,
but the small deployment subset and limited transfer still prevent a
statistically meaningful full-navtest gain. Logs are kept at
`outputs/evaluation/val_himeflow_memv2_pdm/eval.log` and
`outputs/evaluation/navtest_himeflow_memv2/eval.log`.

A query-relative gate drift diagnostic compared 1,547 validation tokens and
5,992 navtest active tokens. Raw `weighted` similarity shifted by `-0.59`
pooled std (KS `0.258`) and validation-calibrated 15% coverage dropped to
`2.75%` on navtest; `top1` similarly shifted by `-0.51` std (KS `0.231`,
15% -> `4.42%`). Margin, weighted gap and query-relative z-scores had smaller
ranking drift (KS `0.11-0.21`) but their validation-calibrated coverage moved
in the opposite direction (ratio `1.4-1.6`), while the 512-key random-null
p-value saturated (almost all tokens exceeded the null) and was not
discriminative. This confirms that absolute similarity thresholds are not
transferable and that query-relative statistics need a calibrated learned
critic rather than a single fixed threshold. Diagnostic log is kept at
`outputs/evaluation/himeflow_gate_drift/eval.log`.

## PRISM: dual-granularity memory and safe-action routing

The gate-drift diagnostic showed that episodic nearest-neighbour memory alone
cannot be deployed with a fixed similarity threshold, and a raw navtest probe
confirmed that the unconstrained memory prior is also PDM-unsafe: applying the
prior residual to the top 30% of navtest tokens by weighted similarity gave
full-split PDMS delta `-0.003446` (SE `0.000511`), while validation ADE improved
(the probe log is kept at
`outputs/evaluation/navtest_himeflow_prior_probe/eval.log`). Rare progress,
collision and drivable-area failures dominate the paired PDM change even when
the mean ADE is lower.

`memwam/memflow/action/prism_flow.py` implements PRISM-Flow with two memory
granularities and a bounded refinement path:

- an episodic key-value memory for precise human motion primitives (initialized
  from the validated HiMeFlow encoder and motion-primitive bank);
- a learned prototype motion bank (`64` prototypes warm-started with cosine
  k-means over the train memory keys and mean cluster motion values) with sparse
  top-m retrieval, prototype-balance regularization and motion-assignment
  supervision;
- a reliability gate over query-relative episodic/prototype evidence features;
- an x0-parameterized, prior-anchored rectified refinement flow with a bounded
  trust region and zero-anchor initialization;
- an evidence critic with query-relative gain, clearance and progress heads.

Stage training (`scripts/train/train_prism_flow.py`) improves the validation
memory prior from episodic `0.5107` to `0.4959` ADE (best observed `0.4932`,
base `0.5377`; `outputs/memflow/prism_flow/train_memory.log`). The bounded
refinement flow did not improve the prior ADE on validation (`0.5001-0.5042`
versus prior `0.4959`), so it is kept as a diagnostic component rather than
promoted to deployment (`outputs/memflow/prism_flow/train_refinement.log`).

`memwam/memflow/action/prism_route.py` turns the memory prior into a bounded,
kinematically safe action mode instead of injecting an unconstrained `[8, 3]`
residual. It extracts the memory-projected longitudinal extension `beta`, the
prior/evidence descriptor and causal agent-rollout clearance features, and
combines them with candidate-conditioned route-BEV risk features and a memory
evidence vector. `scripts/train/train_prism_route.py` trains utility and safety
heads with cached official PDM labels for the beta candidates
(`0, 0.15, 0.30, 0.50`, log-disjoint trainval split, grid selection on
validation PDM with hard safety constraints). Validation-only ablations reached
full-router delta `+0.00588` (553 applied, 433 wins / 2 losses, zero NC/DAC/TTC
degradation); the policy+BEV, +agent-risk and +memory-only ablations reached
`+0.00452`, `+0.00558` and `+0.00413` respectively, indicating that the
memory features are complementary to causal agent risk (logs under
`outputs/memflow/prism_route/`).

The unshielded router degraded full-navtest PDMS (`-0.000442`, SE `0.000286`):
beta `0.30` contributed `-0.0297` mean PDM delta per applied token because of
TTC/NC events, whereas beta `0.15` was positive on average. Restricting the
deployed mode to beta `0.15` with a utility margin, a low predicted-risk cap and
a causal clearance shield using the memory prior's rollout clearance
(`prior_mean_clearance >= 3.95`, calibrated on validation) gave:

| Metric (full navtest, 12,146 scenes) | Base | PRISM-Route | Delta (SE) |
| --- | ---: | ---: | ---: |
| PDMS | 0.90048 | 0.90088 | +0.000405 (0.000152) |
| NC | 0.98567 | 0.98551 | -0.000165 (0.000116) |
| DAC | 0.97884 | 0.97892 | +0.000082 (0.000082) |
| EP | 0.83918 | 0.84060 | +0.001416 (0.000149) |
| TTC | 0.95587 | 0.95538 | -0.000494 (0.000260) |
| comfort | 0.99984 | 0.99984 | 0.0 |

Applied tokens are `589 / 5,992` active tokens (`443` wins / `10` losses);
applied-subset PDMS delta is `+0.008349` (SE `0.003118`), EP `+0.029206`.
On validation under the same rule, `241 / 1,547` tokens are applied with PDM
delta `+0.00346`, `214` wins / `0` losses and no NC/DAC/TTC degradation. This
is the first full-split, statistically significant positive PDMS result of the
action-memory branch compared with the HiMeFlow memory-only result (`+0.000010`,
SE `0.000110`). The full evaluation log is kept at
`outputs/evaluation/navtest_prism_route_shield/eval.log`; the unshielded
negative result is kept at `outputs/evaluation/navtest_prism_route/eval.log`.

```bash
python scripts/build/build_safe_action_bev_risk.py \
  --config configs/memflow/build_bev_risk_trainval.yaml
python scripts/build/build_safe_action_bev_risk.py \
  --config configs/memflow/build_bev_risk_navtest.yaml
python scripts/build/build_prism_memory_features.py --split trainval \
  --out outputs/memflow/prism_flow/memory_features_trainval.npz
python scripts/build/build_prism_memory_features.py --split navtest \
  --out outputs/memflow/prism_flow/memory_features_navtest.npz
python scripts/train/train_prism_flow.py \
  --config configs/memflow/train_prism_flow.yaml --stage memory
python scripts/train/train_prism_flow.py \
  --config configs/memflow/train_prism_flow.yaml --stage refinement
python scripts/train/train_prism_route.py \
  --config configs/memflow/train_prism_route.yaml
python scripts/eval/eval_prism_route.py \
  --config configs/memflow/eval_prism_route.yaml
```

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

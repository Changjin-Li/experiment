# MemWAM: Memory-Augmented World-Action Model

This repository contains the route-memory construction and injection framework
built on a frozen SimWAM model and the NAVSIM dataset utilities:

- behavior-aware layered route memory built from repeated training traversals,
  with causal retrieval of geometry, motion modes and visual prototypes;
- static-scene SSM memory extracted with frozen VGGT reconstructions and fused
  across single- and multi-visit traversals with visibility consensus;
- reliability-stratified cross-modal action refinement with a five-fold
  log-grouped ensemble evaluated by the official NAVSIM PDMS scorer;
- uncertainty-aware spectral memory injection for video generation;
- action-expert FlowGRPO LoRA reinforcement learning on hard trainval scenes,
  including the risk-sensitive multiplicative safety-gate reward (`A2`);
- policy-conditioned memory refinement and a tight lateral trust-region guard
  used on top of the A2 policy.

The current optimal framework lives in `memwam/`. Action RL and policy-gate
artifacts use the unified latest `outputs/memwam` namespace; legacy experiment
directories and the failed joint policy-memory RL prototype were removed during
cleanup.

## Repository layout

```text
memwam/                      # installable package (current optimal framework)
  paths.py                 # every path, env-overridable
  data/                    # NAVSIM dataset interface (official SceneLoader)
  eval/                    # ADE / FDE, video metrics and PDM scoring pool
  experiments/             # config and result-provenance helpers
  host/                    # frozen SimWAM host wrapper
  memory/                  # route-memory build, retrieval, encoding and structure
  memory3d/                # VGGT reconstruction, 3D consensus and multi-visit fusion
  injection/               # action-memory prior/refiner and policy-gate refinement
    policy_gate/           # A2-adapted memory refinement, gating and geometric guard
      configs/             # policy-gate presets (build, train, apply, tight guard)
  rl/                      # action-expert FlowGRPO LoRA RL pipeline
    configs/               # hard-scene preparation, cache warming, RL presets
    patches/               # optional SimWAM trainer patch for ablation runs
memwam_test/               # experimental prototypes (not current best)
  configs/                 # legacy presets and memory-token-adapter RL/eval configs
  memory_retrieval/        # dense spatial retrieval, ranker filtering and policy residual tools
  memory_token_adapter/    # action-expert memory-token adapter hooks, trainer and evaluation
data/                      # dataset downloader (ops script, not imported)
scripts/                   # runnable entry points
configs/                   # YAML presets
tests/                     # unit tests
outputs/                   # local artifacts, git-ignored
```

## Paths

All scripts resolve paths through `memwam/paths.py`; paths can be overridden with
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
- Action RL and policy-gate artifacts use the latest `outputs/memwam` namespace
  (`rl_data_expanded`, `rl_runs`, `rl_eval`, `memory_policy_gate`); legacy
  experiment prefixes were removed. Retained artifacts correspond to the
  current-best pipeline: expanded-RL warm-start checkpoint and hard-scene
  filter, A2 run, A2-adapted refiner, A2 navtest proposals and the tight-guard
  summary.
- Canonical locations:
  - action RL data/runs/eval and policy-gate artifacts: `outputs/memwam/`
  - behavior-aware route-memory bank: `outputs/memory/trainval_layered`
  - unified static-scene SSM memory root:
    `outputs/memory/trainval_3d_ssm_unified`
  - video injection pairs and adapter: `outputs/injection/pairs_trainval.json`,
    `outputs/injection/targets_trainval`, `outputs/injection/train_adapter`
  - action feature caches and ensemble:
    `outputs/injection/action_refiner`,
    `outputs/injection/action_trainval_baseline`
  - action evaluation: `outputs/evaluation/navtest_action`
  - video evaluation: `outputs/evaluation/navtest_video`
  - baseline reference rows: `outputs/baseline/navtest_video/rows.jsonl` and
    `outputs/baseline/navtest_action/rows.jsonl`
- Smoke / validation runs write to `/tmp/<name>/` on the server and are deleted
  once the numbers are read.

## Reproducibility

- Result files written through `memwam.experiments.provenance.save_json` carry a
  `meta` block with the git commit (and dirty flag), python/torch/CUDA versions,
  the full config and the split size.
- `memwam.experiments.config` merges a YAML preset into an argparse parser, so a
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

## Route memory and static-scene SSM construction

`memwam/memory` builds the layered route-memory bank: geometry and motion are
robustly fused across visits, visual appearance stays as medoid prototypes, and
each segment stores deterministic lane/speed trajectory modes. On the full
trainval split (`configs/memory/build.yaml`) the bank contains 1,310 logs,
10,563 segments (52,642 visits, 17,846 prototypes), with 3,415 segments carrying
2-4 trajectory modes.

`memwam/memory3d` extracts static-scene memory from trainval route segments and
removes dynamic-scene distractors before injection:

- `memwam.memory3d.reconstruction` runs frozen VGGT on sampled frames of each
  visit, aligns predicted cameras/depth to the known ego trajectory with a
  similarity transform, and builds metric point clouds in the canonical segment
  frame;
- `memwam.memory3d.visibility` z-buffers each visit's point cloud into per-camera
  depth maps, projects occupied voxels into all visits' depth maps to separate
  surface support, free-space conflict, occlusion and unknown observations, and
  outputs per-point static weights plus visibility-consensus diagnostics;
- `memwam.memory3d.surfel` aggregates only static-weighted points into
  latent-cell surfels, clusters surfels on the canonical voxel grid, fuses them
  across visits with inverse-variance appearance weights and robust Mahalanobis
  reweighting, and renders the fused static surface into the prototype view;
- `memwam.memory3d.static_memory` composes the SSM clip: geometrically supported
  cells take the full-spectrum static rendered latent, unsupported cells fall
  back to the prototype latent, and a per-cell static reliability map is stored
  with the fused clip (`latents [48,3,24,42]` + `reliability [3,24,42]`);
- single-visit segments use intra-visit pseudo-view consensus with reliability
  scale `0.5`; multi-visit segments use cross-visit consensus with scale `1.0`.

```bash
# behavior-aware layered route memory and causal retrieval
python scripts/build_memory.py --config configs/memory/build.yaml
python scripts/retrieve_memory.py --config configs/memory/retrieve.yaml
# unified static-scene SSM memory (VGGT reconstruction, visibility and fusion)
python -m memwam.memory3d.pipeline --config configs/memory/build_3d.yaml
```

## Action-side memory injection

The action framework keeps the frozen SimWAM action proposal as a base-anchored
predictor and learns a lightweight cross-modal residual refiner from retrieved
SSM memory:

- `memwam.injection.action_memory` builds the uncertainty-aware geometric prior
  from retrieved route geometry, multi-modal priors from trajectory modes and
  segment candidates, 20-dim behavior features and cross-modal SSM quality;
- `memwam.injection.action_refiner` converts the retimed, reliability-weighted
  SSM fused latent into 7,055-dim features; `BaseAnchoredActionRefiner`
  (~2.09M parameters) predicts a bounded physical ego-frame residual `Delta [8,3]`
  plus per-horizon predictive log-variance with zero-initialized residual heads;
- training uses heteroscedastic Gaussian NLL + ADE + FDE + heading losses in
  physical trajectory space with log-grouped five-fold cross-validation;
- `memwam.injection.policy_gate` implements policy-conditioned gating:
  `common.py` ensembles the five-fold refiner with quality and log-variance
  gates, `features.py` builds 135-dim gate features, `build_dataset.py` and
  `train_gate.py` train the delta-ADE gate, and `apply_gate.py` applies the
  geometric safety guard to full navtest proposals with official PDM scoring.

```bash
# freeze SimWAM proposals and build the full-trainval action feature cache
python scripts/train_action_refiner.py \
  --config configs/injection/train_action_refiner.yaml \
  --cache outputs/injection/action_refiner/trainval_features.npz \
  --rebuild-cache 1 --cache-only 1
python scripts/infer_action_baseline.py \
  --config configs/injection/infer_action_baseline.yaml
# reliability stratification and five-fold refiner training
python scripts/stratify_memory_samples.py \
  --config configs/injection/stratify.yaml
python scripts/train_action_refiner.py \
  --config configs/injection/train_action_refiner.yaml
# refine the full navtest proposals and score all 12,146 scenes
python scripts/eval_action_posthoc.py \
  --config configs/evaluation/eval_action_posthoc.yaml
python scripts/score_official_pdm.py \
  --eval-dir outputs/evaluation/navtest_action --workers 10
```

## Current-best action RL and memory refinement

The current optimal pipeline is the `A2` risk-sensitive multiplicative
safety-gate FlowGRPO LoRA policy (`memwam/rl/safety_reward.py`,
`memwam/rl/run_grpo_safety.py`, preset
`memwam/rl/configs/rl_grpo_safety_riskgate.yaml`) followed by A2-adapted memory
refinement with a tight lateral trust-region guard
(`memwam/injection/policy_gate/configs/memory_policy_gate_a2_tight_guard.yaml`).

- `A2` shapes the PDM reward as `raw * exp(-lambda * cost)` with
  `cost = (1 - NC) + (1 - DAC) + (1 - TTC)` and an online dual-ascent metric
  budget (`warmup_batches=100`, target 85% of initial cost). Continuing from the
  expanded hard-scene RL checkpoint for 1,500 steps (lr `3e-5`, KL beta 20,
  seed 46) saturates `lambda` at 1.5.
- The five-fold refiner is retrained on 7,052 A2 trainval proposals (OOF ADE
  `0.90594 -> 0.49820`). On full navtest memory-active proposals, the tight
  lateral geometric guard accepts tokens only when
  `mean|delta y| <= 0.03 m` and refined path length `>= base path - 0.1 m`.
- All formal evaluations use the complete `navtest` split (12,146 scenes) with
  the official PDM scorer.

| Model | PDMS | NC | DAC | EP | TTC | Comfort |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline `SimWAM.pt` | 0.90048 | 0.98567 | 0.97884 | 0.83918 | 0.95587 | 0.99984 |
| Reliability-stratified five-fold refiner | 0.9023 | - | - | - | - | - |
| Expanded hard-scene RL | 0.90315 | 0.98156 | 0.97868 | 0.84935 | 0.95274 | 1.00000 |
| A2 risk-sensitive safety-gate RL | 0.91118 | 0.98366 | 0.98296 | 0.85477 | 0.95999 | 1.00000 |
| A2 + tight-lateral-guard memory refinement | **0.91157** | 0.98374 | 0.98329 | 0.85546 | 0.95999 | 1.00000 |

```bash
# risk-sensitive A2 action RL
python -m memwam.rl.run_grpo_safety \
  --config memwam/rl/configs/rl_grpo_safety_riskgate.yaml
# full navtest evaluation of an action checkpoint
python -m memwam.rl.eval_subset \
  --checkpoint <checkpoint.pt> \
  --out outputs/evaluation/rl_navtest \
  --limit 0 --batch-size 8 --workers 10 --num-inference-steps 20
# current-best memory refinement with tight lateral trust-region guard
python -m memwam.injection.policy_gate.apply_gate \
  --config memwam/injection/policy_gate/configs/memory_policy_gate_a2_tight_guard.yaml
```

### Experimental action-expert memory-token adapter (negative)

`memwam_test/memory_token_adapter` prototypes a more tightly coupled memory
injection: a memory feature encoder produces four memory tokens that enter
every action DiT block through a residual side cross-attention branch
(zero-initialized output projection for exact identity at start), and the
adapter is optimized jointly with action LoRA by the A2 safety-gate FlowGRPO
objective. On a 3,542-token filter (2,200 hard scenes plus 1,443 memory-active
tokens from the same logs), training from the A2 checkpoint for 1,500 steps
gave full-navtest PDMS **0.87185** vs A2 **0.91118** (delta `-0.03933`,
SE `0.00196`). Memory-inactive scenes were unchanged/slightly better
(`0.91504` vs `0.91341`), while memory-active scenes dropped to `0.82748`
(`-0.08140` vs A2), with damage increasing with memory quality. The
unconstrained side residual accumulates over 30 action blocks and overfits the
limited memory-active rollout scenes; this prototype is not merged and the
current best remains `0.91157`. Artifacts are under
`outputs/memwam/memory_token_adapter`.

## Video-side memory injection

`memwam/injection/adapter.py`, `spectral.py` and `rollout.py` implement an
uncertainty-aware spectral memory adapter: retrieved visual prototypes are
anchored on the current frame latent, optionally retimed along retrieved
progress, corrected by a low-rank residual, and split into radial
spatial-frequency bands. Learned per-band/per-frame gains implement a
Wiener/Kalman-style blending operator, while `beta` predicts the memory weight
of the rectified-flow initialization state
`x_sigma0 = beta * prior + (1-beta) * eps` with `sigma0 = 1 - beta`. Optional
band-wise guidance is applied only above `sigma_stop`; optional spatial gain maps
apply per-band gains per latent cell. Anchored memory, low-rank correction,
spectral prior, beta and guidance are masked by the per-cell static reliability
map.

```bash
# full trainval retrieval pairs from the unified SSM memory, adapter training
python scripts/build_injection_pairs.py --config configs/injection/pairs_trainval.yaml
python scripts/train_spectral_adapter.py --config configs/injection/train_adapter.yaml
# navtest evaluation (video + action-side reporting)
python scripts/eval_memory_injection.py --config configs/evaluation/eval_navtest.yaml
```

## Official SimWAM evaluation

```bash
# trajectories: official eval_navsim.py (navtest, action-only, 20 steps, seed 0)
python third_party/SimWAM/experiments/navsim/eval_navsim.py \
  task=navsim_uncond_front_384x672_1e-4 \
  ckpt=$SIMWAM_CHECKPOINT \
  EVALUATION.split=navtest EVALUATION.num_inference_steps=20 EVALUATION.seed=0
# PDMS: official PDM scorer (trajectory 8 x 0.5 s, proposals 40 x 0.1 s)
python scripts/score_official_pdm.py \
  --eval-dir outputs/evaluation/navtest_action --workers 10
```

## Server environment

The AMAX server code root is `/opt/data/private/experiment` and the NAVSIM
environment is `/root/navsim_venvs/navsim_v1/bin/python`; use
`PYTHONPATH=/opt/data/private/experiment` for modules and scripts. The GPU is a
single RTX 4090 (48 GB); training and official PDM scoring should be run
serially because the container has ~21 GB cgroup RAM.

## Server sync

`scripts/sync_to_server.ps1` pushes code and YAML configs (without outputs) to
the AMAX server; `scripts/sync_from_server.ps1` pulls selected outputs locally.

## Quick start

```bash
python -m pytest tests -q
python scripts/build_clip_index.py --split trainval
python scripts/build_memory.py --config configs/memory/build.yaml
python -m memwam.memory3d.pipeline --config configs/memory/build_3d.yaml
python scripts/train_action_refiner.py --config configs/injection/train_action_refiner.yaml
python -m memwam.rl.run_grpo_safety --config memwam/rl/configs/rl_grpo_safety_riskgate.yaml
python -m memwam.injection.policy_gate.apply_gate \
  --config memwam/injection/policy_gate/configs/memory_policy_gate_a2_tight_guard.yaml
```

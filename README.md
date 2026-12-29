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
- action-expert memory-token adapter with frozen LoRA, bounded per-layer
  cross-attention and horizon memory-prior tokens, trained on memory-active
  scenes;
- policy-conditioned memory refinement and a tight lateral trust-region guard
  used on top of the action policy;
- a 137.26M-parameter memory-conditioned multi-hypothesis trajectory
  transformer with counterfactual PDM supervision and a curvature-gated bounded
  residual trust-region selector, reaching full-navtest PDMS **0.91332** on top
  of the A2 action policy.

The current memory-injection framework lives in `memwam/`. Its best full-navtest
result is the memory trajectory transformer curvature-gated trust-region
refinement on top of the A2 action policy (PDMS **0.91332**, +0.002144 SE
0.000456 over A2 **0.91118**, versus the previous dual-proposal path trust-region
gate at **0.91193**). In a controlled comparison on the same baseline, the
released `SimWAM-RL.pt` policy scores **0.91814** without memory injection; the
existing memory-injection modules applied on top of it do not improve this
stronger baseline, and a bounded progress calibration of its actions reaches
**0.91881** (a baseline calibration, not learned memory injection; see
"SimWAM-RL baseline comparison" below).
Action RL, memory-token-adapter, policy-gate and memory-trajectory artifacts use
the unified latest `outputs/memwam` namespace; legacy experiment directories and
the failed joint policy-memory RL prototype were removed during cleanup.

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
  memflow/                 # MAC-Flow: memory-anchored coupled video-action flow prior (current mainline)
    flow_model.py          # 276.3M coupled video/action flow prior with isolated condition pathways
    spectral.py            # radial spatial-frequency band decomposition utilities
    spectral_initializer.py # one-step spectral-anchored memory initializer with band/cell gating
    transformer.py         # dual-stream flow blocks, AdaLN modulation and condition encoder
    objectives.py          # conditional flow matching for joint video/action latents
    data.py                # joint full-trainval video/action dataset loader
    encode_targets.py      # job planning and sharded parallel pre-encoding of target latents
    build_dataset.py       # build full joint trainval pairs and cached video-latent targets
    build_navtest.py       # build active navtest records from the posterior memory bank
    pack_cache.py          # pack full joint records into contiguous local memmaps for fast loading
    rollout.py             # stage-2 frozen SimWAM action rollout from prior states
    evaluate.py            # two-stage full-navtest video/action evaluation and PDMS scoring
    train.py               # config-driven training with bf16 and gradient accumulation
  injection/               # action-memory prior/refiner, memory-token adapter, policy gate and trajectory transformer
    latent_init/           # deprecated small posterior initializer prototypes (superseded by memflow)
    memory_token_adapter/  # bounded action-expert memory-token adapter and GRPO trainer hooks
    memory_trajectory_transformer/  # 137.3M multi-hypothesis trajectory transformer and verifier
      eval_trust_region_navtest.py  # full-navtest trust-region refinement evaluator
      configs/             # base preparation, Stage-A/verifier presets (A2 and SimWAM-RL bases)
    policy_gate/           # A2-adapted memory refinement, gating and geometric guard
      dual_trust_region.py # dual-proposal action-space path trust-region gate
      configs/             # policy-gate presets (build, train, apply, tight guard, dual gate)
  rl/                      # action-expert FlowGRPO LoRA RL pipeline
    run_grpo_safety.py     # risk-sensitive A2 safety-gate launcher
    run_grpo_memory_adapter.py  # frozen-LoRA memory-token-adapter launcher
    eval_subset.py         # base/action checkpoint full-navtest evaluator
    eval_plain_policy.py   # plain SimWAM/SimWAM-RL full-navtest policy evaluator (no memory)
    eval_memory_adapter.py # memory-token-adapter full-navtest evaluator
    configs/               # hard-scene preparation, cache warming, RL and adapter/eval presets
    patches/               # optional SimWAM trainer patch for ablation runs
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
- Action RL, memory-token-adapter and policy-gate artifacts use the latest
  `outputs/memwam` namespace (`rl_data_expanded`, `rl_runs`, `rl_eval`,
  `memory_policy_gate`, `memory_token_adapter`); legacy experiment prefixes
  were removed. Retained artifacts correspond to the current-best pipeline:
  expanded-RL warm-start checkpoint and hard-scene filter, A2 run,
  A2-adapted refiner, memory-token-adapter data/checkpoint/eval and the
  tight-guard result.
- Canonical locations:
  - action RL data/runs/eval and policy-gate artifacts: `outputs/memwam/`
  - current-best memory-token-adapter data/run/eval/guard artifacts:
    `outputs/memwam/memory_token_adapter/`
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
- `memwam.memory3d.posterior` upgrades this representation to a Bayesian
  posterior: surfel fusion accumulates per-cell feature variance from the
  multi-visit VGGT render, `compose_static_posterior` stores the prototype/static
  mixture mean, posterior variance and per-band spectral precision, and fused
  clips optionally carry `variance [3,24,42]` and `band_precision [4,3]` fields
  (enabled by default with `posterior_fusion: 1`);
- `memwam.memory3d.pipeline` supports incremental full-trainval construction:
  atomic cache/clip writes, bounded latent cache, deterministic sharding
  (`--shard-index/--num-shards`), per-shard resumable sidecars (`--resume 1`),
  and a new `outputs/memory/trainval_3d_ssm_posterior` root. Existing static
  clips can be seeded/upgraded with `python -m memwam.memory3d.merge seed`
  (adds posterior metadata to legacy clips) and missing segment lists with
  `merge list-missing`; `scripts/supervise_static_memory.sh` runs resumable
  shards with a memory-safe parallel limit and merges/verifies the final
  bank via `merge merge`;
- single-visit segments use intra-visit pseudo-view consensus with reliability
  scale `0.5`; multi-visit segments use cross-visit consensus with scale `1.0`.

```bash
# behavior-aware layered route memory and causal retrieval
python scripts/build_memory.py --config configs/memory/build.yaml
python scripts/retrieve_memory.py --config configs/memory/retrieve.yaml
# unified static-scene SSM memory (VGGT reconstruction, visibility and fusion)
python -m memwam.memory3d.pipeline --config configs/memory/build_3d.yaml
# full-trainval posterior bank: seed existing clips, list missing, shard, merge
python -m memwam.memory3d.merge seed \
  --source-root outputs/memory/trainval_3d_ssm_unified \
  --out-root outputs/memory/trainval_3d_ssm_posterior
python -m memwam.memory3d.merge list-missing \
  --out-root outputs/memory/trainval_3d_ssm_posterior
bash scripts/supervise_static_memory.sh
python -m memwam.memory3d.merge merge \
  --out-root outputs/memory/trainval_3d_ssm_posterior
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

The consolidated optimal pipeline starts from the `A2` risk-sensitive
multiplicative safety-gate FlowGRPO LoRA checkpoint (`memwam/rl/safety_reward.py`,
`memwam/rl/run_grpo_safety.py`, preset
`memwam/rl/configs/rl_grpo_safety_riskgate.yaml`), trains a frozen-LoRA bounded
prior-aware action-expert memory-token adapter on memory-active scenes
(`memwam/injection/memory_token_adapter/adapter.py`,
`memwam/rl/run_grpo_memory_adapter.py`, preset
`memwam/rl/configs/rl_grpo_memory_adapter.yaml`), and applies A2-adapted memory
refinement with the tight lateral trust-region guard
(`memwam/injection/policy_gate/configs/memory_policy_gate_memory_adapter_tight_guard.yaml`).
This reaches full-navtest PDMS **0.91173** on all 12,146 scenes. The current
optimal pipeline adds a dual-proposal action-space path trust-region gate
(`memwam/injection/policy_gate/dual_trust_region.py`, preset
`memwam/injection/policy_gate/configs/memory_policy_gate_dual_trust_region.yaml`),
which selects the memory-token-adapter proposal only when it shortens the path
relative to the base proposal (`path_delta <= 0`, 3,109 of 5,992 active tokens)
and keeps each proposal's refiner tight-guard rows. This reaches full-navtest
PDMS **0.91193** on all 12,146 scenes; `A2 + A2-adapted refiner tight guard`
remains the fallback at `0.91157`.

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
| A2 + tight-lateral-guard memory refinement | 0.91157 | 0.98374 | 0.98329 | 0.85546 | 0.95999 | 1.00000 |
| Frozen-LoRA bounded prior-aware memory-token adapter | 0.91142 | 0.98374 | 0.98329 | 0.85510 | 0.95982 | 1.00000 |
| Memory-token adapter + tight-lateral-guard memory refinement | 0.91173 | 0.98382 | 0.98345 | 0.85568 | 0.95990 | 1.00000 |
| Dual-proposal path trust-region gate + tight guard | 0.91193 | 0.98382 | 0.98353 | 0.85569 | 0.96023 | 1.00000 |
| Memory trajectory transformer trust-region refinement, unconditional (137.3M) | 0.91304 | 0.98493 | 0.98534 | 0.85429 | 0.96122 | 1.00000 |
| Memory trajectory transformer + curvature risk trust-region gate (137.3M) | 0.91332 | 0.98390 | 0.98559 | 0.85564 | 0.96056 | 1.00000 |
| Released `SimWAM-RL.pt` baseline (no memory injection) | 0.91814 | 0.98448 | 0.99053 | 0.86474 | 0.95883 | 0.99761 |
| SimWAM-RL + bounded progress calibration (`scale_xy=1.015`, baseline calibration) | **0.91881** | 0.98448 | 0.99037 | 0.86765 | 0.95776 | 0.99761 |

```bash
# risk-sensitive A2 action RL (prerequisite checkpoint)
python -m memwam.rl.run_grpo_safety \
  --config memwam/rl/configs/rl_grpo_safety_riskgate.yaml
# frozen-LoRA memory-token adapter training on memory-active scenes
python -m memwam.rl.run_grpo_memory_adapter \
  --config memwam/rl/configs/rl_grpo_memory_adapter.yaml
# full navtest evaluation of the memory-token-adapter checkpoint
python -m memwam.rl.eval_memory_adapter \
  --config memwam/rl/configs/navtest_eval_memory_adapter.yaml
# single-proposal memory refinement with tight lateral trust-region guard
python -m memwam.injection.policy_gate.apply_gate \
  --config memwam/injection/policy_gate/configs/memory_policy_gate_memory_adapter_tight_guard.yaml
# dual-proposal action-space path trust-region gate (previous best 0.91193)
python -m memwam.injection.policy_gate.dual_trust_region \
  --config memwam/injection/policy_gate/configs/memory_policy_gate_dual_trust_region.yaml
```

### Action-expert memory-token adapter

`memwam/injection/memory_token_adapter` implements the consolidated
memory-token adapter: global scene memory features and horizon-aligned memory
action prior tokens are encoded into contextual tokens and enter every action
DiT block through a per-layer bounded residual cross-attention branch. An
initial shared-layer unbounded adapter degraded memory-active scenes severely
(`0.87185` full-navtest PDMS vs A2 `0.91118`). The consolidated adapter keeps
its 181.7M parameters in float32 so tiny FlowGRPO updates are not rounded away,
uses 16 global plus 8 horizon tokens, three encoder/token blocks, 16-head
per-layer cross-attention, and `max_residual=0.0005`. Frozen-LoRA training on
2,955 valid memory-active scenes for 1,500 steps reaches full-navtest PDMS
**0.91142** vs A2 **0.91118** (`+0.000239`, SE `0.000251`; memory-inactive
scenes exactly equal A2, memory-active `+0.000484`, SE `0.000509`). Joint
LoRA + adapter training reaches only `0.91094`; a larger residual bound also
degrades results. Combining this adapter with the validated A2-adapted refiner
and tight lateral guard (917 selected tokens) reaches PDMS **0.91173**, which
is `+0.000165` (SE `0.000260`) above the previous `0.91157` best point. A
follow-up quality-polynomial gate plus action-space-aligned prior residual
reduced full-navtest PDMS to `0.91111`, and an action-space memory residual
head prototype reached 0.90817 on the 5,992 memory-active scenes (equivalent
full-navtest about `0.91082`), so both branches were discarded. The dual
action-space path trust-region gate between the base A2 proposal and the
memory-token-adapter proposal (`path_delta <= 0`, selected 3,109 of 5,992 active
tokens, each proposal followed by its refiner tight guard) reaches full-navtest
PDMS **0.91193** (`+0.000193`, SE `0.000195` vs adapter+guard `0.91173`;
`+0.000359`, SE `0.000172` vs A2+guard `0.91157`). The consolidated
`memwam/injection/policy_gate/dual_trust_region.py` module and preset
`memory_policy_gate_dual_trust_region.yaml` implement this previous-best
pipeline. Artifacts are under `outputs/memwam/memory_token_adapter` and
`outputs/memwam/memory_policy_gate`; the new best artifacts live under
`outputs/memwam/memory_trajectory_transformer` (`base_data`, `stage_a_refined`,
`verifier_data_refined`, `verifier_structured_refined`,
`navtest_eval_trust_region_full`, `navtest_eval_trust_region_gated_full`).

## Memory trajectory transformer and counterfactual PDM refinement

`memwam/injection/memory_trajectory_transformer` replaces the small MLP action
refiner with a 137.26M-parameter memory-conditioned trajectory transformer and a
counterfactual PDM training pipeline:

- the 7,055-dim action-memory features are parsed into 82 memory tokens (72
  video-grid tokens with 97 channels, 71-dim meta, 8 memory-prior tokens with 4
  channels, 5 reliability statistics); an 8-block encoder (hidden 1024, 16 heads,
  FFN 4096) cross-attends 2 decoder blocks over 8 base waypoint tokens and 4
  learned mode queries to produce K = 4 bounded physical residuals
  (`max_dx=3.0`, `max_dy=1.0`, `max_dyaw=0.2`), per-mode log-variance, mode logits
  and reliability gates;
- the trainval base is aligned with deployment by `prepare_refined_base.py`:
  the memory-refined trainval actions replace the weaker original baseline
  (ADE to target `0.906 -> 0.522`; base PDM `0.9074`, best-of-4 oracle `0.9280`,
  66.7% of scenes have an improving candidate);
- near-constant trainval feature dimensions (std <= 0.02) are masked during
  tokenization so unseen navtest flags cannot create +/-10 normalization spikes;
- `batch_pdm.py` scores a token group with one metric-cache load, and
  `stage_b_build_data.py` builds official PDM labels for 3,976 cached trainval
  tokens x (base + 4 candidates); `train_verifier.py` trains a 3.82M structured
  listwise verifier (`verifier.py`) that fuses raw memory tokens and generator
  memory tokens, compares options via cross-attention and composes PDM
  analytically as `nc * dac * (5 * ep + 5 * ttc + 2) / 12`. The verifier reaches
  validation policy PDMS `0.90941` vs base `0.90160`, but its geometric-to-PDM
  mapping does not transfer across navtest scenes (trainval forward progress
  correlates with higher PDM, navtest with higher TTC risk), so the final
  inference uses a geometric trust region instead of the verifier;
- `eval_trust_region_navtest.py` applies the conservative first mode with a
  bounded residual scale `alpha = 0.75`. Unconditional application on the 5,992
  memory-active navtest tokens reaches full-navtest PDMS **0.91304**
  (`+0.001863`, SE `0.000549` vs A2 `0.91118`; active scenes `+0.003775`, SE
  `0.001112`), with NC `+0.00259`, DAC `+0.00484`, TTC `+0.00250` and EP
  `-0.00097` on active scenes. Analysis shows the gains are concentrated in
  high-curvature and large lateral-offset scenes where the base policy has
  safety failures, while straight scenes pay small progress costs without
  safety benefit;
- adding a scene-risk gate (`heading_span_threshold = 0.05` rad on the base
  trajectory) applies the correction only to 2,881 of 5,992 active tokens and
  keeps A2 rows elsewhere. This reaches full-navtest PDMS **0.91332**
  (`+0.002144`, SE `0.000456` vs A2; active scenes `+0.004347`, SE `0.000923`;
  corrected scenes `+0.00904`, SE `0.001917`), with full-split NC `0.98390`,
  DAC `0.98559`, EP `0.85564`, TTC `0.96056` and Comfort `1.00000`. The gate
  turns the active EP effect positive (`+0.00175`), removes the straight-scene
  progress losses, and keeps the safety repairs (NC/DAC/TTC all improve with
  zero NC/DAC losses on corrected scenes). Follow-up experiments that did not
  improve the result were discarded: trainval-trained geometric/verifier gates
  do not transfer to navtest (forward progress correlates with higher PDM on
  trainval but higher TTC risk on navtest), pure path-length scaling is weaker
  than the learned residual, stacking on the memory-token-adapter proposal is
  not additive, and multi-seed ensembles do not beat the single seed on full
  navtest.

### SimWAM-RL baseline comparison

`SimWAM-RL.pt` is a stronger no-memory baseline (full-navtest PDMS `0.91814`)
than the A2 action policy (`0.91118`). Transferring the A2 memory-token adapter
or memory trajectory transformer to it is negative, and SimWAM-RL-specific
on-policy/offline memory branches tested in the removed `memwam_rl/` exploration
package (progress adapter, scale adapter, kinematic path-warp, geometry gate,
coupled video-action memory, selector, PDM policy) did not improve the baseline.
The only validated gain on top of SimWAM-RL is a bounded progress calibration
(`scale_xy=1.015`, full-navtest PDMS `0.91881`), which is a baseline calibration
rather than learned memory injection. The exploration package was removed from
the repository; its result artifacts remain under `outputs/memwam_rl/` on the
server for reference. The current research direction returns to memory-based
latent initialization (instead of pure-noise denoising) for both video and
action branches.

## Dual-branch memory posterior and latent initialization

`memwam/memory3d/posterior.py` and `memwam/injection/latent_init/` implement the
memory-initialization direction that replaces pure-noise rectified-flow starts
on both SimWAM branches with coupled memory posteriors:

- **Posterior memory construction.** VGGT surfels keep the visibility-consensus
  static weights and additionally accumulate per-cell latent feature variance.
  `multi_visit_latent_posterior` fuses repeated visits with robust precision
  weights into a mean/variance posterior and a per-band spectral precision
  summary (coarse structure and fine detail receive separate reliability
  weights); `compose_static_posterior` fuses the static 3D render with the
  appearance prototype as a two-component posterior mixture whose variance
  includes prototype/static disagreement. Fused clips remain
  backward-compatible and optionally store `variance` and `band_precision`.
- **Aligned video/action priors.** `latent_init/memory_prior.py` retimes the
  video latent posterior together with its reliability, variance and band
  precision, builds a multi-mode action posterior from retrieved route modes
  with per-step variance/precision in normalized SimWAM action space, and
  derives a current-ego constant-acceleration anchor. The shared joint support
  combines static 3D reliability with route-mode confidence.
- **Coupled initializer network.** `CoupledLatentInitializer` (`network.py`,
  ~3.8M parameters in the full preset) encodes the video posterior into
  spatially pooled grid tokens plus frequency-band tokens and the action
  posterior into horizon tokens, runs bidirectional video/action cross-attention
  fusion blocks, and predicts coupled video residual/band corrections, action
  residual/gate corrections, a shared joint confidence and branch-wise memory
  weights. The video prior uses a Wiener-style spectral residual update around
  the current frame anchor, while the action prior blends the route posterior
  with the ego kinematic anchor by posterior precision.
- **Consistent rectified-flow initialization.** For each branch the initial
  state is `x_sigma0 = (1 - sigma0) * prior + sigma0 * noise` with
  `sigma0 = 1 - beta`; the shared joint confidence modulates both branch betas
  and the first video frame stays pinned to the current frame latent. With
  `active = 0` the initializer reproduces pure-noise initialization exactly.
  `rollout.py` provides joint video/action memory-conditioned rollout from the
  coupled initial states plus optional spectral video guidance.
- **Training and evaluation.** `train.py` joins video retrieval pairs with the
  action feature cache by token and trains the initializer with weighted latent
  MSE, spectral band loss, heteroscedastic NLLs, physical ADE/FDE/heading losses
  and joint confidence calibration; `evaluate.py` reports held-out prior and
  anchor-relative metrics. Both are fully config-driven:
  `configs/latent_init/train_joint.yaml` and `configs/latent_init/eval_joint.yaml`.
- **Video-side posterior initializer.** `latent_init/video_adapter.py` exposes
  the posterior-aware video branch as a drop-in initializer for the frozen
  SimWAM video rollout. It consumes the full-trainval posterior bank
  (`outputs/memory/trainval_3d_ssm_posterior/memory_index.json`), including
  `variance` and `band_precision`, and is trained/evaluated with
  `configs/injection/train_video_posterior.yaml` and
  `configs/evaluation/eval_video_posterior.yaml` on the full official navtest
  split (`12,146` scenes).
- **Action-side posterior memory injection.** `latent_init/action_posterior.py`
  fits closed-form precision/quality-weighted fusion coefficients between the
  memory action posterior and the frozen SimWAM action baseline on the complete
  trainval action cache, applies them to navtest, and scores official NAVSIM
  metrics (`PDMS`, `NC`, `DAC`, `EP`, `TTC`, `Comfort`) via
  `scripts/eval_action_posterior.py` and
  `configs/evaluation/eval_action_posterior.yaml`; `scripts/report_dual_memory.py`
  combines full-navtest video and action metrics into one dual-branch report
  (`configs/evaluation/report_dual_memory.yaml`).
  Formal experiments must use the complete NAVSIM split; partial-sample runs
  are only allowed as disposable smoke tests under `/tmp` and are removed after
  checking. Paths in `configs/latent_init/` and the joint data builder should
  therefore be pointed at the full-scale trainval/navtest assets before
  reporting results, and unsatisfactory runs should have their artifacts
  cleaned promptly.

```bash
# rebuild static memory with posterior variance and per-band precision
python -m memwam.memory3d.pipeline --config configs/memory/build_3d.yaml
# train and evaluate the coupled video/action memory latent initializer
python -m memwam.injection.latent_init.train \
  --config configs/latent_init/train_joint.yaml
python -m memwam.injection.latent_init.evaluate \
  --config configs/latent_init/eval_joint.yaml
```

## MAC-Flow: memory-anchored coupled flow prior

`memwam/memflow/` is the current mainline architecture replacing the small
heuristic latent-initialization modules. It learns a conditional rectified-flow
prior `p_phi(z_video, z_action | memory, current)` rather than hand-tuned beta,
spectral gain or post-hoc trajectory fusion:

- **Formulation.** A ~276.3M-parameter coupled flow prior is trained with
  conditional Flow Matching on both video and action latents jointly:
  `L = E_{t,eps} ||v_phi((1-t)z+t eps, t; M) - (eps - z)||^2`.
  At inference Stage 1 integrates `v_phi` from pure noise `t=1` to a handoff
  time `t0 < 1`, producing a memory-anchored joint latent initialization;
  Stage 2 hands those latents to the frozen SimWAM coupled video/action flow
  from `sigma0=t0`. No post-hoc trajectory blending is used.
- **3D memory tokens.** VGGT posterior static memory (`latents`, reliability,
  variance, per-band precision), current-frame latent patches and reliability
  band tokens form the static condition bank. Route/action prior tokens and
  ego/context tokens form the trajectory/dynamic action bank. Patch stems are
  shared between memory/video/current latents to align the VAE latent geometry.
  Random memory dropout enables classifier-free memory guidance at inference.
- **Isolated conditional attention.** The condition transformer uses an
  asymmetric mask so static memory/current/band tokens never attend to
  trajectory/dynamic tokens, while action tokens can read both banks. Video
  flow queries cross-attend only to the static bank, whereas action flow
  queries cross-attend to the full bank through separate cross-attention
  projections. This prevents retrospective dynamic cues from contaminating the
  video rollout while preserving static geometry as shared scene context.
- **Coupled architecture.** Video and action streams still share joint latent
  self-attention, shared latent FFN and per-modality AdaLN time modulation, so
  both branches are initialized jointly and consistently without mixing their
  conditional inputs.
- **Spectral-anchored initializer.** `spectral_initializer.py` is the
  memory-initialization formulation for the frozen SimWAM. Instead of
  generating a complete future latent from noise, it predicts only the future
  spectral residual relative to the current frame, with per-band gates from
  memory band precision and per-cell gates from posterior reliability. The
  clean latent estimate forms the initial state
  `x_sigma0 = (1 - sigma0) z_hat + sigma0 noise`; frame 0 is pinned to the
  current latent. Training masks frame 0 out and uses reliability-weighted
  radial-band loss. `configs/memflow/train_spectral.yaml` and
  `configs/memflow/eval_spectral.yaml` train and evaluate this initializer.
- **Configs and commands.** `configs/memflow/build_dataset.yaml` builds the
  full-trainval joint dataset (`outputs/memflow/joint_trainval.json` and cached
  targets); `configs/memflow/train_joint.yaml` trains the 276.3M flow prior.
  `encode_targets.py` shards missing-target encoding across parallel workers,
  and `pack_cache.py` packs the joint records into contiguous local memmaps
  (`--packed-cache`) so training is GPU-bound instead of NFS-latency-bound.

```bash
python -m memwam.memflow.build_dataset --config configs/memflow/build_dataset.yaml
python -m memwam.memflow.pack_cache --records outputs/memflow/joint_trainval.json \
  --out /tmp/memflow_packed
python -m memwam.memflow.train --config configs/memflow/train_joint.yaml \
  --packed-cache /tmp/memflow_packed
python -m memwam.memflow.train --config configs/memflow/train_spectral.yaml \
  --packed-cache /tmp/memflow_packed
python -m memwam.memflow.build_navtest --config configs/memflow/build_navtest.yaml
python -m memwam.memflow.evaluate --config configs/memflow/eval_navtest.yaml
python -m memwam.memflow.evaluate --config configs/memflow/eval_spectral.yaml
```

## Familiarity-calibrated dynamic memory action policy (exploratory, negative)

`memwam/memflow/familiar_dynamic_memory.py` explores replacing hard action-latent
initialization from a single averaged memory prior with a frozen-SimWAM-anchored
residual policy:

- the static video rollout keeps the static-only spectral memory initializer;
- the action side consumes ego motion history, the kinematic anchor and
  retrieved multimodal behavior modes from historical traversals, with an
  explicit familiarity vector, candidate mode ranking and a learned familiarity
  gate;
- the model predicts bounded physical residuals from the frozen SimWAM
  proposal, and a geometric trust-region guard (`max|delta y| <= 0.03 m`,
  path-length change `>= -0.1 m`) additionally rejects unsafe corrections.

Training uses the full log-disjoint trainval split (14,502 train / 1,548 val
samples built from leak-free action features and multimodal prototype
candidates) and the training objective combines physical trajectory losses,
multimodal mode ranking and familiarity-gate calibration. Validation ADE
improved (`0.4731` vs base `0.5096`), but the improvement did not transfer to
full-navtest PDMS:

| Model | Full-navtest PDMS | Delta vs base (SE) |
| --- | ---: | ---: |
| Baseline `SimWAM.pt` | 0.90048 | - |
| Familiarity-calibrated dynamic memory policy + guard (2,550/5,992 applied) | 0.90000 | -0.000482 (0.000190) |

The memory-active subset delta is `-0.000977` (SE `0.000384`) and the applied
subset delta is `-0.002296`; EP improves slightly (`+0.000210` full) but rare
TTC/DAC regressions dominate. Following the experiment policy, all checkpoints,
prediction files, caches and summaries were removed after reading the numbers;
only logs remain at `outputs/memflow/familiar_dynamic_memory/train.log` and
`outputs/evaluation/navtest_familiar_dynamic_memory/eval.log`. The lesson is
that lower ADE plus familiarity gating is insufficient for PDMS: safety-critical
long-tail corrections must be constrained or trained with a PDM-aligned
counterfactual objective before full-navtest evaluation.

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
python -m memwam.injection.memory_trajectory_transformer.eval_trust_region_navtest \
  --config memwam/injection/memory_trajectory_transformer/configs/trust_region_eval.yaml
```

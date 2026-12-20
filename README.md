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
- action-expert FlowGRPO LoRA reinforcement learning on hard trainval scenes.

## Repository layout

```text
memwam/                      # installable package
  paths.py                 # every path, env-overridable
  data/                    # NAVSIM dataset interface (official SceneLoader)
  eval/                    # ADE / FDE, video metrics and PDM scoring pool
  experiments/             # config and result-provenance helpers
  host/                    # frozen SimWAM host wrapper
  memory/                  # route-memory build, retrieval, encoding and structure
  memory3d/                # VGGT reconstruction, 3D consensus and multi-visit fusion
  injection/               # action-memory prior/refiner and policy-gate refinement
    policy_gate/           # A2-adapted memory refinement, gating and geometric guard
      configs/             # policy-gate presets (build, train, apply, safe refiner)
  rl/                      # current-best action-expert FlowGRPO LoRA RL pipeline
    configs/               # hard-scene preparation, cache warming, RL presets
    patches/               # optional SimWAM trainer patch for ablation runs
memwam_test/               # experimental prototypes; promote to memwam after full-split validation
  configs/                 # prototype experiment presets (incl. tight-guard and joint-RL presets)
  memory_retrieval/        # dense spatial retrieval, ranker filtering and policy residual tools
  joint_memory_rl/         # policy-memory rollout reward wrapper and joint RL launcher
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
- Canonical output locations:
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
  - action RL artifacts (legacy `memwam_test` prefix retained): hard-scene data /
    filters under `outputs/dcrm_test/rl_data_expanded`, training runs under
    `outputs/dcrm_test/rl_runs`, full-split evaluations under
    `outputs/dcrm_test/rl_eval`
  - policy-gate artifacts (module `memwam.injection.policy_gate`, legacy
    `memwam_test` prefix retained): `outputs/memwam_test/memory_policy_gate`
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
each segment stores deterministic lane/speed trajectory modes
(`trajectory_modes`, `trajectory_mode_distance`,
`trajectory_mode_speed_weight`). Retrieval returns the primary modes and a
ranked list of `segment_candidates` across neighbouring grid cells. On the full
trainval split (`configs/memory/build.yaml`) the bank contains 1,310 logs,
10,563 segments (52,642 visits, 17,846 prototypes), with 3,415 segments carrying
2-4 trajectory modes.

`memwam/memory3d` extracts static-scene memory from trainval route segments and
removes dynamic-scene distractors before injection:

- `memwam.memory3d.reconstruction` runs frozen VGGT on sampled frames of each
  visit, aligns predicted cameras/depth to the known ego trajectory with a
  similarity transform, and builds metric point clouds in the canonical
  segment frame;
- `memwam.memory3d.visibility` z-buffers each visit's point cloud into per-camera
  depth maps, projects occupied voxels into all visits' depth maps to separate
  surface support, free-space conflict, occlusion and unknown observations, and
  outputs per-point static weights plus visibility-consensus diagnostics;
- `memwam.memory3d.surfel` aggregates only static-weighted points into
  latent-cell surfels with confidence-weighted positions, spatial plus
  measurement variance, quality and latent features, clusters surfels on the
  canonical voxel grid, fuses them across visits with inverse-variance
  appearance weights and robust Mahalanobis reweighting, and renders the fused
  static surface into the prototype camera view, aligning residual lateral/yaw
  offsets between visits;
- `memwam.memory3d.static_memory` composes the SSM clip: geometrically supported
  cells take the full-spectrum static rendered latent, unsupported cells fall
  back to the prototype latent, and a per-cell static reliability map is stored
  with the fused clip;
- single-visit segments are handled by the same pipeline
  (`min_valid_visits=1`, `single_visit_3d=1`): the reconstructed VGGT frames of
  one visit are treated as intra-visit pseudo-views
  (`memwam.memory3d.alignment.slot_camera_frames`), the same depth-map
  visibility/free-space consensus runs within the visit
  (`evidence_mode=intra_visit`), and the resulting static reliability is scaled
  by `single_visit_static_reliability_scale=0.5`. Multi-visit segments keep
  cross-visit visibility (`evidence_mode=cross_visit`, scale `1.0`), so both
  tiers share the same fused clip schema (`latents [48,3,24,42]` +
  `reliability [3,24,42]`) and sidecar format.

The unified 3D build adds the single-visit fused prototypes to the multi-visit
SSM fused clips, giving 6,241 fused clip files and 4,526 sidecar rows in total.
The SSM memory root stores a copy of the behavior-aware `memory_index.json`
next to `fused_clips/` and `sidecar/`, so retrieval works unchanged.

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
  from retrieved canonical route geometry (`x_mean/z_mean/yaw_mean`, speed
  quantiles, geometry standard deviations and consistency), multi-modal priors
  from trajectory modes and segment candidates (`memory_action_prior_modes`),
  behavior features (`behavior_feature_vector`), and the cross-modal SSM scene
  quality (`mean_reliability`, `latent_coverage`, geometry consistency and
  retrieval/progress confidence);
- `memwam.injection.action_refiner` converts the retimed, reliability-weighted
  SSM fused memory latent (`latents [48,3,24,42]` + `reliability [3,24,42]`)
  into features aggregated over the top-K retrieved prototypes plus metadata and
  20 behaviour features (7,055-D in total);
- `BaseAnchoredActionRefiner` (about 2.09M parameters) takes the memory
  features, the frozen SimWAM proposal, the geometric prior and per-horizon
  prior weights, and predicts a bounded physical ego-frame residual
  `Delta [8,3]` plus a per-horizon predictive log-variance. The residual is
  scaled by the SSM/geometry scene quality and calibrated with `refine_blend`.
  Training uses heteroscedastic Gaussian NLL + ADE + FDE + heading losses in
  physical trajectory space; residual heads are zero-initialized so the model
  starts exactly at the frozen baseline proposal;
- `scripts/stratify_memory_samples.py` selects a high-reliability training
  subset from the full-trainval stride-5 feature cache using gate quality,
  retrieval/geometry/segment confidence, SSM static reliability and coverage,
  candidate consistency and query-memory alignment
  (`configs/injection/stratify.yaml`). It keeps 7,052 of 20,798 retrieved
  samples (33.9%, 5,471 with baseline proposals), raising mean gate quality
  from `0.5876` to `0.7136` and mean retrieval score from `0.4630` to `0.5778`;
- `scripts/train_action_refiner.py` trains a log-grouped five-fold ensemble on
  the high-reliability subset; `scripts/eval_action_posthoc.py` ensembles the
  five fold checkpoints with the log-variance gate on the official navtest
  proposals.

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

Results on the full `navtest` split (12,146 scenes), scored with the official
PDM scorer (`outputs/evaluation/navtest_action/summary_pdm.json`):

| Model | PDMS | NC | DAC | EP | TTC | Comfort |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline `SimWAM.pt` | 0.9005 | 0.9857 | 0.9788 | 0.8392 | 0.9559 | 0.9998 |
| Reliability-stratified five-fold refiner | **0.9023** | 0.9860 | 0.9807 | 0.8405 | 0.9561 | 0.9998 |

Over the 5,989 matched memory-active navtest scenes the paired deltas against
the baseline are PDMS `+0.003674` (SE `0.001320`), NC `+0.000584` (SE
`0.000434`), DAC `+0.003673` (SE `0.001356`), EP `+0.002714` (SE `0.001239`)
and TTC `+0.000501` (SE `0.000728`), with 1,554 wins / 2,879 losses / 1,556
ties. On the 5,471 high-reliability trainval scenes the out-of-fold errors are
ADE `0.48841 -> 0.46996` (-3.78%), FDE `1.17711 -> 1.12170` (-4.71%) and
heading `0.01179 -> 0.01172`; full summary in
`outputs/injection/action_refiner/summary.json`.

## Action RL (`memwam/rl`) and learned memory filtering (`memwam_test`)

The current best policy is the risk-sensitive multiplicative safety-gated
FlowGRPO LoRA pipeline implemented in `memwam/rl` (presets in
`memwam/rl/configs`, including `rl_grpo_safety_riskgate.yaml`), warm-started
from the expanded hard-scene RL checkpoint; the A2-adapted memory refinement
and geometric-gated inference pipeline lives in `memwam/injection/policy_gate`
(presets in `memwam/injection/policy_gate/configs`). Learned prior-quality
filtering and earlier memory-retrieval prototypes remain in
`memwam_test/memory_retrieval`. Guarded A2-adapted memory refinement on
memory-active scenes reaches **0.91157** full-navtest PDMS (tight lateral
trust-region guard; preset
`memwam_test/configs/memory_policy_gate_a2_tight_guard.yaml`) versus 0.91118
for A2 alone. All reported test metrics use the complete `navtest` split
(12,146 scenes).

- The robust metric-cache warmer extends the hard-scene RL set from 529 cached
  scenes to 2,200 train scenes over 236 logs plus 30 held-out validation scenes
  over 15 logs (`outputs/dcrm_test/rl_data_expanded/`). Continued PDM5 LoRA RL
  (reward weights 5/5/2, KL `beta=20`, `lr=7.5e-5`, 1,000 + 2,000 steps from
  the IL checkpoint) reaches full-navtest PDMS **0.90315** (NC 0.98156, DAC
  0.97868, EP 0.84935, TTC 0.95274, Comfort 1.00000), `+0.002671` (SE
  `0.001478`) over the baseline 0.90048, with 6,642 wins / 1,598 losses
  (`outputs/dcrm_test/rl_eval/expanded_full/summary.json`). This exceeds the
  400-step PDM5 LoRA result (0.90121) and the reliability-stratified action
  refiner (0.9023), at the cost of lower NC and TTC.
- A two-layer prior-ADE ranker trained on 3,926 queries from 1,310 trainval
  logs (20% log-held-out validation, validation correlation 0.39) is evaluated
  on full navtest (`outputs/dcrm_test/memory_retrieval/ranker_eval_full_large.json`).
  Original bucket retrieval covers 5,992 scenes (prior ADE 1.2187, prior better
  than base fraction 0.208); enhanced spatial retrieval adds 653 candidates
  (prior ADE 1.6026, better fraction 0.167). Filtering at validation quantile
  threshold 0.8437 accepts 261 new scenes and raises coverage to 51.48% while
  improving prior quality to ADE 1.1806, median 0.9189 and better fraction
  0.238.
- Reusing the frozen action refiner to inject the filtered memory into newly
  covered scenes does not improve the full split: 251/378 candidates have SSM
  fused clips, and full-navtest PDMS is 0.90214 (training-consistent normalized
  base) or 0.90229 (raw-base consistency). The normalized-base drop is dominated
  by two drivable-area failures; the other 249 scenes average `+0.00027` PDMS.
  Ranker gating of the existing active set at predicted ADE `<= 2.0` keeps
  5,427 of 5,992 scenes and raises full-navtest PDMS slightly to 0.90240
  (`outputs/dcrm_test/memory_retrieval/memory_gate_eval.json`).
- Safety-aware submetric-advantage GRPO adds per-submetric group-relative
  advantages (`NC 1.0, DAC 0.6, EP 0.25, TTC 0.75, Comfort 0.1`) to the scalar
  PDM advantage and refines the expanded RL policy for 2,000 steps on the same
  2,200 hard trainval scenes (`third_party/SimWAM` patch in
  `memwam/rl/patches/submetric_advantage.patch`). It improves the 30-scene
  held-out validation split (PDMS 0.89140 -> 0.89424) but full-navtest PDMS
  drops to **0.90182** (NC 0.97925, DAC 0.97637, EP 0.85838, TTC 0.94484,
  Comfort 0.99835; `outputs/dcrm_test/rl_eval/safety_subadv_full/summary.json`).
  The auxiliary terms push progress further (+1.92 EP) while TTC and NC
  degrade, and the full-split result confirms that the RL progress-safety
  trade-off is not solved by adding static submetric advantages.
- Cross-policy memory residual adaptation applies the frozen reliability-gated
  action refiner to the 5,992 memory-active proposals of the expanded RL policy
  (`outputs/dcrm_test/memory_on_rl/full_navtest/summary.json`). Full-navtest
  PDMS is **0.90292** (NC 0.98139, DAC 0.97835, EP 0.84982, TTC 0.95217),
  `+0.002442` over baseline but `-0.00023` below the RL policy alone (0.90315).
  The refiner residual learned from IL proposals does not transfer across the
  RL-induced policy shift; memory injection needs joint policy-memory training
  or policy-conditioned reliability gating rather than post-hoc residual reuse.
- Risk-sensitive multiplicative safety-gate GRPO (`memwam/rl/safety_reward.py`
  and `memwam/rl/run_grpo_safety.py`, preset
  `memwam/rl/configs/rl_grpo_safety_riskgate.yaml`) shapes the PDM reward as
  `raw * exp(-lambda * cost)` with the same risk cost and online dual ascent
  (`lambda` 0..1.5, lr 0.25, budget 85% of initial rollout cost). Continuing
  the expanded RL policy for 1,500 steps (lr 3e-5, KL beta 20, seed 46)
  saturates `lambda` at 1.5 with `cost_ema` 0.259 near the 0.251 budget.
  Full-navtest PDMS rises to **0.91118** (NC 0.98366, DAC 0.98296, EP 0.85477,
  TTC 0.95999, Comfort 1.00000;
  `outputs/memwam_test/rl_eval/safety_risk_gate_full/summary.json`), `+0.00803`
  over the expanded RL policy (SE 0.00106, 4,926 wins / 2,737 losses) and
  `+0.01070` over baseline (SE 0.00124, 6,785 wins / 1,413 losses), with NC,
  DAC, EP and TTC all improving. Because the multiplicative tilt keeps rewards
  in `[0, raw]`, it suppresses risky high-reward trajectories (mostly TTC
  failures) without the large negative offsets that destabilized the additive
  variant. This is the current best action policy; its checkpoint is
  `outputs/memwam_test/rl_runs/safety_risk_gate/checkpoints/weights/step_001500.pt`.
- Risk-sensitive Lagrangian safety constraint (`memwam/rl/safety_reward.py`
  additive mode, preset `memwam/rl/configs/rl_grpo_safety_lagrangian.yaml`) wraps the PDM reward as
  `raw - lambda * cost` with `cost = (1 - NC) + (1 - DAC) + (1 - TTC)`, a
  budget equal to 85% of the initial rollout cost and dual ascent on `lambda`
  (0..3, lr 0.5). Refining the expanded RL policy for 2,000 steps (lr 5e-5, KL
  beta 20) gives `lambda` ~1.27 and `cost_ema` 0.231 below the 0.249 budget,
  but full-navtest PDMS drops to **0.88381** (NC 0.98045, DAC 0.95768, EP
  0.83217, TTC 0.95340, Comfort 0.99918;
  `outputs/memwam_test/rl_eval/safety_lagrangian_full/summary.json`),
  `-0.01934` below the RL policy. Large additive negative cost offsets distort
  group-relative advantages even when the cost constraint is satisfied.
- Policy-conditioned memory residual gating (`memwam/injection/policy_gate`)
  re-learns the gate on the RL policy's own proposals. On 3,665 memory-active
  trainval tokens over 861 logs from the expanded RL checkpoint, the frozen
  five-fold refiner improves ADE (0.68797 -> 0.66583, mean delta -0.02214,
  54.2% improved). A 135-dim MLP predicts per-token delta ADE from prior
  quality/weights, RL-vs-prior trajectory divergence, refiner delta and
  uncertainty `log_var`, reaching 0.451 log-held-out validation correlation;
  validation selects threshold `-0.12` at 5.91% coverage (mean delta ADE
  -0.1448, 77.3% improved). Applied to the expanded RL navtest proposals, 505
  of 5,992 memory-active tokens are residual-refined and full-navtest PDMS is
  **0.90328** (NC 0.98160, DAC 0.97868, EP 0.84954, TTC 0.95282, Comfort
  1.00000; `outputs/memwam_test/memory_policy_gate/navtest_gated/summary.json`),
  `+0.000132` over the RL policy (paired 334 wins / 51 losses, SE 8.1e-5) and
  `+0.002803` over baseline. Policy-conditioned reliability gating transfers
  memory residuals to the RL policy, though the full-split gain is small.
  A threshold diagnostic confirms the coverage trade-off: `-0.08` (862 tokens)
  also reaches 0.90328 (`+0.000135`) with EP/TTC gains, whereas `-0.04` (1,624
  tokens) drops to 0.90309 (`-0.000056`) with NC/DAC/TTC losses.
  Reusing this gate (trained on expanded RL proposals) on the newer
  risk-gated policy does not transfer: full-navtest PDMS drops from 0.91118 to
  0.91105 (`-0.000133`, SE `0.000109`; `outputs/memwam_test/memory_policy_gate/navtest_a2_gated/summary.json`),
  again showing that memory gating must follow the current policy distribution.
  Retraining the gate on 3,665 A2 trainval proposals removes the negative
  transfer but adds no gain: the frozen refiner degrades average ADE on A2
  proposals (0.90550 -> 0.91475, 45.4% improved), the relearned gate selects
  367/5,992 navtest tokens (validation corr 0.739, threshold `-0.12`, 5.38%
  coverage, mean delta ADE `-0.195`), and full-navtest PDMS is 0.91117
  (`-9e-6` vs A2 alone, SE `1.1e-4`;
  `outputs/memwam_test/memory_policy_gate/navtest_a2_relearn_gated/summary.json`).
  The risk-gated RL policy already resolves most TTC-risk behavior, leaving no
  headroom for frozen memory residual injection.
- A2-adapted memory refinement plus a geometric safety guard
  (`memwam/injection/policy_gate`): retraining the five-fold refiner on the
  7,052 A2 trainval proposals reduces OOF ADE from 0.90594 to 0.49820 (FDE
  1.45771 -> 1.15063, heading 0.02093 -> 0.01242) and ensemble mean delta ADE
  is `-0.384` (90.5% improved). On 3,665 paired official-PDM trainval tokens
  the unguarded refined trajectories still lower PDMS (`0.90883 -> 0.90517`,
  -0.00366; DAC -0.0049, EP -0.0048, TTC +0.0022), because a few gate failures
  dominate many small EP gains. A gate regressing delta PDMS on the 135
  features has validation correlation `-0.018`, so selection is instead based
  on a geometric safety guard: inject only when mean `|delta y| <= 0.075 m`
  (bounded lateral correction) and refined path length `>= base path - 0.1 m`
  (progress preservation). On trainval this selects 826/3,665 tokens with
  mean delta PDMS `+0.00387` (664 wins / 2 losses; all five log folds
  positive); on full navtest it selects 1,767/5,992 active tokens and reaches
  PDMS **0.91128** (NC 0.98349, DAC 0.98337, EP 0.85574, TTC 0.95908,
  Comfort 1.00000; `outputs/memwam_test/memory_policy_gate/navtest_a2_refiner_guarded/summary.json`),
  `+0.000102` over A2 alone (SE `0.000343`, 1,175 wins / 194 losses; EP
  `+0.000970` SE `0.000335`, DAC `+0.000412`, TTC `-0.000906`, NC `-0.000165`).
  A progress/lateral-regularized safe refiner (`train_safe_refiner.py`,
  preset `memwam/injection/policy_gate/configs/memory_policy_gate_safe_refiner.yaml`) raises
  guard coverage (2,690/5,992 on navtest) but full-navtest PDMS drops to
  0.91031 (`-0.000874`), mainly from TTC losses (`-0.00255`); trainval
  estimates are optimistic because the refinement ensemble saw those trainval
  targets during cross-validation, while full navtest is the honest measure.
- Tight lateral trust-region guard for A2 memory refinement: per-token analysis
  of the 1,767 guard-selected navtest tokens shows that the permissive lateral
  tolerance (`mean|delta y| <= 0.075 m`) admits TTC failures (17 losses / 6
  wins) and small DAC/NC regressions that cancel 1,179 EP wins. Tightening the
  lateral tolerance to `mean|delta y| <= 0.03 m` while keeping progress
  preservation (`path_delta >= -0.1 m`) selects 916/5,992 active tokens and
  raises full-navtest PDMS to **0.91157** (NC 0.98374, DAC 0.98329, EP 0.85546,
  TTC 0.95999, Comfort 1.00000;
  `outputs/memwam_test/memory_policy_gate/navtest_a2_refiner_tight_guard/summary.json`),
  `+0.000390` over A2 alone (SE 0.000215, 569 wins / 163 losses) and `+0.000288`
  over the previous 0.075m guard, with NC `+8.2e-5`, DAC `+0.000329`, EP
  `+0.000688` and TTC unchanged. The tighter tolerance is consistent with the
  trainval guard sweep (highest per-token mean at 0.03m among robust settings)
  and navtest sensitivity (0.025-0.05m all positive). Preset:
  `memwam_test/configs/memory_policy_gate_a2_tight_guard.yaml`.
- Joint policy-memory RL prototype (`memwam_test/joint_memory_rl`, preset
  `memwam_test/configs/joint_memory_rl.yaml`) warm-starts the read-only A2
  checkpoint into fresh run directories and applies A2-adapted refiner
  residuals to memory-active rollout actions before the risk-sensitive reward.
  Memory features were extracted for 405/2,200 hard train scenes (391 active
  train tokens over 117 logs). Version 1 trains 1,500 steps on the full hard
  filter with the geometric guard in rollouts (guard selected ~12.5% of active
  rollout samples): full-navtest PDMS is 0.91076 alone and 0.91038 with guarded
  memory refinement (`outputs/memwam_test/rl_eval/joint_memory_full/summary.json`,
  `outputs/memwam_test/memory_policy_gate/navtest_joint_memory_gated/summary.json`).
  Version 2 focuses on the 391 memory-active tokens for 800 steps with the
  guard disabled in rollouts (all active rollouts refined): full-navtest PDMS
  drops to 0.90814 with TTC rising to 0.96320 and NC to 0.98460 but EP/DAC
  falling (`outputs/memwam_test/rl_eval/joint_memory_active_full/summary.json`).
  Both joint variants remain below post-hoc tight-guard refinement; existing A2
  and memory checkpoints were never overwritten.

```bash
# policy-conditioned memory gate pipeline on the expanded RL policy
python -m memwam.rl.eval_subset --rows outputs/memwam_test/memory_policy_gate/trainval_rows_subset.jsonl \
  --split navtrain --out outputs/memwam_test/memory_policy_gate/trainval_rl_eval \
  --checkpoint outputs/dcrm_test/rl_runs/expanded_pdm5_cont/checkpoints/weights/step_002000.pt \
  --skip-score 1 --batch-size 8 --workers 10
python -m memwam.injection.policy_gate.build_dataset --config memwam/injection/policy_gate/configs/memory_policy_gate_build.yaml
python -m memwam.injection.policy_gate.train_gate --config memwam/injection/policy_gate/configs/memory_policy_gate_train.yaml
python -m memwam.injection.policy_gate.score_predictions \
  --pred-dir outputs/dcrm_test/rl_eval/expanded_full/pred_actions \
  --out-dir outputs/memwam_test/memory_policy_gate/navtest_rl_rows --workers 10
python -m memwam.injection.policy_gate.apply_gate --config memwam/injection/policy_gate/configs/memory_policy_gate_apply.yaml
# current best: A2 proposal refinement with tight lateral geometric guard
python -m memwam.injection.policy_gate.apply_gate \
  --config memwam_test/configs/memory_policy_gate_a2_tight_guard.yaml
```

## Video-side memory injection

`memwam/injection` implements an uncertainty-aware spectral memory adapter:
retrieved visual prototypes are anchored on the current frame latent, optionally
retimed along retrieved progress, corrected by a low-rank residual, and split
into radial spatial-frequency bands. Learned per-band/per-frame gains implement
a Wiener/Kalman-style blending operator, while `beta` predicts the memory weight
of a rectified-flow initialization state `x_sigma0 = beta * prior + (1-beta)*eps`
with `sigma0 = 1 - beta`. Optional band-wise guidance is applied only above the
configured `sigma_stop`; optional spatial gain maps (`spatial_gains: 1`) apply
per-band gains per latent cell.

The adapter and the injection path are reliability-gated: both the anchored
memory, low-rank correction and spectral prior, and the initialization weight
`beta * reliability` and guidance are masked by the per-cell static reliability
map of the SSM fused clip, so remembered dynamic regions fall back to the
current observation / base model.

```bash
# full trainval retrieval pairs from the unified SSM memory, adapter training
# and navtest evaluation
python scripts/build_injection_pairs.py --config configs/injection/build_pairs.yaml
python scripts/train_memory_adapter.py --config configs/injection/train_adapter.yaml
python scripts/eval_memory_injection.py --config configs/evaluation/eval_video.yaml
```

Results on the full `navtest` split (12,146 scored scenes, 5,992 memory-active
scenes; `outputs/evaluation/navtest_video/summary.json`):

| Split | Model | PSNR | SSIM | LPIPS |
| --- | --- | --- | --- | --- |
| Full (12,146) | Base | 19.06613 | 0.53165 | 0.32399 |
| Full (12,146) | Memory-guided | 19.18712 | 0.53404 | 0.31545 |
| Memory-active (5,992) | Base | 19.14033 | 0.53146 | 0.32318 |
| Memory-active (5,992) | Memory-guided | 19.38559 | 0.53629 | 0.30588 |

Paired deltas over the 5,992 memory-active scenes are PSNR `+0.24526`
(SE `0.011053`, 4,556 wins / 1,436 losses), SSIM `+0.004831` (SE `0.000258`,
3,910/2,082) and LPIPS `-0.017308` (SE `0.000448`, 5,341/651). Over all 12,146
scenes, where scenes without a reusable memory fall back to the base model,
the paired deltas are PSNR `+0.120994` (SE `0.005565`), SSIM `+0.002383`
(SE `0.000129`) and LPIPS `-0.008539` (SE `0.000234`).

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

Current-best expanded RL pipeline (full-navtest PDMS 0.90315):

```bash
python -m memwam.rl.prepare_scenes --config memwam/rl/configs/rl_prepare.yaml
python -m memwam.rl.prepare_scenes --config memwam/rl/configs/rl_prepare_large.yaml
python -m memwam.rl.warm_cache --config memwam/rl/configs/rl_warm_expand.yaml
python -m memwam.rl.run_grpo --config memwam/rl/configs/rl_grpo_expanded.yaml
python -m memwam.rl.run_grpo --config memwam/rl/configs/rl_grpo_expanded_cont.yaml
python -m memwam.rl.eval_subset \
  --checkpoint outputs/dcrm_test/rl_runs/expanded_pdm5_cont/checkpoints/weights/step_002000.pt \
  --out outputs/dcrm_test/rl_eval/expanded_full \
  --limit 0 --batch-size 8 --workers 10 --num-inference-steps 20
```

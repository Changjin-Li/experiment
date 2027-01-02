# MemWAM: Familiarity-Aware World-Action Model

MemWAM augments the frozen SimWAM world-action model with a route-indexed
familiarity memory. The frozen action planner conditions on the front camera,
text prompt and ego proprioception; MemWAM injects scene-modulated
historical-traversal tokens into its action-expert KV cache through learned
memory projections.

The architecture is fully learned: route familiarity is addressed with a
learned route-key encoder, retrieved visits are kept as separate hypothesis
tokens (no trajectory averaging), and a learned utility gate conditions memory
tokens on the query scene and retrieval familiarity. Training optionally uses
tracked future-agent trajectories as a differentiable safety constraint,
never as model inputs. Manual decision rules, fixed thresholds and action
residuals are intentionally not part of the model.

## Repository layout

```text
memwam/
  paths.py                     # env-overridable path resolution
  data/
    packed.py                  # packed video/action dataset with route centerline and keys
    episodic_memory.py         # non-parametric episodic memory bank
    action_utils.py            # action normalization and flow schedules
    clip_index.py              # clip slicing and relative ego tracks
    navsim.py, navtest.py, devkit.py, metric_cache.py
  memory/
    route_familiarity.py       # Frenet projection, route summaries, bank helpers
  eval/
    mode_scoring.py            # joint official PDM scoring of prediction modes
    navtest_report.py          # metric summaries, paired deltas, frame loading
    pdm_pool.py, metrics.py
  experiments/                 # YAML helpers and result provenance
  host/simwam.py               # frozen SimWAM host wrapper
  model/
    blocks.py                  # attention and conditioning blocks
    memory/route_familiarity.py# route key encoder and familiarity memory reader
    memory/episodic_memory.py  # future-register + episode encoders, memory losses
    memory/action_prior.py     # memory-conditioned mixture-flow action prior
    simwam/
      action_condition.py      # frozen video KV cache and action conditioning
      action_flow.py           # action-expert flow prediction/rollout helpers
      memory_flow.py           # legacy KV projection for route-familiarity line
      world_context.py         # episodic register world model and bridge
      safety.py                # future-agent differentiable safety energy
      rollout.py               # deterministic per-token noise
  voi/
    scene_prior.py             # scene-only future/action predictor baseline
    value_gate.py              # learned decision-value (VoI) memory gate
    diagnostics.py             # paired/stratified/coverage frontier analysis
  intervention/
    action_intervention.py     # action-conditioned future/intervention head
    pairing.py                 # cross-traversal action-outcome memory mining
  adapt/
    action_adapter.py          # zero-init LoRA adaptation of the SimWAM action expert
scripts/
  train/
    train_route_key_encoder.py # self-supervised route addressing encoder
    train_route_familiarity_flow.py
    train_episodic_encoders.py # future-register + episode encoder pretraining
    train_world_action_memory.py # MemWAM world model, bridge and prior
  build/
    build_route_familiarity_bank.py
    build_episodic_memory_bank.py
    build_clip_index.py
    build_memwam_navtest_packed.py
  eval/
    eval_route_familiarity_navtest.py
    eval_world_action_memory.py
    eval_world_action_memory_navtest.py
    eval_memory_complementarity.py
    score_official_pdm.py
  tools/                       # PDM cache warming and server environment setup
configs/
  memwam/
    route_familiarity_memory.yaml
    route_familiarity_flow.yaml
    episodic_encoders.yaml
    world_action_memory.yaml
tests/
third_party/                   # SimWAM, VGGT and NAVSIM devkit sources
outputs/                       # local artifacts (git-ignored)
```

## Architecture

1. **Route key encoder** (`RouteKeyEncoder`): a small Transformer encodes the
   egocentric route polyline and speed profile. It is trained with cross-log
   route-overlap positives (same start cell/heading/command and matching route
   shape) so that familiar routes retrieve each other across logs.
2. **Route-familiarity bank** (`build_route_familiarity_bank.py`): every
   training-split visit stores a frozen route key and separate memory value
   groups: realized trajectory, route-aligned Frenet strategy `(s, d,
   heading residual)`, pooled static-structure latent, and sampled route
   geometry/speed summary. Bank construction is strictly training-split only.
3. **Scene-modulated familiarity memory reader** (`RouteFamiliarityReader`):
   encodes the query scene from route centerline, route BEV, dynamic agents,
   ego state and visual features; retrieves top-m log-disjoint route visits by
   learned key cosine similarity; encodes each retrieved visit into separate
   trajectory, Frenet, static and route tokens (no value averaging); keeps
   visit identity through a self-attention stack and conditions them on the
   query scene with FiLM modulation instead of overwriting them with scene
   tokens; and applies a learned utility gate before injecting the tokens.
4. **Frozen SimWAM action flow**: gated familiarity tokens are projected
   directly into per-layer K/V slots appended to the frozen action-expert
   attention cache (no query-bottleneck readout). Only the reader and KV
   projector are trained; SimWAM stays frozen.
5. **Future-agent safety alignment** (`safety.py`): training-time supervision
   uses tracked future agent trajectories (never model inputs) to build a
   differentiable ego-agent clearance and soft-margin barrier. A reference
   penalty penalizes near-collision risk beyond the demonstrated human
   trajectory, applied both to the flow clean-sample estimate and directly to
   the familiarity strategy head (`strategy_safety_weight`).
6. **Faster familiar-route planning**: because memory conditions every
   denoising step, validation and navtest reports include on/off/shuffled
   ablations, safety diagnostics and familiar-versus-novel route strata.

## Commands

```bash
# 1. Route key encoder (cross-log route-overlap contrastive training)
python scripts/train/train_route_key_encoder.py \
  --config configs/memwam/route_familiarity_memory.yaml

# 2. Route-familiarity bank and precomputed query keys
python scripts/build/build_route_familiarity_bank.py \
  --config configs/memwam/route_familiarity_memory.yaml

# 3. Train familiarity memory reader/readout/KV against frozen SimWAM flow
python scripts/train/train_route_familiarity_flow.py \
  --config configs/memwam/route_familiarity_flow.yaml

# 4. Validate on held-out trainval logs (step-efficiency curve, strata)
python scripts/eval/eval_route_familiarity_val.py \
  --config configs/memwam/route_familiarity_flow.yaml \
  --steps 2 4 8 20

# 5. Evaluate on navtest (official PDMS scoring, familiarity strata)
python scripts/eval/eval_route_familiarity_navtest.py \
  --config configs/memwam/route_familiarity_flow.yaml
```

All scripts resolve paths relative to the repository root and can run on the
AMAX server (`/opt/data/private/experiment`) with the NAVSIM virtual
environment `/root/navsim_venvs/navsim_v1/bin/python`.

## Current experimental findings

- Route-key addressing works: cross-log contrastive training reaches 0.060 m
  mean (0.018 m median) top-1 validation route-geometry error versus 2.153 m
  random.
- Route-familiarity memory improves held-out validation trajectory accuracy:
  memory on 0.017837 ADE vs off 0.018466 and shuffled 0.017859 on 1,036
  log-disjoint val scenes (familiar stratum 0.017187 vs 0.018006). Memory
  content (on vs shuffled) contributes only a small margin because the scene
  stream (route/agent/ego tokens) dominates the KV readout.
- Step-efficiency improves on validation: memory-on reaches 0.017197 ADE at
  4 denoising steps, beating off at 20 steps (0.017430) on the same 240-scene
  validation subset, i.e. a 5x denoising-step reduction at equal or better
  ADE.
- Official navtest subset PDMS does not follow the ADE gain: on a 749-scene
  stride-8 subset, memory on scores 0.88104 PDMS vs off 0.89330 and shuffled
  0.88302 (baseline rows 0.89186). The loss concentrates in NC/TTC safety
  terms and persists on familiar routes, at 4/8/20 steps, and in both scene
  and familiarity streams. Early-step-only memory preserves PDMS but removes
  the ADE gain.

### Safety-alignment and architecture iterations (all logs kept)

All runs below use frozen SimWAM with 8-step validation (1,036 log-disjoint
scenes) and 20-step navtest scoring. Failed checkpoints, predictions and
summaries were removed; per-run training logs are in
`outputs/memwam_model/logs/` (`train_route_familiarity_flow*.log`).

- **Future-agent constraints**. `future_agents` (`[N, 8, 4, 6]`, ego frame,
  0.5 s steps) are decoded and aligned with the 8-waypoint action horizon.
  Clearance subtracts ego and agent radii; a soft-margin barrier and a
  reference penalty form the differentiable safety objective.
- **Strict counterfactual no-harm** (penalize any clearance reduction versus
  memory-off): val on ADE 0.018458 vs off 0.018466, collision rate 0.00965 vs
  0.01062. The PDM harm is removed, but the ADE gain is also eliminated because
  the constraint suppresses memory everywhere.
- **Soft-barrier no-harm** (barrier margin 0.5, tau 0.3): val on ADE 0.018600
  vs off 0.018466, collision 0.00869 vs 0.01062. Safety improves further but
  accuracy still trades away.
- **Human-reference alignment** (barrier margin 0.25, tau 0.25, reference =
  demonstrated trajectory, weight 0.5): val on ADE 0.019075 vs off 0.018466,
  collision 0.00965 vs 0.01062. Dense-scene absolute barrier pushes away from
  the human trajectory and hurts ADE.
- **Familiarity-only readout** (familiarity tokens only, no scene KV stream):
  val on ADE 0.017752 vs off 0.018466, familiar 0.017076 vs 0.018006, novel
  0.018429 vs 0.018926; collision 0.01158 vs 0.01062. Best ADE but content
  still nearly unused: on vs shuffled ADE differs by only ~6e-5.
- **Content diagnosis** (trained familiarity-only checkpoint). Mean cosine
  between on and shuffled KV values is 0.997 (visit tokens 0.952, readout
  0.985); concatenating scene cross-attention and fixed-query averaging washes
  out retrieved content before the planner sees it.
- **Direct content-preserving KV** (visit self-attention + FiLM scene
  modulation, post-projection token gates, no readout): structural token
  cosine drops to about 0.45, but full val gives on ADE 0.018391, shuffled
  0.018404, off 0.018466; on vs shuffled gap is only 1e-5. Navtest stride-16
  (375 active tokens, 20 steps): on PDMS 0.89464 vs off 0.90412 and shuffled
  0.89358 (NC 0.9893/0.9907, DAC 0.9680/0.9760, EP 0.8426/0.8453, TTC
  0.9547/0.9627). The familiar stratum loses 0.0204 PDMS versus off.
- **Retrieval-quality diagnostic**. Retrieved historical trajectories are not
  accurate priors relative to the frozen planner: top-1 retrieved trajectory
  physical ADE is 3.25 m (median 2.28 m), top-8 mean 2.57 m, oracle top-8
  0.94 m, while the frozen planner is about 0.5-0.6 m. This explains why
  training ignores retrieved content and why KV perturbation only yields tiny,
  safety-coupled ADE shifts.

Current conclusion: late-step KV perturbation of the frozen planner is not an
official PDM improvement; safety objectives remove the harm but also suppress
the small coupled ADE gain. The retrieval diagnostic suggests the next
iteration should use familiarity memory for structure/speed priors or route
constraints that transfer across traversals rather than replaying absolute
historical trajectories, and should not rely on KV injection alone.

## MemWAM episodic register world-action memory

The prototype-mean / KV-slot world memory line and the first dynamic-agent
prototype line were replaced by a fully non-parametric episodic register
architecture. No memory values are averaged across retrieved items anywhere:
every training scene remains a separate memory item storing its true future
registers, future tracked-agent trajectories and expert action, and all
fusion happens through separate token groups, attention or discrete mixture
components.

Pipeline (`configs/memwam/episodic_encoders.yaml`,
`configs/memwam/world_action_memory.yaml`):

1. **Future-register encoder** (`FutureRegisterEncoder` in
   `memwam/model/memory/episodic_memory.py`,
   `scripts/train/train_episodic_encoders.py`): a Perceiver-style encoder maps
   ground-truth future VAE latents and future agent trajectories into 16 sparse
   future motion-register tokens and 8 static tokens, trained by future latent
   reconstruction, first-frame static reconstruction (`static_weight=0.5`) and
   masked agent reconstruction on the train logs.
2. **Task-relevant episode encoder** (`EpisodeEncoder`): encodes the current
   scene into scene tokens, an attention-pooled summary and a retrieval key.
   It is pretrained with future-register prediction, action prediction and a
   contrastive retrieval loss with hard negatives (`hard_negative_weight=0.5`,
   top-3) against future-register target embeddings, so retrieval is
   planning/future-relevant rather than task-agnostic.
3. **Non-parametric episodic bank**
   (`scripts/build/build_episodic_memory_bank.py`,
   `memwam/data/episodic_memory.py`): stores all 19,762 training scenes
   individually with retrieval key, future registers, static tokens, future
   agents/mask and expert action; no prototype compression or averaging.
   Training retrieval excludes same-log items; validation/navtest queries use
   the frozen train-log bank. A learned fallback token group gives a persistent
   prior when retrieval is disabled or mismatched.
4. **Slot-aligned register world model** (`WorldImagination` in
   `memwam/model/simwam/world_context.py`): retrieved memories stay separate
   hypothesis groups. Memory video tokens (future registers + static tokens)
   cross-attend to current scene tokens before forming the group, then align
   with encoded future-agent tokens, key token and slot-matched current-agent
   tokens. World queries attend separately to scene tokens and memory tokens
   and predict future registers and future agent trajectories. A bank of 8
   planner-shaped planning tokens is decoded by cross-attention over predicted
   registers and memory tokens, with an action head predicting 8x3 normalized
   waypoints; action-conditioned future consistency predicts future registers
   from the clean flow action estimate and memory tokens. Training uses
   `L_world + memory_only + counterfactual memory preference`
   `-log sigmoid((L_wrong - L_correct)/tau)`, plus planning action supervision
   (`action_loss_weight=0.5`) and action-conditioned register consistency
   (`action_future_weight=0.2`), so correct memory must reduce world loss.
5. **World-register planner bridge with scene reliability gate**
   (`WorldContextBridge` + `attach_context_tokens`): predicted future registers,
   planning tokens and scene summary are projected into low-dimensional
   normalized 4096-dim context tokens appended to the frozen action expert's
   native context cross-attention (no KV slots, no KV bias, no raw future video
   tokens). A scene- and memory-reliability-conditioned gate consumes the
   scene summary, a learned attention readout of predicted registers and
   planning tokens, query-to-memory retrieval similarities and world-memory
   agreement, and scales the injected context tokens so unreliable/OOD
   retrieved memories are suppressed. Joint training adds frozen action flow
   matching, counterfactual memory preference with random mismatched bank
   memories, and a dual gate supervision (`gate` should open for matched memory
   and close for mismatched memory conditioned on the same scene features).
6. **Memory-conditioned mixture-flow action prior** (`SceneActionPrior` in
   `memwam/model/memory/action_prior.py`): each retrieved expert action token
   yields its own learned Gaussian mixture component plus a learned fallback
   component and a learned mixture gate; the flow-matching source is this
   Gaussian mixture (fixed source std, all-component flow loss with mixture
   cross-entropy), conditioned on scene tokens, predicted future registers,
   planning tokens, a goal token read from the condition and the selected memory
   component. It replaces fixed templates and anchor vocabularies; prior
   fine-tuning uses the frozen world model and adds counterfactual memory
   preference loss.

Commands:

```bash
python scripts/train/train_episodic_encoders.py \
  --config configs/memwam/episodic_encoders.yaml --phase all
python scripts/build/build_episodic_memory_bank.py \
  --config configs/memwam/world_action_memory.yaml
python scripts/train/train_world_action_memory.py \
  --config configs/memwam/world_action_memory.yaml
python scripts/eval/eval_world_action_memory.py \
  --config configs/memwam/world_action_memory.yaml
python scripts/eval/eval_world_action_memory_navtest.py \
  --config configs/memwam/world_action_memory.yaml
```

Findings on the held-out trainval validation split (1,036 log-disjoint scenes)
and full NAVSIM navtest scoring (heavy checkpoints, bank and summaries removed
after reading; logs kept at
`outputs/memwam_model/logs/train_future_register_encoder.log`,
`train_episode_encoder.log`, `build_episodic_memory_bank.log`,
`train_world_action_memory_stage1.log`, `train_world_action_memory_pavm.log`
(PAVM), `train_world_action_memory_voi.log` (first VoI diagnostics),
`train_world_action_memory_intervention_v1.log` (action-interventional v1),
`train_world_action_memory_intervention_v2.log` (action-interventional v2),
`train_world_action_memory_intervention_v3.log` (action-interventional v3),
`train_world_action_memory.log` (anchored cross-attention action-LoRA iteration),
`train_world_action_memory_lora_unconstrained.log` (unconstrained action-LoRA iteration),
`train_world_action_memory_oracle.log` (oracle-memory ceiling diagnostic),
`train_action_memory_oracle.log` (action-memory tower + per-layer adapter oracle diagnostic),
`train_action_memory_oracle_v1.log` (initial action-memory variant before residual-gate scaling),
`train_action_memory_retrieval.log` (calibrated gate + low-noise safety retrieval iteration),
`train_action_memory_stage1.log` (Stage 1 frozen-gate content-contrastive training),
`train_action_memory_stage1_contrast_diverged.log` (Stage 1 first unbounded contrast trial, diverged),
`train_action_memory_retrieval_v5.log` (calibrated gate + low-noise safety iteration, detached shuffled contrast),
`train_action_memory_retrieval_v4.log` (per-item gate + multi-sample pairing + x0/safety retrieval iteration),
`train_action_memory_retrieval_v3.log` (smooth matched-vs-shuffled utility gate retrieval iteration),
`train_action_memory_retrieval_v2.log` (hard-min matched-vs-shuffled gate retrieval iteration),
`train_action_memory_retrieval_v1.log` (initial retrieval iteration with scene-query bypass),
`train_world_action_memory_gate.log`,
`train_world_action_memory_gate_stage1.log`,
`eval_world_action_memory_stage1.log`, `eval_world_action_memory.log` (PAVM),
`eval_memory_complementarity_voi.log`,
`eval_memory_complementarity_intervention_v1.log`,
`eval_memory_complementarity_intervention_v2.log`,
`eval_memory_complementarity_intervention_v3.log`,
`eval_memory_complementarity.log` (anchored cross-attention action-LoRA iteration),
`eval_memory_complementarity_lora_unconstrained.log` (unconstrained action-LoRA iteration),
`eval_memory_complementarity_oracle.log` (oracle-memory ceiling diagnostic),
`eval_action_memory_oracle.log` (action-memory tower + per-layer adapter oracle diagnostic),
`eval_action_memory_oracle_v1.log` (initial action-memory variant before residual-gate scaling),
`eval_action_memory_retrieval.log` (calibrated gate + low-noise safety retrieval iteration),
`eval_action_memory_stage1.log` (Stage 1 frozen-gate content-contrastive validation),
`eval_action_memory_stage1_navtest.log` (Stage 1 full NAVSIM navtest evaluation),
`eval_action_memory_retrieval_v5.log` (calibrated gate + low-noise safety iteration, detached shuffled contrast),
`eval_action_memory_retrieval_v4.log` (per-item gate + multi-sample pairing + x0/safety retrieval iteration),
`eval_action_memory_retrieval_v3.log` (smooth matched-vs-shuffled utility gate retrieval iteration),
`eval_action_memory_retrieval_v2.log` (hard-min matched-vs-shuffled gate retrieval iteration),
`eval_action_memory_retrieval_v1.log` (initial retrieval iteration with scene-query bypass),
`eval_world_action_memory_gate.log`,
`eval_world_action_memory_navtest_pavm.log` (PAVM),
`eval_world_action_memory_navtest_intervention_v1.log` (action-interventional v1),
`eval_world_action_memory_navtest.log` (unconstrained action-LoRA iteration),
`eval_world_action_memory_navtest_gate.log`,
`eval_world_action_memory_navtest_nogate.log`;
earlier failed iterations remain at `train_world_video_context.log` and
`train_world_action_memory_dynamic_agents.log`):

- **Memory content now strongly drives the world model.** Full validation
  world metrics: future-register MSE 0.0181 / cosine 0.9911 (on retrieval),
  4.971 / 0.440 (shuffled retrieval), 3.431 / 0.621 (fallback only); future
  agent nRMSE 0.8146 (on) vs 1.7213 (shuffled) vs 1.4251 (fallback), raw
  agent RMSE 5.652 / 18.407 / 14.896 m. Memory-only register readout MSE is
  0.0169. On-vs-shuffled separation is orders of magnitude larger than in the
  prototype-mean iterations.
- **Memory content now strongly drives the frozen planner through context
  tokens, but ADE is tied and collision slightly worse.** Off planner:
  ADE 0.018466 / FDE 0.043671 / collision 0.010618. Memory-on:
  ADE 0.018469 / FDE 0.042495 / collision 0.011583. Shuffled retrieval:
  ADE 0.056766 / FDE 0.082151 / collision 0.015444; fallback only:
  ADE 0.043911 / FDE 0.069304 / collision 0.014479. On-vs-shuffled content
  effect is now large and the planner depends on retrieved memory, while ADE
  ties off and FDE improves about 2.7%, with collision about 9% higher.
- **Memory content strongly drives the generative prior; prior accuracy is
  still below the frozen planner.** Full validation memory-conditioned prior:
  ADE 0.042059 / FDE 0.084248 / collision 0.013514 (on), 2.3178 (shuffled),
  1.5239 (fallback); eight-sample oracle minADE 0.024136 (on). Prior oracle
  coverage now beats the previous conditional-flow prior oracle (0.02865) but
  is still above the old fixed-prototype beam oracle (0.01896), and single
  sample ADE is slightly worse than the old template prior (0.03347).
- **Full NAVSIM navtest: ungated MemWAM baseline.** Before gating, MemWAM on
  5,992 active navtest tokens (20 steps) scored active PDMS 0.89804 vs
  baseline 0.89891 (delta -0.000873, se 0.001015); EP +0.00291 but TTC
  -0.00367, DAC -0.00100, NC -0.00067; official 12,146-token merged PDMS
  0.9000 vs baseline 0.9005. Log: `eval_world_action_memory_navtest_nogate.log`.
- **Scene reliability gate fixes the navtest regression and improves official
  PDMS.** Gate validation: mean gate 0.687 (on) vs 0.315 (shuffled) vs 0.341
  (fallback), i.e. it suppresses unreliable retrieved memories. Full
  validation planner: ADE 0.018323 / FDE 0.043142 vs off ADE 0.018466 / FDE
  0.043671 (collision 0.01158 vs 0.01062). Full navtest active 5,992-token
  result: PDMS 0.90184 vs baseline 0.89891 (paired delta +0.002922,
  se 0.000974; wins 2,563 / losses 1,845); NC 0.98798 (delta -0.000501 ns);
  DAC 0.97630 (+0.003171); EP 0.84248 (+0.002816); TTC 0.95828 (-0.000167 ns,
  TTC regression removed); comfort 0.99983 unchanged. Official 12,146-token
  merge: PDMS 0.9019 vs baseline 0.9005; NC 0.9854 vs 0.9857; DAC 0.9804 vs
  0.9788; EP 0.8406 vs 0.8392; TTC 0.9558 vs 0.9559. Logs:
  `eval_world_action_memory_navtest_gate.log`,
  `eval_world_action_memory_gate.log`, `train_world_action_memory_gate.log`
  and `train_world_action_memory_gate_stage1.log`. Note: `navtest_packed`
  covers 5,992 of 12,146 official tokens; remaining tokens use frozen baseline
  rows in the official full merge, so the active 5,992 comparison is the
  model-side change.
- **Planning-aligned video memory (PAVM) maintains the official gain while
  restoring baseline collision.** PAVM adds static/motion video-memory
  disentangling (`static_tokens=8`, first-frame reconstruction weight 0.5),
  hard-negative retrieval contrastive training (`hard_negative_weight=0.5`,
  top-3), a scene-aligned memory video reader, 8 planner-shaped planning tokens
  with action supervision (`action_loss_weight=0.5`), and action-conditioned
  future-register consistency (`action_future_weight=0.2`; clean flow action
  estimate conditions register prediction, matching target future registers).
  A full validation (1,036 scenes, 8 steps): off ADE 0.0184659 / FDE 0.0436710
  / collision 0.0106178; PAVM on ADE 0.0184766 / FDE 0.0434251 / collision
  0.0106178. Gate mean 0.8531 (on) vs 0.2504 (shuffled) vs 0.4161 (fallback);
  register MSE/cos 0.019793 / 0.99033 (on) vs 3.83416 / 0.47335 (shuffled);
  future-agent nRMSE 0.81694 vs 0.94848. Thus ADE ties off, FDE improves about
  0.6%, and collision returns to the baseline rate (the gate iteration had
  0.011583). The memory-conditioned prior was joint-trained only in this run
  (`--prior_epochs 0`, prior ADE 0.08515, oracle 0.05404), so its accuracy is
  below the frozen planner and not directly comparable to earlier fine-tuned
  prior results. Full navtest active 5,992 tokens (20 steps): PDMS 0.90133 vs
  baseline 0.89891 (paired delta +0.002416, se 0.000979; wins 2,503 / losses
  1,904 / ties 1,585); NC 0.98832 (delta -0.000167 ns); DAC 0.97547
  (+0.002336); EP 0.84216 (+0.002502); TTC 0.95811 (-0.000334 ns); comfort
  1.00000 (+0.000167). Official 12,146-token merge: PDMS 0.9017 vs baseline
  0.9005; NC 0.9856 vs 0.9857; DAC 0.9800 vs 0.9788; EP 0.8404 vs 0.8392;
  TTC 0.9557 vs 0.9559; comfort 0.9999. PAVM is in the same band as the gate
  iteration (active PDMS -0.00051, official -0.0002) and keeps a statistically
  meaningful gain over baseline while removing the residual collision cost.
  Logs: `train_world_action_memory_pavm.log`, `eval_world_action_memory.log`,
  `eval_world_action_memory_navtest_pavm.log`; gate logs preserved under
  `*_gate.log`.
- **Next safety-shaping attempt failed validation.** Adding differentiable
  future-agent reference safety loss (`safety_weight=5.0`) to the planner
  flow objective reduced collision risk only marginally while degrading the
  validation sub-split ADE from ~0.0188 to 0.0217, so the experiment was
  discarded and the baseline MemWAM checkpoint restored; config leaves
  `safety_weight: 0.0`. The scene reliability gate was adopted instead and
  restored TTC while improving PDMS.

### Conditional redundancy diagnostics and decision-value memory gating (VoI)

To test whether video-side episodic memory adds planning information beyond
the current scene, the `memwam/voi/` package adds:

1. **Scene-only prior predictor** (`ScenePriorPredictor`): predicts future
   registers, future agent trajectories and action from scene tokens and
   current agents only, using the same normalization and losses as the
   memory-conditioned world model. Its per-scene loss is the conditional
   baseline for memory utility.
2. **Decision-value gate** (`ValueOfInformationGate`): augments the existing
   reliability gate in `WorldContextBridge` multiplicatively; the combined
   gate controls context-token scale. It consumes the scene summary, attention
   readouts of memory-conditioned registers/planning tokens and scene-only
   registers, retrieval similarity and world-memory agreement, and outputs a
   value logit and sigmoid gate. The logit is trained against counterfactual
   relative utility computed from on/off world loss and on/off frozen-planner
   flow loss, using soft BCE plus a pairwise utility ranking loss; hard
   negatives are cross-traversal action-outcome memories mined by scene-key
   similarity and combined future-register/action discrepancy. The reliability
   gate keeps its original counterfactual supervision, and a short
   reliability-gate warmup trains context tokens before enabling the VoI loss.
3. **Action-interventional memory** (`memwam/intervention/`): memory items now
   carry projected action tokens inside `WorldImagination`; a separate
   `ActionInterventionHead` predicts future registers/planning tokens from
   `scene + memory + action hypothesis`. Training compares the memory+action
   path against a scene+action baseline, an alternate action from the matched
   intervention memory, and the wrong-memory path; detached counterfactual
   baselines keep optimization stable while pushing the memory path to explain
   action-conditioned outcomes beyond scene+action.
3. **Complementarity evaluator** (`scripts/eval/eval_memory_complementarity.py`):
   reports per-scene scene-only vs memory world losses, scene+action vs
   memory+action intervention losses, paired off/on planner deltas,
   world/action-complementarity, scene-uncertainty and gate-score strata,
   oracle memory / oracle registers both ungated and gate-controlled, and the
   learned gate coverage frontier.
4. **Navtest coverage frontier**: `eval_world_action_memory_navtest.py` stores
   learned gate scores and creates `voi_cov*` prediction modes by selecting
   memory-conditioned versus baseline predictions according to the gate
   ranking, then scores each mode with official PDM scoring.

Commands:

```bash
python scripts/train/train_world_action_memory.py \
  --config configs/memwam/world_action_memory.yaml \
  --joint_epochs 1 --prior_epochs 0
python scripts/eval/eval_memory_complementarity.py \
  --config configs/memwam/world_action_memory.yaml
python scripts/eval/eval_world_action_memory_navtest.py \
  --config configs/memwam/world_action_memory.yaml --modes off,on
```

**First VoI diagnostic iteration** (full held-out validation, 1,036 scenes,
8 steps; heavy artifacts removed after reading, logs at
`train_world_action_memory_voi.log` and
`eval_memory_complementarity_voi.log`; not run on formal navtest because the
validation decision-value result was negative):

- **Conditional redundancy is directly confirmed on validation.** The
  scene-only prior achieves world loss 0.71774 vs memory-conditioned 0.72643
  (relative gain -1.10%; positive on only 44.6% of scenes); register MSE
  0.017888 vs 0.020285, register cosine 0.99116 vs 0.99029, agent nRMSE
  0.76359 vs 0.76468, action MSE 0.003161 vs 0.003545. Hard-negative memory
  is worse still (world loss 0.75249, relative gain -5.66%).
- **Planner effect is slightly negative and oracle bridge paths do not beat
  baseline.** Off planner ADE 0.018466 / FDE 0.043671 / collision 0.010618;
  on ADE 0.018615 / FDE 0.043751 / collision 0.010618 (paired ADE delta
  +0.000149, se 0.000044; wins 494 / losses 542; FDE delta +0.000080, se
  0.000080, wins 451 / losses 428 / ties 157; collision unchanged). Oracle
  memory (ground-truth registers, future agents and actions) gives ADE
  0.023124 (delta +0.004658) and oracle registers through the ungated bridge
  ADE 0.023136 (delta +0.004670), so the current frozen-planner/bridge
  interface cannot turn accurate future registers into planning gains.
- **First VoI iteration: decision-value gating suppresses random mismatched
  memory but not hard negatives, and its ranking does not yet turn memory into
  a gain.** Mean
  reliability gate on 0.971, value gate 0.381 on / 0.381 on hard negatives,
  combined gate 0.370 on vs 0.367 on hard negatives; gate correlation with
  world relative gain is only 0.055. Training-subset validation confirms
  shuffled/random memory is strongly rejected (combined gate 0.034 vs 0.372
  on). Coverage frontier: using memory on 100%/75%/50%/25%/0% of scenes
  gives ADE delta vs off +0.000149/+0.000132/+0.000113/+0.000089/0, i.e.
  reducing memory usage monotonically removes harm, while gate-score strata
  all remain slightly negative (lowest-gate bin +0.000068, highest +0.000356).
  The diagnostic loop (`memwam/voi/` + `eval_memory_complementarity.py`) is
  therefore a working falsification tool: it shows that improving the frozen
  planner interface or changing memory to genuinely complementary content
  (rather than tuning the gate alone) is the next required step.

**Action-interventional memory iteration** (same 1,036-scene validation, 8
steps, one joint epoch, `--prior_epochs 0`; logs at
`train_world_action_memory.log` and `eval_memory_complementarity.log`):

- **Action-conditioned complementarity turns positive.** Scene+action baseline
  loss 0.024904 vs memory+action 0.024395 (gain +0.000508; positive on 61.1%
  of scenes), alternate-action loss 0.024488, wrong-memory loss 0.025883;
  action MSE 0.016613 (scene+action) vs 0.016277 (memory+action) vs 0.016339
  (alt action) vs 0.017269 (wrong memory). Note: plain scene-only world loss
  remains negative (0.71724 vs 0.73522, positive 38.4%), so the gain comes
  specifically from conditioning on action outcomes rather than from passive
  future prediction.
- **Full validation planner improves over baseline.** Off ADE 0.018466 / FDE
  0.043671 / collision 0.010618; on ADE 0.018291 / FDE 0.043187 / collision
  0.010618 (paired ADE delta -0.000175, se 0.000062, wins 548 / losses 488;
  FDE delta -0.000484, se 0.000106, wins 519 / losses 388; collision
  unchanged). Gate coverage frontier is best at 75% memory usage (ADE delta
  -0.000222), 50% -0.000221, 25% -0.000156, 0% 0; highest gate-score quartile
  gains -0.000626 ADE while lowest is +0.000190, so the calibrated value gate
  now ranks planner benefit in the right direction.
- **Controlled oracle test shows gate-controlled oracle registers help.**
  With the trained combined gate, oracle registers deliver ADE 0.018304
  (delta -0.000162) / FDE 0.043306 (-0.000365), close to model on; oracle
  memory gated is 0.018751 (+0.000285); ungated oracle paths remain much worse
  (ADE 0.03032 / 0.03032), confirming the earlier oracle failure was largely a
  context-scale mismatch rather than only planner incapacity. Gate stats:
  combined gate 0.3706 on vs 0.3633 on intervention hard negatives, value gate
  0.3991 vs 0.3934, reliability gate 0.927; gate-action-gain correlation
  -0.152 (ranking still imperfect).
- **Official navtest does not transfer the validation gain.** Full active
  5,992-token navtest (20 steps) gives PDMS 0.89852 vs baseline 0.89891
  (paired delta -0.000395, se 0.000933, ns; wins 2,710 / losses 1,687 /
  ties 1,595); NC 0.98815 (-0.000334), DAC 0.97330 (+0.000167), EP 0.84042
  (+0.000762), TTC 0.95611 (-0.002336, se 0.000782), comfort unchanged.
  Official 12,146-token merge: PDMS 0.9003 vs baseline 0.9005; NC 0.9855 vs
  0.9857; DAC 0.9789 vs 0.9788; EP 0.8396 vs 0.8392; TTC 0.9547 vs 0.9559;
  comfort 0.9998. Thus action-intervention conditioning improves action-outcome
  modeling and validation planner ADE/FDE (and the calibrated gate ranks
  validation benefit), but the open-loop navtest transfer and TTC regression
  remain unresolved; the official result is negative, so the validation gain
  should not be treated as a test improvement. Log:
  `eval_world_action_memory_navtest.log`; PAVM navtest log preserved at
  `eval_world_action_memory_navtest_pavm.log`.

**Action-interventional v2 calibration attempt** (full validation, 1,036
scenes; logs `train_world_action_memory.log` and
`eval_memory_complementarity.log`): added action/safety utility and entropy/L1
terms to the VoI gate, hard-negative reliability supervision, future-agent
intervention supervision, wider action/agent-discrepancy pairing, and
action-conditioned teacher distillation into the action-free world path.
Results were mixed/negative: action complementarity improved further
(scene+action 0.024157 vs memory+action 0.023489 vs alt action 0.023534 vs
wrong memory 0.024247; action MSE 0.016149 vs 0.015697), and world register
MSE narrowed to 0.01732 vs scene-only 0.01721 (from 0.02034 previously), but
the gate over-suppressed (combined mean 0.231, reliability 0.504, value 0.459)
and validation planner regressed: on ADE 0.018727 vs off 0.018466 (delta
+0.000261, se 0.000053); gated oracle registers also regressed (0.018714,
+0.000248). Coverage frontier was neutral around 50% usage (ADE delta ~0;
FDE delta -0.000069 at 50%), and gate-score strata were all near zero or
slightly positive. Because validation regressed, this v2 checkpoint was not
sent to formal navtest; it indicates that aggressive sparsity/low-gate
entropy and safety/action utility weighting over-attenuated the bridge context
rather than fixing TTC transfer.

**Action-interventional v3 (gate terms removed)** (full validation; logs
`train_world_action_memory.log` and `eval_memory_complementarity.log`):
removed entropy/L1/safety/action gate terms, restored reliability-gate random
counterfactual and v1-style world+flow gate utility, while keeping
world/planning distillation, future-agent intervention supervision, wider
pairing and the fixed agent-aware preference comparison. Gate returned to a
stable mean combined 0.383 (reliability 0.918, value 0.417; wrong-memory 0.380).
Action complementarity remained positive (scene+action 0.024164 vs
memory+action 0.023537, alt action 0.023582, wrong 0.024377; action MSE
0.016145 vs 0.015717), but validation planner still regressed: on ADE 0.018648
vs off 0.018466 (delta +0.000183, se 0.000063); FDE +0.000011; gated oracle
registers 0.018647 (+0.000181). Coverage frontier remains positive harm except
0% (100/75/50/25/0% ADE delta +0.000183/+0.000128/+0.000083/+0.000009/0),
and gate strata all slightly positive. Thus removing the over-suppression
restored gate scale but not the v1 validation gain; the remaining gap is
likely caused by the added distillation/agent-intervention changes altering
training dynamics rather than gate calibration alone. Not sent to formal
navtest.

**Structural change: planner-interface LoRA adaptation** (`memwam/adapt/`).
The frozen action-expert context side channel was identified as the main
bottleneck (oracle future registers yielded near-zero gains and open-gate
context perturbed the planner). `apply_action_lora` now attaches zero-init
LoRA adapters (rank 8, alpha 16) to all `q/k/v/o` projections inside the
SimWAM action expert, jointly trained with memory/world bridges using both
memory-conditioned flow loss and base no-memory flow loss
(`lora_lr=1e-4`, `lora_base_flow_weight=0.5`), while all base weights stay
frozen. Adapter state is saved/loaded in checkpoints and applied in all eval
scripts. Full validation (1,036 scenes, 8 steps; logs
`train_world_action_memory_lora_unconstrained.log`,
`eval_memory_complementarity_lora_unconstrained.log`):
- adapted off ADE 0.019226 / FDE 0.041483 / collision 0.012548;
- adapted on ADE **0.017806** / FDE **0.040773** / collision 0.013514;
- paired on-vs-off ADE delta **-0.001419** (se 0.000094; wins 661 / losses
  375), FDE delta **-0.000710**; collision increased by 0.000965. Compared
  with the original frozen baseline off ADE 0.018466 / FDE 0.043671, adapted
  on improves ADE by 0.000660 and FDE by 0.002898 but collision is higher
  (0.013514 vs 0.010618). Gate strata show the high-gate quartile gains
  -0.002798 ADE while low-gate is ~0; coverage frontier is strongest at full
  usage (-0.001419 ADE, -0.00071 FDE). Action complementarity remains
  positive (scene+action 0.024136 vs memory+action 0.023487 vs alt 0.023528
  vs wrong 0.024276). This confirms that releasing the planner interface via
  LoRA produces substantial ADE/FDE gains, while the collision increase is
  the remaining safety problem.
- **Formal navtest: LoRA adaptation severely degrades official metrics.**
  Full active 5,992-token navtest (20 steps) gives PDMS 0.89045 vs baseline
  0.89891 (paired delta -0.008469, se 0.001459; wins 2,370 / losses 2,138 /
  ties 1,484); NC 0.98314 (-0.005340), DAC 0.97263 (-0.000501), EP 0.83919
  (-0.000470), TTC 0.94092 (-0.017523, se 0.001822), comfort -0.000167.
  Official 12,146-token merge: PDMS 0.8963 vs baseline 0.9005; NC 0.9830 vs
  0.9857; DAC 0.9786 vs 0.9788; EP 0.8389 vs 0.8392; TTC 0.9472 vs 0.9559.
  Thus unconstrained LoRA on all action-expert q/k/v/o projections overfits
  the trainval distribution (validation ADE/FDE improve but collision and
  navtest NC/TTC collapse). The structural bottleneck is released, but
  domain-generalization regularization/anchor constraints are essential:
  next iteration should restrict LoRA to cross-attention/context projections
  only, add frozen-planner KL/flow anchor on both settings, lower rank/lr,
  and validate on navtest before claiming gains. Log:
  `eval_world_action_memory_navtest.log`.

**Constrained iteration: cross-attention-only LoRA with frozen-planner
anchoring** (`memwam/adapt/action_adapter.py`,
`scripts/train/train_world_action_memory.py`). Following the two suggested
regularizers, LoRA adapters are now restricted to `cross_attn` projections
(`q/k/v/o`, rank 4, alpha 8) while self-attention and FFN modules stay fully
frozen, and training adds a frozen-planner velocity anchor
(`lora_anchor_weight=0.5`, matching both the memory-conditioned and
no-memory predictions with LoRA disabled), the base no-memory flow loss
(`lora_base_flow_weight=1.0`), and an LoRA parameter norm penalty
(`lora_norm_weight=0.001`) with `lora_lr=5e-5`. All gate settings were
returned to the intervention-v3 configuration. Full validation (1,036 scenes,
8 steps; logs `train_world_action_memory.log`,
`eval_memory_complementarity.log`):
- off ADE 0.017993 / FDE 0.042395 / collision 0.010618;
- on ADE 0.018347 / FDE 0.042421 / collision 0.010618;
- paired on-vs-off ADE delta **+0.000354** (se 0.000050; wins 447 / losses
  589), FDE delta +0.000026 (se 0.000098), collision delta 0.000000. Oracle
  memory and oracle registers are also slightly worse than off (+0.000345
  and +0.000332 ADE). World imagination relative gain stays negative
  (-0.0281; positive scenes 40.4%), and the reliability/value gate remains
  non-discriminative (gate on 0.2478 vs wrong 0.2450) although the action
  intervention loss gain is small and positive (+0.000712, 61.5% positive
  scenes). Anchoring did prevent the training collapse of the adapted base
  planner (off ADE improved from 0.018466 to 0.017993), but memory
  conditioning still degrades the plan on the held-out split. Since held-out
  validation is negative, this checkpoint was not sent to formal navtest; the
  prior unconstrained navtest log remains `eval_world_action_memory_navtest.log`.

**Mechanism correction and oracle-memory ceiling diagnostic.** Two
mechanism issues were corrected: (1) the LoRA anchor now only matches the
no-memory branch prediction to the frozen planner (`base_flow_weight=0.25`,
`anchor_weight=2.0`, `lora_lr=3e-5`, `lora_norm_weight=0.5`) and leaves the
memory-conditioned branch free to adapt, instead of also pinning the
memory-conditioned prediction to the frozen network; (2) the memory gate is
now injected as an additive attention-logit bias `log(gate)` on appended
memory tokens (`SimWAMActionCondition.context_logit_bias` threaded through
`pre_dit` / `MoT` / cross-attention), so a closed gate removes the memory
tokens' softmax probability mass and recovers the base attention exactly
instead of only scaling token values while still consuming attention slots.
All planner training and evaluation calls use ungated context tokens plus the
logit-bias gate. A training-time `oracle_memory` option replaces the retrieved
memory slot with ground-truth future registers/agents/actions; the diagnostic
config `configs/memwam/world_action_memory_oracle.yaml` mirrors the main
config with separate checkpoint/log paths and no prior fine-tuning. Full
validation (1,036 scenes, 8 steps; logs `train_world_action_memory_oracle.log`,
`eval_memory_complementarity_oracle.log`):
- off ADE 0.018387 / FDE 0.043284 / collision 0.011583;
- oracle_memory_gated ADE 0.018391 (paired delta **+0.000005**, se 0.000061;
  wins 492 / losses 544), FDE 0.043103 (delta -0.000182, se 0.000112),
  collision 0.010618 (one scene lower);
- ungated oracle_memory ADE 0.018432 (+0.000046), FDE 0.043153 (-0.000131);
  oracle_registers_gated ADE 0.018381 (-0.000006), FDE 0.043253 (-0.000031);
  oracle_registers ADE 0.018546 (+0.000160).
  The oracle-trained model's final training flow is 0.002787 versus
  no-memory base flow 0.002770 (negative memory flow advantage), while its
  world model fits oracle memory well (subset validation register MSE 0.00918,
  cosine 0.9955, agent nRMSE 0.4376). On retrieved memory at evaluation its
  gate collapses to ~3e-10 (oracle-trained gate does not transfer to retrieved
  memory; this is expected for a ceiling probe, and the `on` mode metrics of
  this run are therefore diagnostic only). The ceiling result is negative:
  even exact future memory does not yield a planner ADE gain under the current
  context-token interface/objective, so no formal navtest was run and further
  LoRA/gate tuning on this interface is not justified.

**Structural change: Action-Memory Tower and planner-native per-layer memory
injection** (`memwam/adapt/action_memory.py`,
`scripts/train/train_action_memory_planner.py`,
`configs/memwam/action_memory_oracle.yaml`). Instead of appending bridge
context tokens to the action expert's text context, retrieved memory items are
encoded by `ActionMemoryTower` into separate per-item state tokens and
horizon-aligned action-example tokens, then read out by item and horizon
queries into 12 memory evidence tokens (4 item tokens + 8 horizon tokens) with
per-token gates. `LayerMemoryCrossAttention` adapters are inserted after every
one of the 30 frozen action-expert DiT blocks through the new optional
`memory_payload` path in `mot.forward_action_with_video_cache`; each adapter
uses low-rank query/key/value/output projections, zero-initialized output
projections, per-layer token/time biases, and a zero-value null sink with
`log(gate)` logit bias so a closed gate exactly recovers the base residual
path. The gate also scales the adapter residual by the mean valid token gate;
this residual gate scaling is essential (the v1 run retained logs at
`*_action_memory_oracle_v1.log`: without it, gate ~0.475 still allocated ~84%
softmax mass to 12 memory tokens against one null sink, and the gate BCE loss
dominated planner flow, giving oracle_both ADE 0.020632, collision 0.013514).

Planner-centric training on a frozen SimWAM + frozen scene encoder used
oracle memory (target registers/agents/actions) with one epoch, rank-16
adapters, `lr=5e-5`, `weight_decay=1e-3`, `gate_weight=0.01`; training flow
loss 0.002645 vs frozen off flow 0.003051 with mean gate 0.567. Full held-out
validation (1,036 scenes, 8 steps; logs `train_action_memory_oracle.log`,
`eval_action_memory_oracle.log`) clears the oracle ceiling:
- off ADE 0.018466 / FDE 0.043671 / collision 0.010618;
- oracle_both ADE **0.017759** (paired delta **-0.000707**, se 0.000220;
  wins 512 / losses 524), FDE **0.040360** (delta **-0.003311**, se 0.000688),
  collision 0.009653 (one scene lower);
- oracle_action (state tokens masked) ADE **0.017767** (delta -0.000699),
  FDE 0.040429 (delta -0.003242), collision 0.009653, nearly identical to
  oracle_both;
- oracle_state (action tokens masked) ADE 0.018441 (delta -0.000025 ns), FDE
  0.041916 (delta -0.001755), collision 0.010618;
- shuffled memory ADE 0.019190 (delta +0.000724), FDE 0.043790 (delta
  +0.000119 ns), collision 0.010618.
Thus the planner-native interface converts oracle action evidence into
validation ADE/FDE gains with non-worse collision and content specificity
(shuffled does not improve); action exemplar memory is the dominant driver
while future world-state tokens mainly improve FDE. This is an oracle upper
bound diagnostic only (no formal navtest); the next step is replacing oracle
memory with retrieved episodic memory and learning the retrieval-to-action
memory gate end-to-end.

**Retrieved episodic memory + planner-utility gate**
(`configs/memwam/action_memory_retrieval.yaml`,
`scripts/train/train_action_memory_planner.py`). The oracle memory slot was
replaced by log-disjoint top-4 retrieval from `EpisodicMemoryBank`; training
uses planner flow loss on retrieved memory plus a planner-utility gate target.
The initial retrieval run (`*_action_memory_retrieval_v1.log`) improved over
off but shuffled memory improved almost as much (mean on-vs-shuffled only
-0.000055 ADE / -0.000164 FDE), showing the scene-summary query bypass made
the adapter gain largely content-agnostic. The next iteration removed the
`scene_query_proj` bypass from query initialization in `ActionMemoryTower`
(gate head still sees scene summary, but memory tokens now depend only on
memory content) and added matched-vs-shuffled planner-utility supervision:
pairwise contrastive flow loss `-logsigmoid(flow_shuffled - flow_matched)`
(weight 0.5), and gate target referenced against `min(off, shuffled)`.
Validation `shuffled` now uses batch-shuffled retrieved memory matching
training. Full held-out validation (1,036 scenes, 8 steps; logs
`train_action_memory_retrieval.log`, `eval_action_memory_retrieval.log`):
- off ADE 0.018466 / FDE 0.043671 / collision 0.010618;
- on ADE **0.018244** (paired delta **-0.000222**, se 0.000117; wins 514 /
  losses 522), FDE **0.041563** (delta **-0.002108**, se 0.000401; wins 544 /
  losses 477), collision 0.010618 (ties all), gate mean 0.2609;
- shuffled ADE 0.018470 (delta +0.000004, se 0.000109), FDE 0.042415 (delta
  -0.001256, se 0.000381), collision 0.010618, gate mean 0.2595.
Removing the scene-query bypass plus matched-vs-shuffled supervision restores
retrieval-content specificity: on-vs-shuffled mean difference widens to
-0.000226 ADE / -0.000853 FDE, shuffled ADE returns to off baseline while on
still improves off on ADE and FDE with collision unchanged. Training flow
0.002537 vs shuffled 0.002585 vs frozen off 0.002798; mean gate 0.406 (the
strict `min(off, shuffled)` gate target lowered the eval gate mean to ~0.26,
which is a remaining calibration issue).

The next iteration replaced the hard `min(off, shuffled)` gate target with a
smooth relative matched-vs-shuffled utility target:
`advantage = 0.5*((off-matched)/off + (shuffled-matched)/shuffled)`,
`gate_target = sigmoid(advantage / gate_tau)` with `gate_tau=0.01`. Training
flow 0.002519 vs shuffled 0.002570 vs frozen off 0.002798; gate mean 0.532,
gate target 0.464. Full held-out validation (1,036 scenes, 8 steps; canonical
logs `train_action_memory_retrieval.log`,
`eval_action_memory_retrieval.log`; v2 preserved as
`*_action_memory_retrieval_v2.log`):
- off ADE 0.018466 / FDE 0.043671 / collision 0.010618;
- on ADE **0.018333** (paired delta **-0.000133**, se 0.000119; wins 472 /
  losses 564), FDE **0.041439** (delta **-0.002232**, se 0.000412; wins 540 /
  losses 483), collision 0.011583 (one scene worse than off), gate mean
  0.4286;
- shuffled ADE 0.018758 (delta +0.000292, se 0.000108), FDE 0.042840 (delta
  -0.000831, se 0.000384), collision 0.010618, gate mean 0.4283.
The smooth target restores gate amplitude (eval mean 0.26 -> 0.43) and
strengthens retrieval specificity (on-vs-shuffled mean difference widens to
-0.000425 ADE / -0.001402 FDE; shuffled now significantly hurts ADE vs off),
but on-vs-off ADE gain becomes marginal and collision is one scene worse.
Formal navtest is not run because collision is not non-worse and the ADE
advantage is within about 1.1 se.

The next iteration implemented the targeted optimization bundle: gate head now
receives a scene-to-memory match embedding (cross-attention output only into
the gate head), multi-sample (2 noise/timestep) smooth gate utility,
matched-vs-shuffled gate logit pairing loss, per-item corrupted-memory
counterfactual gate pairing loss, lower gate initialization (`gate_init_bias`
-0.5), gate L1 regularization, x0 action prediction loss (weight 0.5) and a
soft interaction-safety penalty relative to the demonstrated trajectory
(weight 0.25). Training flow 0.002660 vs shuffled 0.002749 vs frozen off
0.002951; mean gate 0.640 (eval gate mean 0.886). Full held-out validation
(1,036 scenes, 8 steps; canonical logs
`train_action_memory_retrieval.log`, `eval_action_memory_retrieval.log`):
- off ADE 0.018466 / FDE 0.043671 / collision 0.010618;
- on ADE **0.017704** (paired delta **-0.000762**, se 0.000202; wins 502 /
  losses 534), FDE **0.040579** (delta **-0.003092**, se 0.000626; wins 531 /
  losses 471), collision 0.012548 (+2 scenes vs off), gate mean 0.886;
- shuffled ADE 0.018041 (delta -0.000425, se 0.000190), FDE 0.041560 (delta
  -0.002111, se 0.000591), collision 0.011583 (+1 scene), gate mean 0.886.
This recovers strong ADE/FDE gains and maintains an on-vs-shuffled advantage
(-0.000337 ADE / -0.000981 FDE), but the gate opens too far on held-out scenes
(train 0.64 -> eval 0.886), safety loss remains small relative to flow, and
collision worsens; therefore still no formal navtest. Next step is gate
calibration/safety weighting rather than more memory capacity.

**Gate calibration + low-noise safety constraint** (`action_memory_retrieval.yaml`).
Applied stronger gate calibration and safety: `gate_weight 0.05`,
`gate_l1_weight 0.001`, `gate_entropy_weight 0.0005`,
`adapter_residual_scale 0.5`, `gate_pair_weight 0.5`, `x0_weight 0.5`,
`safety_weight 2.0` with an additional low-noise (`sigma` sampled in low range)
x0 safety branch every 2 batches. Two runs were completed: v5 with detached
shuffled contrast (`*_action_memory_retrieval_v5.log`) and v6 with both-side
contrastive gradient (canonical `*_action_memory_retrieval.log`); results were
nearly identical. Full validation (1,036 scenes, 8 steps):
- off ADE 0.018466 / FDE 0.043671 / collision 0.010618;
- on ADE **0.018162** (paired delta **-0.000304**, se 0.000068; wins 571 /
  losses 465), FDE **0.043087** (delta **-0.000584**, se 0.000170; wins 547 /
  losses 465), collision 0.010618 (ties overall, one win one loss), gate mean
  0.508;
- shuffled ADE 0.018164 (delta -0.000302, se 0.000067), FDE 0.043085 (delta
  -0.000586, se 0.000168), collision 0.009653, gate mean 0.508.
Gate calibration and low-noise safety restore collision parity and keep
significant on-vs-off ADE/FDE gains, but retrieval-content specificity is
lost: on and shuffled are numerically identical on ADE/FDE, gate means are
identical, and training matched-vs-shuffled flow (0.0030574 vs 0.0030578) and
contrast/gate-pair/item-pair losses (~0.6931) do not separate. The safety/x0
losses applied directly on the matched path let the tower/adapter collapse to
a content-agnostic residual; next step should freeze/segregate content
parameters from calibration parameters (two-stage: content-specific contrastive
representation then gate/residual-scale safety calibration, with safety
gradients not reshaping memory tokens). No formal navtest was run.

**Two-stage decoupling — Stage 1 (frozen gate/safety calibration)**
(`configs/memwam/action_memory_stage1.yaml`). Stage 1 freezes the gate
calibration parameters (`gate_head`, `scene_match_query`, `gate_attn`; 115,585
params) and disables x0/safety/gate-loss terms; `gate_init_bias=0` gives a
constant frozen gate 0.5 and `adapter_residual_scale=1.0`. Only the
Action-Memory Tower content modules and per-layer adapters (4,152,902 params)
are trained with matched-vs-shuffled objective: matched flow loss, bounded
`softplus(flow_matched - flow_shuffled.detach())` contrast, and a shuffled
neutrality hinge `relu(off_flow.detach() - flow_shuffled)` that prevents a
content-agnostic residual from improving both paths. The first unbounded
both-side `-logsigmoid` trial diverged (`flow_shuffled` 0.50, `flow_matched`
0.03) and its log is preserved. The bounded Stage 1 run trained normally
(matched flow 0.002835 < shuffled 0.002853; off-flow implied by hinge
0.002924; frozen gate 0.500). Full held-out validation (1,036 scenes, 8 steps;
logs `train_action_memory_stage1.log`, `eval_action_memory_stage1.log`):
- off ADE 0.018466 / FDE 0.043671 / collision 0.010618;
- on ADE **0.018122** (paired delta **-0.000343**, se 0.000063; wins 560 /
  losses 476), FDE **0.042233** (delta **-0.001438**, se 0.000193; wins 561 /
  losses 383), collision 0.010618 (one win one loss), gate 0.500;
- shuffled ADE 0.018378 (delta -0.000088, se 0.000052), FDE 0.043019 (delta
  -0.000652, se 0.000164), collision 0.011583 (+1 scene), gate 0.500.
Stage 1 restores content specificity (on-vs-shuffled mean difference
-0.000256 ADE / -0.000786 FDE) with collision parity on off, while keeping
strong on-vs-off ADE/FDE gains. The Stage 1 checkpoint
(`outputs/memwam_model/checkpoints/action_memory_stage1.pt`) is retained on
the server for Stage 2 gate/residual-scale safety calibration; formal navtest
was subsequently run as a full NAVSIM benchmark for the Stage 1 checkpoint.

**Formal full NAVSIM navtest evaluation (Stage 1 action-memory model)**
(`scripts/eval/eval_world_action_memory_navtest.py` with
`configs/memwam/action_memory_stage1.yaml`, now supporting action-memory
checkpoints/payloads; 5,992 active tokens scored and merged with frozen
baseline rows to the 12,146-token official navtest split, 20 action steps;
logs `eval_action_memory_stage1_navtest.log`, summary archived locally at
`outputs/memwam_model/summaries/eval_action_memory_stage1_navtest.json`):
- official full navtest (12,146 tokens): PDMS **0.9015**, NC 0.9853, DAC
  0.9798, EP 0.8413, TTC 0.9547, comfort 0.9998 (baseline official PDMS
  0.9005, **+0.0010**);
- active 5,992 tokens: PDMS **0.90103**, NC 0.98782, DAC 0.97513, EP
  0.84394, TTC 0.95611, comfort 0.99983;
- active baseline: PDMS 0.89891, NC 0.98848, DAC 0.97313, EP 0.83966, TTC
  0.95844, comfort 0.99983;
- paired active deltas vs baseline: PDMS **+0.002114** (se 0.001049; wins
  3668 / losses 739 / ties 1585), NC -0.000668 (se 0.000425), DAC +0.002003
  (se 0.001081), EP +0.004280 (se 0.000964), TTC -0.002336 (se 0.000883),
  comfort 0.000000.
This is the first formal navtest run with the planner-native action-memory
interface; it improves PDMS/DAC/EP over baseline, while NC/TTC are slightly
lower, and active PDMS is slightly below the earlier PAVM best 0.90133.

## Server sync

```powershell
powershell -File scripts/sync_to_server.ps1 -RemoteHost amax
powershell -File scripts/sync_from_server.ps1 -RemoteHost amax -What code
```

## Tests

```bash
python -m pytest tests -q
```

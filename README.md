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
   future register tokens, trained by latent reconstruction + masked agent
   reconstruction on the train logs.
2. **Task-relevant episode encoder** (`EpisodeEncoder`): encodes the current
   scene into scene tokens, an attention-pooled summary and a retrieval key.
   It is pretrained with future-register prediction, action prediction and a
   contrastive retrieval loss against future-register target embeddings, so
   retrieval is planning/future-relevant rather than task-agnostic.
3. **Non-parametric episodic bank**
   (`scripts/build/build_episodic_memory_bank.py`,
   `memwam/data/episodic_memory.py`): stores all 19,762 training scenes
   individually with retrieval key, future registers, future agents/mask and
   expert action; no prototype compression or averaging. Training retrieval
   excludes same-log items; validation/navtest queries use the frozen
   train-log bank. A learned fallback token group gives a persistent prior
   when retrieval is disabled or mismatched.
4. **Slot-aligned register world model** (`WorldImagination` in
   `memwam/model/simwam/world_context.py`): retrieved memories stay separate
   hypothesis groups (future registers + future agent tokens + key token).
   Current agent tokens align to each memory's future agents via slot
   matching attention; world queries attend separately to scene tokens and
   memory tokens and predict future registers and future agent trajectories.
   A memory-only decoder provides an auxiliary consistency loss. Training uses
   `L_world + memory_only + counterfactual memory preference`
   `-log sigmoid((L_wrong - L_correct)/tau)` so correct memory must reduce
   world loss.
5. **World-register planner bridge with scene reliability gate**
   (`WorldContextBridge` + `attach_context_tokens`): predicted future registers
   + scene summary are projected into low-dimensional normalized 4096-dim
   context tokens appended to the frozen action expert's native context
   cross-attention (no KV slots, no KV bias, no raw future video tokens). A
   scene- and memory-reliability-conditioned gate consumes the scene summary,
   a learned attention readout of predicted registers, query-to-memory
   retrieval similarities and world-memory agreement, and scales the injected
   context tokens so unreliable/OOD retrieved memories are suppressed. Joint
   training adds frozen action flow matching, counterfactual memory preference
   with random mismatched bank memories, and a dual gate supervision
   (`gate` should open for matched memory and close for mismatched memory
   conditioned on the same scene features).
6. **Memory-conditioned mixture-flow action prior** (`SceneActionPrior` in
   `memwam/model/memory/action_prior.py`): each retrieved expert action token
   yields its own learned Gaussian mixture component plus a learned fallback
   component and a learned mixture gate; the flow-matching source is this
   Gaussian mixture (fixed source std, all-component flow loss with mixture
   cross-entropy), conditioned on scene tokens, predicted future registers, a
   goal token read from the condition and the selected memory component. It
   replaces fixed templates and anchor vocabularies; prior fine-tuning uses
   the frozen world model and adds counterfactual memory preference loss.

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
`train_world_action_memory_stage1.log`, `train_world_action_memory.log`,
`train_world_action_memory_gate_stage1.log`,
`eval_world_action_memory_stage1.log`, `eval_world_action_memory.log`,
`eval_world_action_memory_navtest.log`, `eval_world_action_memory_navtest_nogate.log`;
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
  `eval_world_action_memory_navtest.log`,
  `train_world_action_memory_gate_stage1.log` and
  `train_world_action_memory.log`. Note: `navtest_packed` covers 5,992 of
  12,146 official tokens; remaining tokens use frozen baseline rows in the
  official full merge, so the active 5,992 comparison is the model-side change.
- **Next safety-shaping attempt failed validation.** Adding differentiable
  future-agent reference safety loss (`safety_weight=5.0`) to the planner
  flow objective reduced collision risk only marginally while degrading the
  validation sub-split ADE from ~0.0188 to 0.0217, so the experiment was
  discarded and the baseline MemWAM checkpoint restored; config leaves
  `safety_weight: 0.0`. The scene reliability gate was adopted instead and
  restored TTC while improving PDMS.

## Server sync

```powershell
powershell -File scripts/sync_to_server.ps1 -RemoteHost amax
powershell -File scripts/sync_from_server.ps1 -RemoteHost amax -What code
```

## Tests

```bash
python -m pytest tests -q
```

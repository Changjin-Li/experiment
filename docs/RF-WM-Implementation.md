# RF-WM Implementation: Schema-Conditioned Memory Initialisation

## 0. Scope

The frozen world model (SimWAM video DiT + VAE) is never trained. The only
learned component is a small gate that turns **scenario features** into a memory
injection strength and a low-rank correction, so a familiar place begins its
imagination from a remembered clip instead of from pure noise. The current video
branch uses :class:`dcrm.rfwm.injection.policy.PolicyGate` over a strength grid
with exact abstention; the inverse-variance :class:`SchemaGate` in
`rfwm/injection/gate.py` remains only for the action-prior side branch.
Everything else (indexes, bank, metrics) is data plumbing and evaluation.

## 1. Module map

| Module | Responsibility | Key API |
|:--|:--|:--|
| `rfwm/route/place.py` | place ids, canonical route-relative frame, visit record | `PlaceId`, `CanonicalFrame`, `PlaceVisit` |
| `rfwm/route/segmenter.py` | group consecutive place ids into visits | `segment_visits` |
| `rfwm/route/matcher.py` | grid fallback + Viterbi lane matcher | `grid_place_id`, `match_poses_grid`, `viterbi` |
| `rfwm/injection/features.py` | 9-D scenario descriptor for video memory | `FEATURE_NAMES`, `feature_vector`, `place_consistency` |
| `rfwm/injection/gate.py` | inverse-variance gate for the action prior | `SchemaGate`, `preference_loss` |
| `rfwm/injection/policy.py` | decision-theoretic video gate over a strength grid with abstention | `PolicyGate`, `policy_gate_from_checkpoint` |
| `rfwm/injection/delivery.py` | shared budgeted step-wise memory guidance | `guidance_weights`, `build_guidance`, `denoise_with_memory` |
| `rfwm/injection/geometry.py` | ego tracks, arc-length retiming, road-plane homography | `relative_track`, `retime_schedule`, `ground_homography` |
| `rfwm/injection/appearance.py` | moment matching, spatial low-pass and shared clip preparation | `match_moments`, `low_pass`, `appearance_reference`, `prepare_memory` |
| `rfwm/familiarity/conformal.py` | split-conformal risk control | `split_conformal_threshold`, `empirical_coverage` |
| `rollout/video.py` | frozen DiT forward and partially noised schedule | `predict_velocity`, `sigma_schedule`, `denoise_video` |
| `rollout/action.py` | action-only rollout and action normalisation | `denoise_action`, `normalize_poses`, `denormalize_action` |
| `host/simwam.py` | frozen SimWAM load, conditioning, preprocessing | `SimWAMHost`, `SimWAMHostConfig` |

Scripts, in data order:

1. `build_clip_index.py` -- per-log frame index (image path, ego, command).
2. `build_place_index.py` -- grid place ids, visits, exposure statistics.
3. `encode_place_visits.py` -- VAE latent clip + scene signature per visit.
4. `build_schema_pairs.py` -- (place, memory visit, target visit) pairs plus the
   static descriptor and the memory-error calibration target.
5. `train_schema_gate.py` -- trains the gate with the frozen model in the loop.
6. `eval_schema_init.py` -- test-set comparison against the base model.

## 2. Why the descriptor is static

The base model pins the current observation as latent frame 0 and feeds it at
timestep 0; the generated clip therefore already contains the present. What the
rollout lacks is a prior over the *future*, and for a place that has been driven
before that prior should not depend on the current frame -- it is a property of
the route. Restricting the gate to place-level statistics also removes any path
for future information to leak into training.

Descriptor (fixed order):

| # | Name | Meaning |
|:--|:--|:--|
| 1 | `cos_mem_cur` | cosine between the memory clip signature and current frame signature |
| 2 | `dpos` | ego position residual of the memory visit in the current frame, `/ 10 m` |
| 3 | `dyaw` | signed heading residual of the memory visit, `/ pi` |
| 4 | `log_speed_ratio` | `log(v_mem / v_now)`, clipped to `[0.2, 5.0]` |
| 5 | `log_gap_days` | `log1p` of the time gap between memory and current visit |
| 6 | `log_exposure` | `log1p` of the number of visits to the place |
| 7 | `kappa` | mean pairwise cosine of the place's visit signatures |
| 8 | `speed` | `v_now / 10` |
| 9 | `command_match` | the navigation command is unchanged |

The action-prior branch uses a 7-D subset without the two clip-signature features
(`ACTION_FEATURE_NAMES`).

## 3. Injection: PolicyGate and shared delivery

The video branch selects a memory strength with
:class:`dcrm.rfwm.injection.policy.PolicyGate`. Its input is the descriptor
above; its candidates are a fixed grid of strengths with `0` always included as
exact abstention. For every nonzero candidate the gate predicts the objective
improvement over the base rollout (PSNR by default), trained on deployment
rollouts produced by the shared delivery operator. Inference selects the
candidate with the largest predicted improvement above the abstain margin
calibrated on held-out places; otherwise it returns exactly `0`, which makes
`denoise_with_memory` a no-op. `delta` is a low-rank, low-frequency correction
(`4 x 6` spatial code, trilinear upsample, `1x1x1` channel map zero-initialised so
step 0 equals the raw memory).

`dcrm.rfwm.injection.delivery.denoise_with_memory` is the single operator used by
label generation, training and evaluation. After every Euler step it moves the
state toward `(1 - sigma) memory + sigma noise` with a per-step weight. The
`budget` schedule splits the total strength `lambda` over active steps so that
`1 - prod(1 - w_i) = lambda`; the `constant` schedule uses `lambda` on every
active step. `sigma_stop` can drop low-noise steps; a negative value keeps all
steps active.

### Historical inverse-variance formula (action prior only)

`rfwm/injection/gate.py` keeps the earlier two-estimator `SchemaGate` for the
action-prior side branch. Let `z0` be the true future clip and `m` the latent
clip of an earlier visit to the same place. The two estimators of `z0` are the
remembered clip `m + delta` and the frozen model conditioned on the current frame
and ego state. With errors `s_mem^2` and `s_base^2`, rectified flow defines
`x_sigma = (1 - sigma) z0 + sigma eps`, so a start state built from memory is
`x_sigma = lambda (m + delta) + (1 - lambda) eps` with `lambda = 1 - sigma`.
Inverse-variance weighting gives

```text
lambda = s_base^2 / (s_mem^2 + s_base^2)
       = sigmoid(log s_base^2 - log s_mem^2),
```

clipped to `[0.02, 0.5]`; both log-variances are predicted from the scenario
descriptor. Parameter count at the default width (`hidden=256`, `rank=16`,
`4x6` grid, `C=48`): **168,371** trainable parameters, all in the gate.

## 4. Training objective

`scripts/train_schema_gate.py` runs three stages:

1. `--stage labels` rolls out the frozen model on every training pair with the
   shared delivery operator for the base plus every nonzero strength candidate,
   using the same memory preparation, noise sample, steps and schedule as
   deployment. It records decoded PSNR and LPIPS on future frames plus the
   latent normalised error, and appends rows to a resumable `labels.jsonl`.
   For analysis it also stores the bias-aware optimal linear mixing coefficient
   `lambda_linear = clip(<z0 - base, m - base> / ||m - base||^2, 0, 1)`.
2. `--stage fit` splits pairs by place into train and held-out calibration
   places. The trunk and improvement head predict the objective improvement
   over base for every nonzero candidate, fitted with a smooth-L1 loss on the
   training places. The abstain margin is calibrated on the held-out places to
   maximise mean objective gain; the default objective is PSNR.
3. `delta` is trained with a differentiable rollout through the same delivery
   operator at the selected strength:

```text
L_delta = || x_K(lambda, delta) - z_real ||^2 + gamma * mean(delta^2)
```

The timestep fed to the model is taken from `sigma` without a gradient (the state
`x_sigma` carries the same information and differentiating the sinusoidal
embedding adds bf16 noise for no benefit).

The action-prior trainer (`experiment/train_action_gate.py`) keeps the earlier
two-variance-head objective: a Gaussian NLL on log-variances plus the paired
preference hinge shared in `dcrm.rfwm.injection.gate.preference_loss`.

## 5. Evaluation protocol

`scripts/eval_schema_init.py` runs every condition on the same record, seed and
noise sample:

| Condition | Delivery |
|:--|:--|
| `base@K` | pure noise, `K` steps (the reference) |
| `fixed{s}@K` | shared operator at fixed strength `s`, no learned part |
| `guide@K` | shared operator with the gate's selected strength and correction `delta` |

`guide` vs `fixed` isolates what the gate learns; each against `base` is the
claim. Reported: latent rel-L2 and cosine over frames `>= 1`, decoded last-frame
PSNR / SSIM, temporal difference, flow-warp error and latency. The summary also
contains the strength distribution, its correlation with the realised memory
error, a *decision* block (per-record regret against the best of the fixed-strength
grid and the base, plus the correlation between the predicted strength and the
per-record argmin), and a split-conformal block: the threshold on
`E_guide - E_base - epsilon` calibrated on half the test places and the coverage
achieved on the other half.

## 6. Pilot result

56 test places, 310 training pairs, 384x672, 9 frames, 4 steps, same noise sample
for every condition. The frozen model is trained with the 8-D ego state appended
to the text context as one extra token (`simwam.py`, `_append_proprio_to_context`);
a rollout that passes text only is off-distribution, so the table separates the
two settings.

| condition | rel-L2 | cosine | PSNR | SSIM | warp |
|:--|:--|:--|:--|:--|:--|
| base, text only | 0.786 | 0.654 | 16.51 | 0.586 | 7.65 |
| base, +proprio | 0.626 | 0.786 | 19.10 | 0.620 | 11.83 |
| memory 0.5, +proprio | 0.701 | 0.734 | 17.38 | 0.591 | 11.62 |
| memory 0.5, +proprio +anchor | 0.690 | 0.745 | 18.56 | 0.597 | 11.36 |
| gate, +proprio | 0.711 | 0.730 | 17.22 | 0.588 | 11.66 |
| gate, +proprio +anchor | 0.701 | 0.740 | 18.42 | 0.593 | 11.42 |

Readings:

- **proprio dominates**: without it the base model under-moves and drifts
  (rel-L2 0.786 vs 0.626, frame difference 9.9 vs 13.6). Every comparison that
  omits it is biased against the base model, and temporal metrics are not
  comparable across the two settings.
- **annealing the memory onto the current frame** (`m + (z_cur[0] - m[0])`) is a
  small but consistent gain: gate -0.010 rel-L2, +1.2 dB, -0.24 warp. It removes
  the frame-0 to frame-1 jump, not the motion mismatch.
- **with correct conditioning the initialisation loses at lambda ~ 0.5** (paired
  gate vs base +0.074 rel-L2, 7 wins / 49 losses) because the gate was trained
  under the text-only context and therefore over-injects. The strength has to be
  retrained with proprio before the main claim is tested.
- temporal metrics improve slightly under memory once proprio is present
  (warp 11.83 -> 11.42), so the earlier "memory hurts coherence" reading was an
  artifact of the missing proprio token.

Retraining the gate under the correct context (3 epochs) gives `gate@4` rel-L2
0.689, cosine 0.746, PSNR 18.63, warp 11.15 against base 0.626 / 0.786 / 19.10 /
11.83. So the memory initialisation still trails the base model on latent
fidelity (+0.062, 8 wins / 48 losses) while slightly improving the flow-warp
consistency, and it is indistinguishable from a fixed strength of 0.5
(-0.002, 28 wins / 28 losses).

The reason is a modelling error in the formula, not a bug: `lambda = 1/(1+s^2)`
weighs the memory against the *Gaussian prior* `N(0, I)`, but the frozen model
does not predict the prior mean -- conditioned on the current frame and the ego
state it is a much sharper estimator. The two-estimator version below replaces
the prior with the model's own error.

### Scene-conditioned gate (56 test places, 310 training pairs, 4 steps)

| condition | rel-L2 | cosine | PSNR | warp |
|:--|:--|:--|:--|:--|
| base | 0.6263 | 0.786 | 19.10 | 11.83 |
| gate, `lambda` in 0.21-0.38 | 0.6208 | 0.791 | **19.48** | **11.14** |
| best fixed strength (0.2) | **0.6159** | **0.795** | 19.43 | 11.23 |

- The two heads predict the per-scene errors (correlation 0.88 for memory, 0.75
  for base on trainval), so the strength is genuinely scene conditioned: mean
  0.295, range 0.205-0.377, correlation -0.44 with the realised memory error.
- The rollout now beats the base model on every metric (rel-L2 -0.006, cosine
  +0.005, PSNR +0.38 dB, warp -0.70), but the paired win/loss on rel-L2 is 26/30,
  so the fidelity gain alone is inside noise.
- It does not yet beat a tuned constant strength, and the regret against the
  per-record oracle is 0.024 with the predicted strength barely correlated with
  the per-record argmin (0.06). The training pairs are trainval-to-trainval while
  the test pairs take the memory from trainval and the target from navtest, so
  part of the ordering does not transfer. More pairs and a finer strength grid
  are the next levers.

### Step-wise delivery of the same gate (56 test places, 4 steps)

The diagnostic below shows that a start state at `sigma = 1 - lambda` is largely
overwritten by four Euler steps. The step-wise operator (at the time
`dcrm.rollout.video.memory_guidance`, now `dcrm.rfwm.injection.delivery`)
re-applies the same `lambda` after every step, and `eval_schema_init.py` reported
it as `guide@K`:

| condition | rel-L2 | paired delta vs base | wins |
|:--|--:|--:|--:|
| `base@4` | 0.6263 | - | - |
| `gate@4` (start state) | 0.6208 | -0.0055 (se 0.0113) | 26/56 |
| `guide@4` (per step, gate `lambda`) | **0.6123** | **-0.0140** (se 0.0058) | 33/56 |

`guide` also beats `gate` by -0.0085 (se 0.0066, 41/56 wins) on the same records
and seeds, so the delivery change alone is worth more than the gate's start-state
gain: it is now the strongest condition on the test set, and the only one whose
improvement over the base model is 2.4 standard errors wide. The command is the
existing pipeline one (`python scripts/eval_schema_init.py --config
configs/schema_gate/eval.yaml`); `guide@K` is part of every run.

The same run on the **plan-retimed** bank (the 56 memory clips of the test pairs
retimed onto each target's own planner waypoints, `experiment/align_memory_clip.py
--target plan`) shows the two changes compose:

| bank | `base@4` | `gate@4` | vs base | `guide@4` | vs base |
|:--|--:|--:|--:|--:|--:|
| released bank | 0.6263 | 0.6208 | -0.0055 (se 0.0113) | 0.6123 | -0.0140 (se 0.0058) |
| plan-retimed bank | 0.6263 | 0.6127 | -0.0136 (se 0.0108) | **0.6096** | **-0.0167** (se 0.0053, 38/56 wins) |

`base@4` is bit-identical across the two runs, so the difference is the bank and
not the sampler. Retiming more than doubles the gate's start-state gain
(-0.0055 -> -0.0136) and takes the guided condition to -0.0167, the best number
on the test set, at 3.2 standard errors from the base model.

### Strength sweep (fixed lambda, 56 test places, 4 steps, proprio + anchor)

| lambda | 0 (base) | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| rel-L2 | 0.626 | 0.621 | **0.616** | 0.623 | 0.647 | 0.690 | 0.747 | 0.809 | 0.862 |
| warp | 11.83 | 11.58 | 11.23 | **11.10** | 11.09 | 11.36 | 11.88 | 12.55 | 13.19 |

The optimum is interior but small (0.2-0.3 in fidelity, 0.3-0.4 in consistency),
so a head initialised at 0.5 is guaranteed to look harmful. Per-record argmin:
rel-L2 0.604 and warp 10.64, beating the base model on 34 and 47 of 56 records
respectively. That is the ceiling a gate can reach; the argmin correlates only
-0.21 with exposure and -0.24 with the memory error, so the static descriptor
explains a small part of the per-record optimum. Alignment residuals
(`dpos`, `dyaw`, `speed_ratio`) are the missing features.

### Mechanism diagnostic (P0): the memory clip, not the injection, is the limit

310 trainval pairs, 4 Euler steps, anchored memory, one noise sample per pair
(`experiment/diag_memory_mechanism.py`, `outputs/rfwm/results/diag_memory/`).
Error is the per-frame normalised squared error over the two future latent
frames the bank stores (9 pixel frames compress to 3 latent frames), and the
delta column is the paired difference against the base rollout.

| condition | f1 | f2 | mean | paired delta | se | wins |
|:--|--:|--:|--:|--:|--:|--:|
| memory, no rollout | 0.806 | 0.897 | 0.851 | +0.457 | 0.012 | 0/310 |
| base (pure noise, 4 steps) | 0.351 | 0.439 | 0.395 | - | - | - |
| inject `lambda=0.2` | 0.348 | 0.453 | 0.401 | +0.006 | 0.004 | 159/310 |
| inject `lambda=0.4` | 0.381 | 0.514 | 0.447 | +0.052 | 0.007 | 108/310 |
| guide to the real future, w=0.25 | 0.171 | 0.208 | 0.190 | **-0.205** | 0.003 | 310/310 |
| guide to the real future, w=0.5 | 0.064 | 0.074 | 0.069 | **-0.326** | 0.005 | 310/310 |
| guide to the memory, w=0.25 | 0.326 | 0.412 | 0.369 | **-0.026** | 0.003 | 229/310 |
| guide to the memory, w=0.5 | 0.411 | 0.507 | 0.459 | +0.064 | 0.006 | 72/310 |

Readings:

- **The mechanism is not the bottleneck.** Pulling the latent toward the true
  future after every Euler step reaches 0.069, 5.7x below the base rollout, so
  the sampler can express a much stronger memory prior than a scalar start state.
- **The scalar start state is washed out.** `lambda=0.2` is neutral and
  `lambda=0.4` is worse, even though the same `lambda` as a step-wise guide helps:
  four Euler steps overwrite most of the initial state.
- **The memory clip is the bottleneck.** The same step-wise mechanism fed the real
  memory only reaches 0.369 (-0.026, 229/310, 6.6% relative); at w=0.5, where the
  guide dominates, it is worse than the base. The gain tracks the memory error
  (Spearman +0.62 with `e_mem`): the best-memory quartile gains -0.057
  (0.305 vs 0.362), the worst quartile +0.008, i.e. nothing.
- **No late-frame headroom.** The memory's error grows more slowly than the
  base's (f1 0.806 -> f2 0.897 against 0.351 -> 0.439), but it is uniformly about
  2x worse, so "a scalar lambda dilutes the late frames" is not what holds the
  method back. The bank only has 2 future latent frames, so this split is coarse.

Next lever is therefore the memory itself -- retime/re-project the clip onto the
predicted route (the action plan gives the geometry), or average several visits
(the current bank stores only 2 encoded visits per place) -- and step-wise
guidance is the delivery mechanism to use once the clip is good.

### P1: retiming and re-projection of the memory clip

`experiment/align_memory_clip.py` undoes the two geometric differences between a
remembered visit and the current one, without touching the frozen model:

* **retime** -- resample the clip along its own arc length so memory frame `j`
  covers the distance the target covers at `j` (the two traversals otherwise
  differ by several metres of progress inside the same 4 s);
* **re-project** -- warp the road part of the retimed frame through the
  ground-plane homography induced by the two camera poses (nuScenes `CAM_FRONT`
  intrinsics, camera height 1.7 m); pixels above the horizon keep the retimed
  frame, because a homography is only valid for the plane.

The reference geometry comes either from the target's real future (`--target
true`, an oracle) or from constant-velocity extrapolation of the current speed
(`--target constvel`, no future information). Statistics: 310 trainval memory
clips, 9 frames, same pairs and seeds as P0.

Pixel-level alignment (decoded frames, error normalised by the target's energy):

| variant | error | vs raw | wins | error with appearance matched | vs raw |
|:--|--:|--:|--:|--:|--:|
| raw memory | 0.164 | - | - | 0.115 | - |
| retime | 0.149 | **-0.0149** (se 0.0012) | 289/310 | 0.103 | **-0.0120** |
| re-project | 0.165 | +0.0012 | 141/310 | 0.116 | +0.0008 |
| retime + re-project | 0.150 | -0.0137 | 259/310 | 0.104 | -0.0111 |

Latent-level diagnostic (same frozen model, 4 steps, 310 pairs, one noise sample
per pair; `guard` = paired difference against the raw bank, gain = against the
base rollout):

| bank | memory error | vs raw | inject `lambda=0.2` gain | guide `w=0.25` gain | guide vs raw |
|:--|--:|--:|--:|--:|--:|
| raw | 0.8513 | - | +0.0057 | -0.0259 | - |
| retime, oracle | 0.8424 | -0.0089 (se 0.0082, 178/310) | -0.0091 | -0.0320 | -0.0061 (se 0.0022) |
| retime + re-project, oracle | **0.8351** | **-0.0162** (se 0.0075, 172/310) | **-0.0118** | **-0.0334** | **-0.0075** (se 0.0022, 174/310) |
| retime, constant velocity | 0.8619 | +0.0105 | -0.0035 | -0.0277 | -0.0018 (se 0.0018) |

Readings:

- **Retiming works, and it is free**: it needs no model at inference and 9.1% of
  the pixel error disappears, still 10% after removing the appearance gap.
  Paired over 310 clips it wins 289 times, so this is not tuning noise.
- **Re-projection alone is useless, on top of retiming it is small**: a homography
  can only move pixels that the memory frame already contains. When the two
  traversals are metres apart along the road, the road the target sees is simply
  not in the remembered frame, so `warp` alone does nothing (+0.0012); after
  retiming has picked the right frame the residual pose error is already only
  1-2 pixels, and warping recovers a further 0.9% of the latent error.
- **The start-pose offset is already negligible**: the grid-place matcher starts
  the two visits within 0.13 m / 0.9 deg (p90 0.35 m / 0.9 deg), which is why the
  spatial half of the alignment buys so little.
- **Geometry is only ~15% of the memory error**: even with the target's real
  future as the reference, the pixel error falls from 0.164 to 0.150. The rest is
  appearance (different time of day, exposure, white balance) and dynamic objects,
  which no geometric transform can remove. At the latent level this shows up as
  the memory error staying ~2x the base rollout.
- **The reference geometry has to be the plan**: constant-velocity extrapolation
  makes the clip *worse* (+0.0105); oracle retiming halves the picture. At
  inference the planner's own 8 waypoints are the natural reference, which is the
  next experiment (plan-guided retiming) rather than a constant-speed guess.

Delivery: with the aligned bank the start-state injection stops being harmful
(+0.0057 -> -0.0118) and the step-wise guidance gain grows from 0.0259 to 0.0334
(29% more), but both are still small compared with what the oracle future reaches
in P0 (0.326). The remaining lever is not the geometry of the clip; it is the
appearance gap and the fact that the bank stores only two visits per place.

### P1b: plan-guided retiming (the deployable version)

P1 needs the target's real future, which does not exist at inference. The
released planner's own 8 waypoints do, so `experiment/plan_target_tracks.py` runs
the base planner (`strength=0`, official 20 steps, seed 0, cached prompt) once per
pair and stores its plan in the clip frame. The plan is a good geometry
reference: over 310 trainval pairs its endpoint is 1.61 m (median, p90 3.65) from
the real endpoint after travelling 32.2 m, with a 0.011 rad heading error --
against constant velocity, which ignores the turn entirely.

| bank | memory | vs raw | wins | inject `lambda=0.2` gain | guide `w=0.25` gain | guide vs raw |
|:--|--:|--:|--:|--:|--:|--:|
| raw | 0.8513 | - | - | +0.0057 | -0.0259 | - |
| retime, oracle | 0.8424 | -0.0089 | 178/310 | -0.0091 | -0.0320 | -0.0061 (se 0.0022) |
| retime + warp, oracle | 0.8351 | -0.0162 | 172/310 | -0.0118 | -0.0334 | -0.0075 (se 0.0022) |
| retime, constant velocity | 0.8619 | +0.0105 | 152/310 | -0.0035 | -0.0277 | -0.0018 |
| **retime, planner** | 0.8434 | **-0.0080** | 191/310 | -0.0059 | **-0.0292** | -0.0033 (se 0.0018, 153/310) |
| **retime + warp, planner** | 0.8417 | **-0.0097** | 157/310 | -0.0069 | **-0.0287** | -0.0028 (se 0.0017) |

- **The plan is worth almost as much as the oracle**: it recovers 90% of the
  oracle's retiming gain on the memory error (-0.0080 of -0.0089) and 54-60% of
  the gain on the guided rollout, where constant velocity recovers nothing.
- **Deployable numbers**: the guided gain goes from -0.0259 to -0.0292 (13%
  stronger), the memory error drops 0.9%, and the start-state injection is still
  slightly negative (-0.0059 vs +0.0057 raw). Pixel error agrees: plan-guided
  retiming is -0.0141 (284/310 wins) against oracle -0.0149.
- **Re-projection on top is not worth wiring up**: with the plan it moves the
  memory error a little (-0.0097 vs -0.0080) but not the guided rollout
  (-0.0028 vs -0.0033). Retiming alone is the mechanism to keep.
- **The size of the win is set by the geometry share**: even the oracle ceiling is
  a 29% stronger guidance gain, because 85% of the memory mismatch is appearance
  and dynamics, not pose. Closing the rest needs the appearance side (per-channel
  moment matching, low-frequency-only injection) and more than two memories per
  place, not a better warp.

```bash
python experiment/plan_target_tracks.py --pairs outputs/rfwm/data/schema_pairs_trainval_mem-trainval.json \
  --index outputs/clip_index_trainval.json --out outputs/rfwm/data/plan_tracks_trainval.json
python experiment/align_memory_clip.py --stage both --target plan \
  --plan-tracks outputs/rfwm/data/plan_tracks_trainval.json --variants retime \
  --bank-out outputs/rfwm/data/schema_bank_aligned/plan --pairs-out outputs/rfwm/data
python experiment/diag_memory_mechanism.py --pairs outputs/rfwm/data/schema_pairs_trainval_mem-trainval_retime_plan.json \
  --out outputs/rfwm/results/diag_memory/retime_plan --limit 310 --conditions inject,guide_mem
python experiment/compare_diag_runs.py --runs raw=<raw>/rows.jsonl plan=<plan>/rows.jsonl
```

### P2: the appearance side

P1 left the memory mismatch mostly explained by appearance and dynamics: even with
the target's real future as the reference, the pixel error only fell 15%. Two
inference-time normalisations of the anchored clip test that directly
(`dcrm/rfwm/injection/appearance.py`, no training, no extra data):

* ``norm`` -- transfer the per-channel mean/std of the current frame onto the clip
  (the anchor only removes one global offset, not the per-channel gain);
* ``lowpass[K]`` -- area-downsample the latent by ``K`` and bilinear-upsample back,
  so the clip keeps its coarse spatial structure and loses its details.

310 trainval pairs, plan-retimed bank, 4 steps, guidance weight 0.25, one noise
sample per pair:

| clip | memory error | guided error | gain vs base | paired wins |
|:--|--:|--:|--:|--:|
| released bank | 0.843 | 0.366 | -0.029 (se 0.0025) | 252/310 |
| `norm` | 0.736 | 0.363 | -0.032 (se 0.0022) | 277/310 |
| `lowpass2` | 0.549 | 0.347 | -0.048 (se 0.0022) | 295/310 |
| **`lowpass4`** | **0.499** | **0.344** | **-0.051** (se 0.0021) | **299/310** |
| `lowpass8` | 0.513 | 0.346 | -0.049 (se 0.0020) | 299/310 |
| `norm+lowpass4` | 0.648 | 0.358 | -0.037 (se 0.0020) | 292/310 |

- **Low-pass is the lever**: the memory error drops 41% and the guided gain grows
  74% (-0.029 -> -0.051), on 299 of 310 records rather than on average only.
  Factor 4 is the sweet spot; 2 keeps too much detail, 8 removes structure.
- **Moment matching is nearly worthless and hurts when combined** (-0.032 alone,
  -0.037 on top of the low-pass against -0.051): re-imposing the current frame's
  per-channel contrast on a blurred clip restores the variance that the low-pass
  deliberately removed. The colour gap is real but it is not what limits the
  rollout.
- **The optimal weight becomes less critical**: over-pulling at w=0.5 costs
  +0.085 with the released clip and only +0.014 once the details are gone, i.e.
  what the memory gets wrong is exactly what the low-pass removes.
- **Reading**: what a remembered clip can contribute is *where the road goes and
  how the ego moves*. Its appearance belongs to another day, and the frozen model
  already knows the current one from frame 0, so detail competes instead of helping.

The pipeline exposes it as ``--memory-appearance`` on `scripts/eval_schema_init.py`
(applied after the anchor, before the start state and the guidance), and the same
56-place test set moves accordingly:

| memory pipeline | `gate@4` | `guide@4` | guide vs base |
|:--|--:|--:|--:|
| released clip | 0.6208 | 0.6123 | -0.0140 (se 0.0058, 33/56) |
| plan-retimed clip | 0.6127 | 0.6096 | -0.0167 (se 0.0053, 38/56) |
| **low-passed clip** | 0.6118 | **0.5863** | **-0.0400** (se 0.0045, 53/56) |
| retimed + low-passed | 0.6097 | 0.5868 | -0.0395 (se 0.0042, 54/56) |

`base@4` stays 0.6263 in all four runs. The two levers overlap on the guided
rollout (0.5863 vs 0.5868, well inside one standard error) but not on the start
state, where retiming is still worth 0.002; low-pass is the change that matters,
and it is a single function of the clip and the current frame.

```bash
python scripts/eval_schema_init.py --config configs/schema_gate/eval.yaml \
  --memory-appearance lowpass4 --decoded-metrics 0
```

### Full-data retraining

The bank now holds 759 encoded clips, so rebuilding the pairs yields **636 pairs
over 318 places** (the previous presets trained on 310 pairs of 155 places).
Two trainer defects surfaced while doing it and are fixed:

* the preference term was `BCE((E_b - E_a) / tau, 1[E_a < E_b])`, written on the
  labels only, so it was a constant (logged `pref` never moved, no gradient);
  `dcrm.rfwm.injection.gate.preference_loss` is the hinge on the predicted
  strength, shared with the action trainer;
* `SchemaGate` initialised the log-variance offset on the wrong head, so the
  initial `lambda` clamped at 0.5 instead of the intended 0.2.

Retraining on the full set (`configs/schema_gate/train_full.yaml`, heads 800
epochs, delta 3 epochs): `lambda` mean 0.307 +/- 0.052 on trainval (range
0.079-0.5), log-variance correlation with the realised errors 0.944 (memory) and
0.924 (base), delta loss 0.297. The test-set comparison against the 310-pair gate
(all runs share `base@4` = 0.6263):

| memory pipeline | `gate@4` | vs base | `guide@4` | vs base | old gate `guide@4` |
|:--|--:|--:|--:|--:|--:|
| released clip | 0.6175 | -0.0088 (se 0.0147, 23/56) | 0.6122 | -0.0141 (se 0.0055, 34/56) | 0.6123 |
| low-passed clip | 0.6068 | -0.0195 (se 0.0142, 28/56) | **0.5869** | **-0.0394** (se 0.0043, 53/56) | 0.5863 |
| plan-retimed clip | 0.6132 | -0.0131 (se 0.0143, 30/56) | 0.6105 | -0.0158 (se 0.0052, 41/56) | 0.6096 |
| retimed + low-passed | 0.6067 | -0.0197 (se 0.0142, 33/56) | 0.5880 | -0.0383 (se 0.0041, 54/56) | 0.5868 |

- **The retraining moves the start state a little and the guided rollout not at
  all**: `gate@4` on the low-passed clip improves 0.6118 -> 0.6068, while
  `guide@4` stays where it was (within one standard error everywhere). The start
  state is still a coin flip against the base model (28 wins / 28 losses), and
  the best configuration is still step-wise guidance over a low-passed clip.
- **The gate's spread widened and its ordering got weaker**: on the test pairs
  `lambda` mean 0.283, range 0.125-0.5, correlation -0.13 with the realised memory
  error (the 310-pair gate: 0.295, 0.205-0.377, -0.44). The extra training pairs
  come from the same trainval split while the test memories are cross-split, so
  the head has learned more trainval-specific spread that does not transfer.
- **Most of the wall clock of a training run is the delta stage** (3 epochs x 636
  pairs of differentiable rollout, ~210 s per epoch); the labels stage is ~5 min
  and is cached in `labels.jsonl`, so `--stage fit` can reuse it.

### Policy gate and delivery ablation (current video branch)

`configs/schema_gate/train.yaml` trains the `PolicyGate` on 310 trainval pairs
(248 train / 62 held-out calibration places) over the grid
`{0, 0.05, ..., 0.9}` with PSNR improvement as the objective
(31,227 trainable parameters). On the 56-place test set
(`outputs/rfwm/results/schema_gate/eval_policy_pair/summary.json`):

| condition | rel-L2 | cosine | PSNR | SSIM | warp |
|:--|--:|--:|--:|--:|--:|
| `base@4` | 0.6263 | 0.7858 | 19.10 | 0.6196 | 11.83 |
| `guide@4` (`PolicyGate`, budget schedule) | **0.5927** | **0.8038** | **19.57** | **0.6390** | **10.50** |

Paired rel-L2 delta -0.0336 (se 0.0030, 54/56 wins). On the 44 test scenes with a
memory (`eval_policy_navtest56`), decoded PSNR improves +0.303 (se 0.038, 40/44
wins) and SSIM +0.005 (35/9 wins/losses), but **LPIPS degrades +0.026 (0/44
wins)**: low-passing the clip and guiding toward it smooths detail that LPIPS
penalises even when MSE improves. This is an open trade-off.

The delivery-schedule ablation (`experiment/ablate_injection_schedule.py`,
config `configs/schema_gate/ablate_schedule.yaml`) shows `constant` per-step
guidance is stronger than the `budget` schedule currently used in the training
configs: at fixed strength 0.3, rel-L2 is 0.5843 (`constant`) vs 0.6075
(`budget`), and PSNR +0.429 vs +0.263. Using `constant` or re-calibrating the
strength grid under `budget` is an unresolved decision.

Full-split navtest evaluation (`experiment/eval_video_gate_navtest.py`) was run
once with the older `train_all` checkpoint (`SchemaGate`, 12,146 scenes, 11,273
with memory) and degraded every metric: PSNR -0.134, SSIM -0.012, LPIPS +0.089
(worse). It has not yet been rerun with the `PolicyGate` checkpoint through
`configs/schema_gate/eval_video_navtest.yaml`, so out-of-split generalisation is
still unverified.

### VGGT static-memory prototype (exploratory, negative)

`experiment/static_memory_vggt.py` fuses several trainval visits of a place into
a VGGT-reconstructed static point cloud and renders a memory clip for the 56
test pairs. `experiment/eval_static_memory_quality.py` shows it does not beat a
single remembered clip: `static` vs `raw` rel-L2 +0.007 (28/28 wins), PSNR
-1.14, SSIM -0.154, LPIPS +0.359; `static_lowpass` improves rel-L2 by 0.064
(40/56) but degrades PSNR -0.73, SSIM -0.194 and LPIPS +0.553. Keep as an
exploratory branch only.

## 7. Falsification

| Question | Signal that would falsify the claim |
|:--|:--|
| Does memory help at matched steps? | `guide@K` rel-L2 >= `base@K` on the paired test set |
| Is the gate doing anything? | `guide@K` >= `fixed{s}@K` for the selected strength |
| Is the strength meaningful? | predicted improvement uncorrelated with realised objective gain |
| Is it just the extra stochasticity? | `base@K` with matched schedule matches `guide@K` |
| Does the gain generalise? | full-split navtest deltas <= 0 |

## 8. Risks

| Risk | Early signal | Mitigation |
|:--|:--|:--|
| Place unit too coarse | few pairs per place | larger grid cell, map matching |
| Memory clip misaligned in time | `delta` saturates | encode a fixed offset from place entry, or retime |
| Gate overfits place identity | train loss << held-out | drop `exposure`/`kappa` or add dropout |
| Frozen model ignores the state | all conditions equal | check `sigma_schedule` against the base grid |
| Temporal coherence drops | warp error rises | align the memory clip's motion, or inject only the low frequencies |
| Compute | encoding dominates | batch clips, cap visits per place |

## 9. Commands

```bash
# data (server, once)
python scripts/encode_place_visits.py --split trainval --batch-clips 8 --workers 32
python scripts/build_schema_pairs.py --out outputs/rfwm/data/schema_pairs_trainval.json
python scripts/build_schema_pairs.py --target-split test --memory-split trainval \
  --min-exposures 1 --max-pairs-per-place 1 \
  --out outputs/rfwm/data/schema_pairs_test.json

# train + evaluate
python scripts/train_schema_gate.py --config configs/schema_gate/train.yaml
python scripts/eval_schema_init.py --config configs/schema_gate/eval.yaml
```

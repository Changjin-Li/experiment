# RF-WM Implementation: Schema-Conditioned Memory Initialisation

## 0. Scope

The frozen world model (SimWAM video DiT + VAE) is never trained. The only
learned component is a small gate that turns **place-level static features** into
the **starting state of the video rollout**, so a familiar place begins its
imagination from a remembered clip instead of from pure noise. Everything else
(indexes, bank, metrics) is data plumbing and evaluation.

## 1. Module map

| Module | Responsibility | Key API |
|:--|:--|:--|
| `rfwm/route/place.py` | place ids, canonical route-relative frame, visit record | `PlaceId`, `CanonicalFrame`, `PlaceVisit` |
| `rfwm/route/segmenter.py` | group consecutive place ids into visits | `segment_visits` |
| `rfwm/route/matcher.py` | grid fallback + Viterbi lane matcher | `grid_place_id`, `match_poses_grid`, `viterbi` |
| `rfwm/injection/features.py` | 10-D static schema descriptor | `FEATURE_NAMES`, `feature_vector`, `place_consistency` |
| `rfwm/injection/gate.py` | static features -> (strength, correction) | `SchemaGate`, `memory_initial_state` |
| `rfwm/familiarity/conformal.py` | split-conformal risk control | `split_conformal_threshold`, `empirical_coverage` |
| `rollout/video.py` | frozen DiT forward, partially noised schedule | `predict_velocity`, `sigma_schedule`, `denoise_video` |
| `rollout/joint.py` | video + action rollout with a video initial state | `denoise_joint` |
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
| 1 | `log_exposure` | `log1p` of the number of visits to the place |
| 2 | `log_n_logs` | `log1p` of distinct logs that visited it |
| 3 | `kappa` | mean pairwise cosine of the place's visit signatures |
| 4 | `retrieval_sim` | cosine of the chosen memory clip with the place mean signature |
| 5 | `log_gap_days` | `log1p` of the time gap between memory and current visit |
| 6 | `same_log` | memory and target come from the same log |
| 7 | `command_match` | the navigation command is unchanged |
| 8 | `speed_diff` | `abs(v_mem - v_now) / 10` |
| 9 | `speed` | `v_now / 10` |
| 10 | `memory_speed` | `v_mem / 10` |

## 3. Injection formula

Let `z0` be the true future clip and `m` the latent clip of an earlier visit to
the same place. Two estimators of `z0` are available when the rollout starts: the
remembered clip `m + delta`, and the frozen model conditioned on the current
frame and ego state. Write their errors as `s_mem^2` and `s_base^2`. Rectified
flow defines

```text
x_sigma = (1 - sigma) z0 + sigma eps,        eps ~ N(0, I),
```

so a state built from the memory clip is

```text
x_sigma = (1 - sigma) (m + delta) + sigma eps = lambda (m + delta) + (1 - lambda) eps,
```

with `lambda = 1 - sigma`. The inverse-variance (MMSE) combination of the two
unbiased estimators gives the memory weight

```text
lambda = (1 / s_mem^2) / (1 / s_mem^2 + 1 / s_base^2)
       = s_base^2 / (s_mem^2 + s_base^2)
       = sigmoid(log s_base^2 - log s_mem^2).
```

This is the standard inverse-variance weighting of two estimators; it has the two
limits the problem needs (`s_mem -> 0` gives `lambda -> 1`, an untrustworthy memory
gives `lambda -> 0`, i.e. the base model). The previous version weighted the
memory against the sampler prior `N(0, I)`; the conditioned model is a far
sharper estimator than that prior, which is why the prior-based formula asked for
0.59 while the measured optimum is 0.2-0.3.

Both log-variances are predicted per scene from the descriptor of section 2, so
`lambda` is an output of the gate, not a hyper-parameter. It is clipped to
`[0.02, 0.5]` (the measured optimum never exceeded 0.4) and the heads are
initialised to `lambda = 0.2`, inside the empirically useful range.

`delta` is a low-rank spatio-temporal correction produced by a second head. It is
deliberately low-frequency: a `4 x 6` code is trilinearly upsampled to the latent
grid and mapped to channels by a `1x1x1` convolution, whose weights are
zero-initialised so step 0 equals the raw memory.

Parameter count at the default width (`hidden=256`, `rank=16`, `4x6` grid,
`C=48`): **168,371** trainable parameters, all in the gate.

## 4. Training objective

Three measurements are collected once per training pair, without gradients
(`--stage labels`):

```text
e_mem  = mean((m - z_real)^2) / mean(z_real^2)            memory error
e_base = mean((x_base - z_real)^2) / mean(z_real^2)       base model error, K steps
E_a, E_b                                                  rollout error at lambda_a, lambda_b
```

The heads are fitted (`--stage fit`) with two losses that are standard for their
purpose:

```text
L_var  = mean(log s2_mem + e_mem / s2_mem) + mean(log s2_base + e_base / s2_base)
         (Gaussian negative log-likelihood with zero mean, Nix & Weigend 1994)
L_pref = BCE((E_b - E_a) / tau, 1[E_a < E_b])
         (paired preference; the pair shares the noise sample, so the scene
          difficulty cancels and only the ordering of the two strengths matters)
```

`L_var` gives `lambda` its decision-theoretic meaning; `L_pref` corrects the
analytic formula against the real, non-Gaussian error curve. `tau` is the median
`|E_a - E_b|` over the training pairs.

Finally `delta` is trained with the differentiable rollout loss at the predicted
strength:

```text
L_delta = || x_K(lambda, delta) - z_real ||^2 + gamma * mean(delta^2)
```

The timestep fed to the model is taken from `sigma` without a gradient (the state
`x_sigma` carries the same information and differentiating the sinusoidal
embedding adds bf16 noise for no benefit).

## 5. Evaluation protocol

`eval_schema_init.py` runs every condition on the same record, seed and noise
sample:

| Condition | Start state |
|:--|:--|
| `base@K` | pure noise, `K` steps (the reference) |
| `fixed{s}@K` | raw memory at noise level `s`, no learned part |
| `gate@K` | `lambda (m + delta) + (1 - lambda) eps` from the gate |

`gate` vs `fixed` isolates what the gate learns; `gate` vs `base` is the claim.
Reported: latent rel-L2 and cosine over frames `>= 1`, decoded last-frame PSNR /
SSIM, temporal difference, flow-warp error and latency. The summary also
contains the strength distribution, its correlation with the realised memory
error, a *decision* block (per-record regret against the best of the fixed-strength
grid and the base, plus the correlation between the predicted strength and the
per-record argmin), and a split-conformal block: the threshold on
`E_gate - E_base - epsilon` calibrated on half the test places and the coverage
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

## 7. Falsification

| Question | Signal that would falsify the claim |
|:--|:--|
| Does memory help at matched steps? | `gate@K` rel-L2 >= `base@K` on the paired test set |
| Is the gate doing anything? | `gate@K` <= `fixed{s}@K` for every fixed `s` |
| Is the strength meaningful? | predicted `s^2` uncorrelated with the realised memory error |
| Is it just the extra stochasticity? | `base@K` with matched start sigma matches `gate@K` |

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

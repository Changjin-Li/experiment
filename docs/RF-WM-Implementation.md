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
the same place. Write the memory error as `m - z0 ~ N(0, s^2 I)` and the base
sampler's prior as `N(0, I)` (latents have near-unit variance after the VAE's
normalisation, and the calibration below is scale free). Rectified flow defines

```text
x_sigma = (1 - sigma) z0 + sigma eps,        eps ~ N(0, I),
```

so a state built from the memory clip is

```text
x_sigma = (1 - sigma) (m + delta) + sigma eps = lambda (m + delta) + (1 - lambda) eps,
```

with `lambda = 1 - sigma`. Two independent unbiased estimates of `z0` are
available, `N(m + delta, s^2 I)` from memory and `N(0, I)` from the prior. Their
inverse-variance (MMSE) combination gives the memory weight

```text
lambda = (1 / s^2) / (1 / s^2 + 1) = 1 / (1 + s^2),      sigma = s^2 / (1 + s^2).
```

This is the minimiser of `E || z0 - lambda (m + delta) - (1 - lambda) eps ||^2`
for unbiased estimates. It has the two limits the problem needs: `s -> 0` gives
`lambda -> 1` (trust the memory completely, start almost clean) and `s -> inf`
gives `lambda -> 0` (fall back to the base model). The gate predicts
`r = log s^2` and applies `lambda = sigmoid(-r)`, clipped to `r in [-4, 4]` so the
rollout never fully loses the stochastic prior.

`delta` is a low-rank spatio-temporal correction produced by the second head. It
is deliberately low-frequency: a `4 x 6` code is trilinearly upsampled to the
latent grid and mapped to channels by a `1x1x1` convolution, whose weights are
zero-initialised so step 0 equals the raw memory. The frozen DiT supplies the
detail; the memory only has to supply the schema.

Parameter count at the default width (`hidden=256`, `rank=16`, `4x6` grid,
`C=48`): **168,370** trainable parameters, all in the gate.

## 4. Training objective

With `K` Euler steps of the frozen DiT starting from `x_sigma`:

```text
L = || x_K - z_real ||^2                                  (truncated rollout)
  + beta  * ( log s2_pred - log s2_real )^2                (reliability calibration)
  + gamma * mean(delta^2)                                  (correction energy)

s2_real = mean((m - z_real)^2) / mean(z_real^2)            (frames >= 1)
```

The first term is the quantity we care about and is the only reason the gate can
learn *when* to inject: at `lambda -> 1` the rollout is the raw memory (error =
memory error), at `lambda -> 0` it is the base model. The calibration term ties
`log s^2` to the realised memory error, which is what gives `lambda` its MMSE
meaning and keeps the head from drifting to a constant. The energy term keeps
`delta` small until it earns its place.

Gradients flow through `K` frozen DiT forwards; only gate parameters require
grad. The timestep fed to the model is taken from `sigma` without a gradient
(the state `x_sigma` carries the same information and differentiating the
sinusoidal embedding adds bf16 noise for no benefit).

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
error, and a split-conformal block: the threshold on
`E_gate - E_base - epsilon` calibrated on half the test places and the coverage
achieved on the other half.

## 6. Pilot result

56 test places, 310 training pairs from 155 places, one epoch, 384x672, 9 frames.
Paired latent rel-L2 on the same noise sample:

| Comparison | delta rel-L2 | SE | wins / losses |
|:--|:--|:--|:--|
| `gate@2` vs `base@2` | -0.0247 | 0.0101 | 36 / 20 |
| `gate@4` vs `base@4` | -0.0501 | 0.0101 | 40 / 16 |
| `gate@4` vs `fixed0.5@4` | +0.0093 | 0.0049 | 23 / 33 |

Latent cosine rises from 0.654 to 0.707 at 4 steps and last-frame PSNR from 16.51
to 16.83, while SSIM is flat and the flow-warp consistency proxy gets worse
(7.65 -> 11.34): the remembered clip improves static fidelity but not temporal
coherence, because it is stitched onto a different first frame. Split-conformal
coverage at `epsilon = 0.05` is 0.93 for `gate@4`.

The gate learned the right *direction* -- the predicted strength correlates
-0.37 with the realised memory error -- but its mean (0.516) is still its
initialisation and `delta` is ~0, so a fixed 0.5 is marginally better. One epoch
over 310 pairs cannot fit 168k parameters; the correction head additionally
started with a zero convolution and a 0.1 output scale, which throttled its
gradient by 10x (now 1.0).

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

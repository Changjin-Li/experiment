# RF-WM Implementation Plan

## 0. Scope

This document is the concrete implementation contract for the RF-WM framework in
`dcrm/rfwm`. It covers module structure, memory injection, training, and the
experimental workflow. The base world model (SimWAM) and VAE stay frozen.

## 1. Module map

| Module | Responsibility | Key API |
|:--|:--|:--|
| `rfwm/route/place.py` | place ids, canonical route-relative frame, visit record | `PlaceId`, `CanonicalFrame`, `PlaceVisit` |
| `rfwm/route/segmenter.py` | group consecutive place ids into visits | `segment_visits` |
| `rfwm/route/matcher.py` | grid fallback + generic Viterbi lane matcher | `grid_place_id`, `match_poses_grid`, `viterbi` |
| `rfwm/memory/place_memory.py` | multimodal prototypes + outcome/hazard/maneuver stats | `Prototype`, `PlaceMemory` |
| `rfwm/memory/store.py` | per-place store and online consolidation | `MemoryStore` |
| `rfwm/memory/retime.py` | rescale a remembered trajectory to the current speed | `retime_trajectory` |
| `rfwm/familiarity/features.py` | six interpretable gate features | `familiarity_features` |
| `rfwm/familiarity/gate.py` | numpy logistic gate | `LogisticGate` |
| `rfwm/familiarity/conformal.py` | split-conformal risk threshold | `conformal_quantile`, `split_conformal_threshold` |
| `rfwm/decision/hazard_prior.py` | hazard timing density | `HazardPrior` |
| `rfwm/decision/risk_ranking.py` | CVaR + risk-adjusted ranking | `cvar`, `risk_adjusted_scores` |
| `rollout/kv.py` | video-only rollout + memory K/V prefill | `denoise_video`, `prefill_video_kv`, `VideoKV` |
| `rollout/joint.py` | video + action rollout in one attention pass | `denoise_joint_with_memory` |
| `host/simwam.py` | frozen SimWAM load, conditioning, frame preprocessing | `SimWAMHost`, `SimWAMHostConfig` |

P0 scripts:

- `scripts/build_clip_index.py`: per-log frame index with ego state and commands.
- `scripts/build_place_index.py`: grid place ids, visits, exposure stats.
- `scripts/build_video_memory.py`, `scripts/encode_place_visits.py`: encoded
  latent banks (log-level clips and place visits).
- `scripts/eval_place_unit.py`: same-place vs different-place AUROC,
  retrieval precision@1, repeatability.

Memory-conditioned rollout scripts:

- `scripts/eval_video_init.py`: latent fidelity / PSNR / SSIM / flow warp of the
  video rollout with and without the remembered clip.
- `scripts/eval_joint_memory.py`: PDMS of the action-only path, the joint
  rollout and the joint rollout with memory, on the same records and seed.
- `scripts/build_place_prototypes.py`, `scripts/memory_outcomes.py`,
  `scripts/place_exposure_stats.py`: memory-side artifacts.

## 2. Place representation

### 2.1 Identity

`PlaceId(key, level, map_id)`.

- Map-based: `key = f"{map_id}:{lane_id}:{direction}:{s_bin}"`.
- Grid fallback: `key = f"g:{cx}:{cy}:{hb}"` with 20 m cells and 8 heading bins.
- Levels: `micro` (lane segment), `meso` (intersection approach/merge),
  `route` (ordered sequence).

### 2.2 Canonical frame

Anchored at the place's decision point (stop line / merge point / lane-choice
point), with x along the lane and y lateral:

```text
p_local = R(-heading) (p_global - origin)
```

Ego poses, agent boxes, and future trajectories are transformed to this frame
before prototypes are compared.

### 2.3 Visits and context

`segment_visits` groups consecutive frames with the same place id. Each visit
stores entry/decision time, duration, canonical frame, and a context bucket
(hour bucket, traffic density, weather if available). Context matters: the same
place at rush hour is not the same experience.

## 3. Place memory

Each `PlaceMemory` stores up to `max_modes=5` prototypes:

```text
Prototype:
  latent          [C,T,H,W] future clip (VAE latent)
  count
  outcome_mean    PDM 6-D mean
  outcome_var     PDM 6-D variance
  hazard_counts   {kind: frequency}
  maneuver_mean   [8,3] action template
  context_counts  {bucket: count}
```

Consolidation (`PlaceMemory.add`):

1. assign the new latent to the nearest prototype by cosine similarity;
2. if the distance exceeds `new_mode_threshold`, add a new mode (up to `max_modes`);
3. EMA-update the prototype latent, outcome mean/variance, maneuver, hazards;
4. update `kappa` (exposure-to-prototype consistency);
5. `effective_exposure()` counts distinct context buckets, not raw visits.

Prototype initialization is unsupervised (no training): cluster future latents
with PCA + k-means per place, or use the online EMA above.

## 4. Familiarity gate

Features (`familiarity_features`):

1. `log_eff_exposure`
2. `kappa` (prototype consistency)
3. `outcome_sigma` (PDM dispersion)
4. `compat` (current latent vs best prototype)
5. `accel_std` (dynamics stability)
6. `route_continuity`

Gate: `LogisticGate` with standardization and L2. Training labels come from
held-out exposures:

```text
label = 1[ E_fast <= E_slow + epsilon ]
```

Calibration: `split_conformal_threshold(deltas, delta, epsilon)` returns the
threshold on `E_fast - E_slow - epsilon` such that, with probability at least
`1 - delta`, the fast path is safe. The gate only opens the fast path when the
conformal threshold is satisfied.

## 5. Rollout paths

### 5.1 Joint baseline

`denoise_joint_with_memory` at 384x672, 9 frames (4 s), 10 steps, with
`mot_attention_mask_mode="action_attends_video"`: action tokens attend the full
video, video never attends action, so memory reaches the decision only through
the generated frames.

### 5.2 Memory-conditioned rollout (live)

1. VAE-encode the remembered clip of an earlier visit to the same place.
2. Prefill it once at timestep 0 (`prefill_video_kv`).
3. Append the cached K/V as fixed attention columns for every denoising step;
   the clip itself is never updated and the current frame stays latent frame 0.

This is the only memory path in the tree. It lowers video-latent error at a
fixed step count (rel-L2 0.766 vs 0.825 for pure noise at 4 steps) but does not
yet lift PDMS, because the joint action branch itself trails the deployed
action-only path.

### 5.3 Latent initialisation (retired)

Starting the video ODE from the remembered latent at noise level sigma
(`x_sigma = (1 - sigma) z0 + sigma eps`) and learning the injection strength
were both implemented and measured. With the matched no-memory control at the
same sigma, the memory prior was within noise on PDMS (win/loss 17/16), and the
learned strength gate reached 0.38 training accuracy against a 0.33 label rate.
The code was removed; the run logs are kept under
`outputs/rfwm/results/logs/`.

## 6. Anticipatory decision

- `HazardPrior` gives a timing density over hazard events relative to the
  decision point (cut-ins, hard braking, occlusions).
- `risk_adjusted_scores` subtracts `sqrt(outcome_var)` and hazard risk from the
  world model's imagined score; `cvar` summarizes the worst tail.
- The final ranking combines imagined outcome, place outcome distribution, and
  hazard timing.

## 7. Training details

| Component | Trained? | Data | Objective |
|:--|:--|:--|:--|
| SimWAM video/action, VAE | no | — | — |
| Prototypes | no | same-place future latents | PCA + k-means / EMA |
| Familiarity gate | yes | features → fast-safe label | BCE + conformal calibration |

Prototypes come from `scripts/build_place_prototypes.py` (no training). The gate
fits `LogisticGate`; its training entry point was removed together with the
sigma-initialisation line and has to be rebuilt on top of the joint rollout when
the fast path returns.

Gate procedure:

1. compute `E_fast` and `E_slow` on held-out exposures;
2. label fast-safe;
3. fit `LogisticGate` on training places, calibrate on validation places;
4. report speedup–coverage and the conformal risk guarantee.

Hyperparameters to sweep:

- `K ∈ {2, 4, 6, 8}` denoising steps
- `max_modes ∈ {3, 5}`
- `delta ∈ {0.05, 0.1, 0.2}`, `epsilon ∈ {0.03, 0.05, 0.1}`

## 8. Experimental workflow

| Stage | Content | Metrics | Falsification |
|:--|:--|:--|:--|
| E0 | place index + exposure stats | places_ge2/3/5 | <20 micro places with ≥3 visits → coarser/map matching |
| E1 | prototype quality, leave-one-visit-out | prototype error, retrieval precision, compat AUROC | prototype ≈ random |
| E2 | step–fidelity Pareto with and without memory | latent error vs steps, latency | no fidelity gain at matched steps |
| E3 | decision quality of the joint rollout | PDMS, ADE vs the action-only path | joint stays below action-only, so memory cannot be attributed |
| E4 | memory-conditioned decision | PDMS delta vs matched no-memory control | delta inside noise |
| E5 | learning curve + transfer | performance vs exposure 1/3/5/10; held-out places | flat curve / no transfer |
| E6 | controls | shuffle/wrong-place/random memory | wrong place equally good |

Primary figures:

1. latent error vs denoising steps (memory vs random init);
2. PDMS delta of the joint rollout against its matched control;
3. performance vs exposure (human-like learning curve);
4. hazard anticipation lead-time distribution.

## 9. Risks and mitigations

| Risk | Early signal | Mitigation |
|:--|:--|:--|
| Too few repeated places | E0 counts low | coarser grid, map matching, place equivalence, simulated re-traversals |
| Prototype heterogeneity | E1 error high | multiple modes, better retrieval, context buckets |
| Joint rollout below the action-only path | E3 gap stays large | diagnose the action branch before attributing memory effects |
| Decision metrics saturate | PDMS bimodal at 0 / >0.7 | report win/loss counts, not only the mean |
| Compute cost | — | base frozen; only the small gate is trained |

## 10. Immediate next step

The joint rollout trails the deployed action-only path by a wide margin, so the
next measurement is a diagnostic rather than a new variant:

1. run the action branch inside the joint rollout on ground-truth video tokens;
2. compare against `infer_action` on the same records and seed;
3. only if the gap closes, re-measure the memory effect on PDMS.

The place unit (E0) is already built; `scripts/eval_place_unit.py` reports it from
an encoded latent bank.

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
| `rfwm/familiarity/features.py` | six interpretable gate features | `familiarity_features` |
| `rfwm/familiarity/gate.py` | numpy logistic gate | `LogisticGate` |
| `rfwm/familiarity/conformal.py` | split-conformal risk threshold | `conformal_quantile`, `split_conformal_threshold` |
| `rfwm/rollout/prototype_init.py` | pin current first frame + noise to `t0` | `warm_start`, `add_noise` |
| `rfwm/rollout/fast_path.py` | model-agnostic short rollout | `fast_rollout`, `estimate_speedup` |
| `rfwm/decision/hazard_prior.py` | hazard timing density | `HazardPrior` |
| `rfwm/decision/risk_ranking.py` | CVaR + risk-adjusted ranking | `cvar`, `risk_adjusted_scores` |

P0 scripts:

- `scripts/build_place_index.py`: grid place ids, visits, exposure stats.
- `scripts/eval_place_unit.py`: same-place vs different-place AUROC,
  retrieval precision@1, repeatability.

Reused infrastructure:

- `dcrm/host_simwam.py`, `dcrm/rollout_joint.py`, `dcrm/video_adapter.py`.
- `scripts/build_clip_index.py`, `scripts/build_video_memory.py`,
  `scripts/encode_place_visits.py`; older entry points live in
  `archive/old_idea/scripts/` (e.g. `compute_real_pdm.py`, `gt_video_control.py`).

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

## 5. Fast / slow rollout

### 5.1 Slow path

The existing 20-step joint denoiser (`denoise_joint_with_memory`) at
768x1344, 9 frames (4 s).

### 5.2 Fast path

1. Select the prototype with the best compatibility score.
2. Replace the prototype's first latent frame with the current condition frame.
3. Add noise at `t0` (default 0.3; sweep 0.2–0.5).
4. Run `K` denoising steps (default 4; sweep 2–8).
5. Optional residual adapter:

```text
z_fast = z_prototype + Delta_theta(z_prototype, z_current, proprio)
```

`Delta_theta` is a small (≈8 M) low-resolution 3D residual or a token-space
low-rank adapter, trained on cross-exposure pairs:

```text
loss = ||z_fast - z_real||^2 + lambda_a ||tau_fast - tau_real||^2
       + lambda_r ||Delta||^2
```

6. Action prior: replace 8 random action samples with the place's `A_p` modes,
   then refine.

Speed sources: 20 → 4 steps, 8 → 2–3 action modes.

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
| Compatibility model (optional) | yes (small MLP) | (prototype, current) → future distance | regression / ranking |
| Familiarity gate | yes | features → fast-safe label | BCE + conformal calibration |
| Residual adapter (optional) | yes (~8 M) | cross-exposure pairs | latent MSE + action MSE + residual norm |

Adapter pairs: for each place with ≥2 visits, use visit A as prototype and visit
B as current; target = B's real future. Add wrong-place prototypes as negatives.

Gate procedure:

1. compute `E_fast` and `E_slow` on held-out exposures;
2. label fast-safe;
3. fit `LogisticGate` on training places, calibrate on validation places;
4. report speedup–coverage and the conformal risk guarantee.

Hyperparameters to sweep:

- `t0 ∈ {0.2, 0.3, 0.5}`
- `K ∈ {2, 4, 6, 8}`
- `max_modes ∈ {3, 5}`
- `delta ∈ {0.05, 0.1, 0.2}`, `epsilon ∈ {0.03, 0.05, 0.1}`

## 8. Experimental workflow

| Stage | Content | Metrics | Falsification |
|:--|:--|:--|:--|
| E0 | place index + exposure stats | places_ge2/3/5 | <20 micro places with ≥3 visits → coarser/map matching |
| E1 | prototype quality, leave-one-visit-out | prototype error, retrieval precision, compat AUROC | prototype ≈ random |
| E2 | fast path speed–accuracy | error–steps Pareto, speedup | no ≤1/3 steps at ≤5% error |
| E3 | gate | speedup–coverage, conformal risk | gate cannot keep both speed and safety |
| E4 | anticipation | hazard lead time, near-miss, familiar PDM | no gain beyond visual consistency |
| E5 | learning curve + transfer | performance vs exposure 1/3/5/10; held-out places | flat curve / no transfer |
| E6 | controls | shuffle/wrong-place/capacity/random gate | wrong place equally good |

Primary figures:

1. latent error vs denoising steps (fast vs random init vs no memory);
2. speedup–coverage under the conformal gate;
3. performance vs exposure (human-like learning curve);
4. hazard anticipation lead-time distribution.

## 9. Risks and mitigations

| Risk | Early signal | Mitigation |
|:--|:--|:--|
| Too few repeated places | E0 counts low | coarser grid, map matching, place equivalence, simulated re-traversals |
| Prototype heterogeneity | E1 error high | multiple modes, compatibility model, residual adapter |
| Fast path degrades | E2 Pareto below slow | conformal gate falls back to slow |
| Decision metrics saturate | E4 PDM ≈ 1 | use anticipation lead time and near-miss as primary |
| Compute cost | — | base frozen; only small gate/adapter trained |

## 10. Immediate next step

Run P0 on the server:

```bash
python scripts/build_place_index.py --cell-size 20 --heading-bins 8
python scripts/eval_place_unit.py
```

If the P0 place-unit metrics pass, implement `train_gate.py` and
`eval_fast_slow.py`; otherwise fix the place representation first.

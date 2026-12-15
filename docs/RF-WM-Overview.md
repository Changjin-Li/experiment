---
title: "RF-WM: Route Familiarity for Rollout World Models"
status: framework-v1
date_updated: "2026-12-15"
---

# 0. One-sentence thesis

A rollout world model should not re-imagine every frame from scratch: repeated
traversals of a place should consolidate into a **route prior** that enables
**few-step, anticipatory decisions** — faster and better, like an experienced
driver.

# 1. Why this is not another memory-injection paper

Our experiments showed that KV memory improves 4 s rollout consistency only in
stable, compatible segments, and that this does not transfer to PDM. Episodic
retrieval is one-shot and frame-level; human route familiarity is
**consolidated, place-level, and dual-process**. RF-WM changes the memory unit,
the role of memory, and the evaluation target:

| Dimension | Episodic injection (previous) | RF-WM |
|:--|:--|:--|
| Unit | frame / episode chunk | place / segment, consolidated across visits |
| Role | condition the generator | initialize and shortcut imagination |
| Compute | same 20 steps every frame | starts closer to the answer on familiar places |
| Evaluation | average fidelity / PDM | speed at matched error, anticipation, learning curve |

# 2. Three falsifiable claims

| ID | Claim | Test |
|:--|:--|:--|
| H1 | Familiar places admit fewer denoising steps at matched rollout error | error–steps Pareto; speedup at ≤5% error |
| H2 | Familiarity improves **anticipatory** decisions, not just visual consistency | hazard lead time, near-miss rate, familiar-place PDM |
| H3 | The effect grows with exposure and transfers few-shot, like human learning | exposure 1/3/5/10 learning curve; held-out places; shuffled/wrong-place controls |

# 3. Architecture

```text
offline: map/grid place index -> visits, exposure statistics, latent bank
                     ↓
online:  scenario descriptor (memory/current similarity, pose residual,
         speed ratio, gap, exposure, kappa, command match)
                     ↓
         PolicyGate -> strength candidate on a grid (0 = abstain) + delta
                     ↓
         shared delivery: per-step guidance toward (1 - sigma) memory + sigma eps
                     ↓
         frozen world model denoises K steps -> rollout, decision
```

The video gate (`dcrm/rfwm/injection/policy.py`) is decision-theoretic rather
than an analytic inverse-variance formula: it predicts the measured improvement
over the base rollout for each candidate strength and abstains when no candidate
clears a margin calibrated on held-out places. The inverse-variance
`SchemaGate` (`dcrm/rfwm/injection/gate.py`) remains only for the action-prior
branch. The shared delivery operator (`dcrm/rfwm/injection/delivery.py`) applies
the selected strength and correction after each Euler step.

Implementation status: place unit, scenario descriptor, policy gate, shared
delivery operator, low-frequency clip preparation, pair builder, config-driven
training and test-set evaluation are implemented. The decision layer (hazard
prior, risk ranking), episodic / attention-context memory and retired side
scripts were removed from the tree. On the 56-place test set the low-passed
memory lowers latent rel-L2 from 0.6263 to 0.5927, but LPIPS degrades and the
full-split navtest result with the policy gate is still pending; see
`docs/RF-WM-Implementation.md` for numbers and caveats.

# 4. Novelty vs recent work

- **RecallWorld** (2611.28666): scene persistence across revisits; no decision
  familiarity, no fast path.
- **FAR / Learning What to Recall** (2609.34677): learned episodic retrieval for
  prediction; no cross-exposure consolidation, no speed.
- **MemAnchorWorld** (2611.32745): historical evidence + residual correction for
  occupancy forecasting; no familiarity gate or learning curve.
- **GROME** (2610.39812): factorized static/dynamic memory for video drift; no
  decision layer.
- **NeuroKalman** (2602.11183): memory-augmented Kalman correction; no place
  consolidation or adaptive compute.
- **RIWM** (2609.03774): safety-critical episodic memory + assurance; no fast
  path or exposure-dependent learning.

The new combination is: **place-level static schema + deployment-calibrated
strength selection + low-rank memory correction + conformal risk control**.

# 5. The data gate

Before training the gate, verify the place unit:

1. enough places with >= 3 visits (`build_place_index.py` reports
   `places_ge2/3/5`);
2. revisit signatures are consistent: mean pairwise cosine `kappa` of a place's
   visit signatures should be far above the cross-place mean;
3. the bank covers enough distinct logs, so a test visit can be initialised from
   a *training* visit of the same place.

If the counts are too low, fix the place representation (coarser grid, map
matching) before touching the model.

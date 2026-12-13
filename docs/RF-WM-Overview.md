---
title: "RF-WM: Route Familiarity for Rollout World Models"
status: framework-v1
date_updated: "2026-12-06"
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
online:  place id -> static descriptor (exposure, kappa, retrieval, speed, gap)
                     ↓
         gate -> (injection strength lambda, low-rank memory correction delta)
                     ↓
         x_sigma = lambda (m + delta) + (1 - lambda) eps      (sigma = 1 - lambda)
                     ↓
         frozen world model denoises K steps -> rollout, decision
```

The strength is derived, not tuned: with memory error variance `s^2` the MMSE
weight of the memory against the sampler prior is `lambda = 1 / (1 + s^2)`, so
the gate only has to predict *how wrong the remembered clip is*, a quantity it
can learn from revisits.

Implementation status: the place unit, the static descriptor, the gate, the
partially noised video rollout, the pair builder, the training loop and the
test-set comparison are implemented. The decision layer (hazard prior, risk
ranking) and the episodic / attention-context memory paths were removed from the
tree; see `docs/RF-WM-Implementation.md` for the current contract.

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

The new combination is: **place-level static schema + MMSE-calibrated latent
initialisation + low-rank memory correction + conformal risk control**.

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

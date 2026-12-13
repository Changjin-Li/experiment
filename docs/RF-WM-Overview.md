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
| Compute | same 20 steps every frame | fast path on familiar places, slow otherwise |
| Evaluation | average fidelity / PDM | speed at matched error, anticipation, learning curve |

# 2. Three falsifiable claims

| ID | Claim | Test |
|:--|:--|:--|
| H1 | Familiar places admit fewer denoising steps at matched rollout error | error–steps Pareto; speedup at ≤5% error |
| H2 | Familiarity improves **anticipatory** decisions, not just visual consistency | hazard lead time, near-miss rate, familiar-place PDM |
| H3 | The effect grows with exposure and transfers few-shot, like human learning | exposure 1/3/5/10 learning curve; held-out places; shuffled/wrong-place controls |

# 3. Architecture

```text
offline: map/grid place index -> exposure statistics
                     ↓
        PlaceMemory (prototypes, outcomes, hazards, maneuvers)
                     ↓
online: current frame -> place id -> familiarity gate
        ├─ familiar: remembered clip as fixed attention context + K steps
        └─ unfamiliar: full rollout from noise
                     ↓
        anticipatory decision (hazard timing + CVaR over place outcomes)
                     ↓
        consolidate after every visit (EMA, no base weight updates)
```

Implementation status: the place index, `PlaceMemory` consolidation, the
familiarity gate and the conformal threshold exist as numpy modules; the rollout
side currently supports the remembered clip as attention context only. Starting
the video ODE from the remembered latent at a reduced noise level was implemented
and measured against a matched no-memory control, and it did not separate from
noise on PDMS, so it is not in the tree (see
`docs/RF-WM-Implementation.md#53-latent-initialisation-retired`).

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

The new combination is: **place-level consolidation + prior-initialized few-step
rollout + conformal familiarity guarantee + exposure learning curve**.

# 5. The P0 gate

Before building the fast path, verify the place unit:

1. same-place vs different-place future distance AUROC > 0.75;
2. retrieval precision@1 > 0.7;
3. repeatability κ increases with exposure;
4. enough places with ≥3 visits (micro ≥20 or meso ≥40).

If P0 fails, fix the place representation (map matching, coarser grid, learned
place embeddings) before touching the model.

# MemWAM: Memory-Initialized World-Action Model

MemWAM augments the frozen SimWAM world-action model with a learnable memory
system that initializes video/action latents from familiar-scene memory instead
of pure Gaussian noise. The mainline architecture is fully learned and trained
with prior, flow-matching, planning, alignment and critic objectives; manual
candidate generators, hand-crafted action rules and fixed decision thresholds
are intentionally not part of the architecture.

## Repository layout

```text
memwam/
  paths.py                 # env-overridable path resolution
  data/                    # NAVSIM interface, packed dataset, clip index, metric cache
    packed.py              # packed video/action dataset for MemWAM
    action_utils.py        # action-space normalization and retiming
  eval/                    # metrics, official PDM pool and video metrics
  experiments/             # YAML config merging and result provenance
  host/                    # frozen SimWAM host wrapper
  memory/                  # unified memory construction subsystem
    config.py              # shared memory schema configuration
    encoding.py            # frozen SimWAM VAE clip encoding utilities
    route/                 # layered route-memory construction and causal retrieval
    static3d/              # VGGT 3D static scene memory posterior pipeline
    episodic/              # learned MemWAM memory bank builder/storage/masking
  model/                   # end-to-end MemWAM neural architecture
    blocks.py              # attention, modulation and coupled flow blocks
    memwam.py              # top-level MemWAM model
    objectives.py          # prior, flow, planner, alignment and critic losses
    scene/                 # raw modality tokenizers and scene Transformer
    memory/                # static/episodic/prototype banks and memory reader
    generation/            # latent prior, multimodal planner and world/PDM critic
    simwam/                # zero-init memory adapters and SimWAM host interface
scripts/
  build/                   # clip index, route/3D/episodic memory builders, VAE targets
  train/                   # MemWAM world/prior and critic training
  eval/                    # MemWAM evaluation and official PDM scoring
  tools/                   # PDM cache warming and server environment setup
  sync_to_server.ps1       # push code and configs to the AMAX server
  sync_from_server.ps1     # pull code or results from the AMAX server
configs/
  memory/                  # route-memory, retrieval and static-3D memory presets
  memwam/                  # MemWAM model, training and evaluation presets
tests/                     # unit tests
data/                      # NAVSIM downloader (ops script)
third_party/               # SimWAM, VGGT and NAVSIM devkit sources
outputs/                   # local artifacts (git-ignored)
```

## Paths

All scripts resolve paths relative to the repository by default; experiments
can be pointed to server or local data through environment variables:

| Variable | Default | Purpose |
|:--|:--|:--|
| `NAVSIM_DATA_ROOT` | `/opt/data/private/navsim_workspace/dataset` | NAVSIM dataset root |
| `NAVSIM_METRIC_CACHE` | `<data parent>/metric_cache` | PDM metric cache |
| `SIMWAM_CACHE_ROOT` | `<data parent>/rfwm_cache` | SimWAM assets and checkpoints |
| `SIMWAM_CHECKPOINT` | `<cache>/simwam_ckpt/SimWAM.pt` | frozen SimWAM checkpoint |
| `SIMWAM_ASSETS` | `<cache>/simwam_assets` | model assets and text embeddings |
| `VGGT_ROOT` | `<repo>/third_party/VGGT` | VGGT source checkout |
| `VGGT_CHECKPOINT` | `<cache>/vggt_ckpt/model.pt` | frozen VGGT checkpoint |
| `EXPERIMENT_OUTPUTS_ROOT` | `<repo>/outputs` | indexes and experiment outputs |

## Memory construction

Memory construction is consolidated under `memwam/memory/`:

- `route/`: layered 2D route-memory construction and causal retrieval;
- `static3d/`: VGGT multi-view posterior static memory with surfel/visibility
  fusion and reliable static-memory composition;
- `episodic/`: learned MemWAM episodic memory bank construction. Scene keys are
  produced by `MemoryKeyEncoder`, future video/action values by
  `MemoryValueEncoder`, and banks store keys, values and token/log metadata for
  leakage masking. `storage.py` handles save/load, validation and query
  exclusion masks.

Dataset preparation commands:

```bash
python data/download_navsim.py --split trainval navtrain test navhard_two_stage maps \
  --source modelscope --cameras cam_f0 --extract-jobs 16 --keep-downloads
python scripts/build/build_clip_index.py --split trainval
# route-memory index
python scripts/build/build_memory.py --config configs/memory/build.yaml
# VGGT static-scene SSM memory
python scripts/build/build_static_memory.py --config configs/memory/build_3d.yaml
python -m memwam.memory.static3d.merge seed \
  --source-root outputs/memory/trainval_3d_ssm_unified \
  --out-root outputs/memory/trainval_3d_ssm_posterior
python -m memwam.memory.static3d.merge list-missing \
  --out-root outputs/memory/trainval_3d_ssm_posterior
python -m memwam.memory.static3d.merge merge \
  --out-root outputs/memory/trainval_3d_ssm_posterior
```

## MemWAM end-to-end architecture

The architecture separates memory construction from model inference:

- `SceneEncoder` tokenizes raw route BEV, dynamic agents, ego/context and
  frozen SimWAM visual features, then fuses them with a Transformer;
- `StaticMemoryEncoder` and `StaticMetaEncoder` encode static scene memory
  latents and reliability/variance/band metadata into independent tokens;
- `EpisodicMemoryBank` + `MemoryReader` retrieves top-k historical memory slots
  with learned similarity reliability gates, slot conflict reasoning and
  log/token leakage masks;
- `PrototypeMemory` stores trainable prototype/schema slots read by learned
  scene queries;
- `MemoryFusionTransformer` fuses scene, episodic, prototype, static and
  route/appearance source tokens with per-source gates into memory tokens;
- `MemoryConditionedLatentPrior` and `MemoryConditionedLatentFlow` predict
  video/action latent prior distributions and run coupled flow denoising;
- `MultimodalPlannerHead` decodes learned trajectory modes;
- `WorldPDMCritic` predicts PDM utility and safety-violation probabilities;
- `SimWAMMemoryBridge` injects memory tokens into frozen SimWAM DiT blocks with
  zero-initialized gated cross-attention adapters, while `SimWAMMemWAM` exposes
  memory-conditioned initial video/action latents at a configurable handoff
  time and keeps the baseline path intact when memory is absent.

Configs live in `configs/memwam/`:

- `train_memory.yaml`: memory encoder pretraining (scene/key/value encoders) and
  train-only episodic bank building;
- `train_world.yaml`: model/data paths, memory bank settings and training
  hyperparameters for the memory-conditioned prior/flow/planner stage;
- `train_critic.yaml`: world/PDM critic training on cached official PDM labels.

Default outputs are organized under `outputs/memwam_model/`:

```text
outputs/memwam_model/
  checkpoints/   # memory_encoder_best.pt, world_best.pt, critic_best.pt, *_last.pt
  memory_bank/   # memwam_bank.npz
  logs/          # train_memory_encoder.log, build_memory_bank.log, train_world.log, eval_world.log
  summaries/     # JSON summaries for encoder training, bank building, quality checks and eval
  eval/          # validation trace
```

The train-only episodic bank contains 19,762 entries built from 5% held-out-log
disjoint trainval records. Held-out validation retrieval reaches top-1 action
ADE 0.038 vs 0.249 random and video latent cosine 0.656 vs 0.476 random.

Training and evaluation commands:

```bash
python scripts/train/train_memwam_memory.py \
  --config configs/memwam/train_memory.yaml
python scripts/build/build_memwam_memory_bank.py \
  --config configs/memwam/train_memory.yaml
python scripts/train/train_memwam_world.py \
  --config configs/memwam/train_world.yaml
python scripts/eval/eval_memwam.py \
  --config configs/memwam/train_world.yaml
python scripts/train/train_memwam_critic.py \
  --config configs/memwam/train_critic.yaml
```

## Official PDMS scoring

```bash
python scripts/eval/score_official_pdm.py \
  --eval-dir outputs/evaluation/navtest_memwam --workers 10
python scripts/tools/warm_pdm_cache.py --help
python scripts/tools/warm_trainval_pdm_cache.py --help
```

## Server environment and sync

The AMAX server code root is `/opt/data/private/experiment`; the NAVSIM
environment is `/root/navsim_venvs/navsim_v1/bin/python`.

```powershell
powershell -File scripts/sync_to_server.ps1 -RemoteHost amax
powershell -File scripts/sync_from_server.ps1 -RemoteHost amax -What code
```

## Tests

```bash
python -m pytest tests -q
```

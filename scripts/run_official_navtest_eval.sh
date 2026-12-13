#!/usr/bin/env bash
# Official SimWAM navtest trajectory generation, wrapped for this server layout.
#
# This only sets paths/environment and calls
#   third_party/SimWAM/experiments/navsim/eval_navsim.py
# unchanged: official dataset (navtest scene filter, 4 history / 10 future frames,
# 384x672 front camera), official `data.train` action normalisation, action-only
# inference (auto -> action_only on navtest), 20 denoising steps, seed 0, and
# `dataset.denormalize_action` for the saved [8, 3] ego-frame poses.
#
# The split is processed in token chunks (filters/navtest_chunk*.yaml) so a crash
# costs one chunk instead of the whole run; the union of the chunk token lists is
# exactly the official navtest split (see scripts/score_official_pdm.py). With
# SKIP_DONE=1 the filters leave out tokens whose prediction already exists, so a
# restarted run resumes instead of recomputing.
#
# EVAL_IO_MODE=current_only loads only the current camera frame instead of the
# official nine-frame window. Action-only inference consumes `video[:, 0]` only,
# so the saved trajectories are bit-identical (checked on navtest scenes) while
# the dataset reads 1/9 of the images -- the shared filesystem is the bottleneck.
#
# Env overrides: OUT, CHUNKS, STEPS, CKPT, DATA, ASSETS, SIMWAM, SKIP_DONE,
# EVAL_IO_MODE.
set -euo pipefail

SIMWAM=${SIMWAM:-/opt/data/private/experiment/third_party/SimWAM}
DATA=${DATA:-/opt/data/private/navsim_workspace/dataset}
ASSETS=${ASSETS:-/opt/data/private/navsim_workspace/rfwm_cache/simwam_assets}
CKPT=${CKPT:-/opt/data/private/navsim_workspace/rfwm_cache/simwam_ckpt/SimWAM.pt}
PY=${PY:-/root/navsim_venvs/navsim_v1/bin/python}
REPO=${REPO:-/opt/data/private/experiment}
OUT=${OUT:-/opt/data/private/experiment/outputs/official_eval/navtest}
CHUNKS=${CHUNKS:-4}
STEPS=${STEPS:-20}
MAX=${MAX:-0}
SKIP_DONE=${SKIP_DONE:-0}
EVAL_IO_MODE=${EVAL_IO_MODE:-current_only}

# 255 visible cores make torch oversubscribe (a 1080p image resize took ~1.5 s);
# 8 threads bring the same preprocessing to ~20 ms without touching model maths.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}

export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export NUPLAN_MAPS_ROOT="$DATA/maps"
export NAVSIM_DEVKIT_ROOT="$SIMWAM/navsim"
export OPENSCENE_DATA_ROOT="$DATA"
export NAVSIM_LOG_PATH="$DATA/navsim_logs/test"
export NAVSIM_SENSOR_BLOBS_PATH="$DATA/sensor_blobs/test"
export NAVSIM_TEXT_EMBED_CACHE="$ASSETS/text_embeds/navsim"
export DIFFSYNTH_MODEL_BASE_PATH="$ASSETS"
export DIFFSYNTH_DOWNLOAD_SOURCE=modelscope
export HF_ENDPOINT=https://hf-mirror.com
export NAVSIM_SPLIT=navtest
export NAVSIM_EXP_ROOT="$OUT"
export PYTHONPATH="$SIMWAM/src:$SIMWAM/navsim"
export HYDRA_FULL_ERROR=1

mkdir -p "$OUT/pred_actions" "$OUT/logs"
cd "$SIMWAM"

# Token chunks: the union is exactly the official navtest split (SceneLoader over
# navtest.yaml intersected with the split's test_logs), split into contiguous
# token ranges so an interrupted chunk only costs that chunk.
if [[ ! -f "$OUT/filters/navtest_chunk0.yaml" ]]; then
  mkdir -p "$OUT/filters"
  PYTHONPATH="$REPO" "$PY" - "$OUT" "$CHUNKS" "$SIMWAM" "$DATA" "$REPO" <<'PY'
import os, sys, yaml


class QuotedDumper(yaml.SafeDumper):
    """Quote tokens: OmegaConf would otherwise read `02015675e4585611` as a float."""


QuotedDumper.add_representer(
    str,
    lambda dumper, data: dumper.represent_scalar("tag:yaml.org,2002:str", data, style="'"),
)

out, chunks, simwam, data, repo = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
sys.path.insert(0, repo)
from scripts.score_official_pdm import navtest_log_names, token_to_log

cfg = os.path.join(simwam, "navsim", "navsim", "planning", "script", "config")
scene_filter = os.path.join(cfg, "common", "train_test_split", "scene_filter", "navtest.yaml")
split_config = os.path.join(cfg, "training", "default_train_val_test_log_split.yaml")
os.environ.setdefault("NUPLAN_MAPS_ROOT", os.path.join(data, "maps"))
logs = navtest_log_names(split_config, "test_logs", scene_filter)
tokens = list(token_to_log(os.path.join(data, "navsim_logs", "test"), logs, scene_filter))
if os.environ.get("SKIP_DONE") == "1":
    tokens = [t for t in tokens if not os.path.exists(os.path.join(out, "pred_actions", t + ".npy"))]
print(f"tokens to run: {len(tokens)}")
size = (len(tokens) + chunks - 1) // chunks
for i in range(chunks):
    chunk = tokens[i * size : (i + 1) * size]
    with open(os.path.join(out, "filters", f"navtest_chunk{i}.yaml"), "w") as handle:
        yaml.dump(
            {
                "num_history_frames": 4,
                "num_future_frames": 10,
                "frame_interval": 1,
                "has_route": True,
                "max_scenes": None,
                "log_names": logs,
                "tokens": chunk,
            },
            handle,
            Dumper=QuotedDumper,
            sort_keys=False,
        )
    print(f"chunk {i}: {len(chunk)} tokens")
PY
fi

for ((i = 0; i < CHUNKS; i++)); do
  filter="$OUT/filters/navtest_chunk${i}.yaml"
  if [[ ! -f "$filter" ]]; then
    echo "missing chunk filter: $filter" >&2
    exit 2
  fi
  max_args=()
  if [[ "$MAX" != "0" ]]; then
    max_args=("EVALUATION.max_samples=$MAX")
  fi
  io_args=()
  if [[ "$EVAL_IO_MODE" == "current_only" ]]; then
    io_args=(data.train.video_frame_mode=current_only data.train.num_frames=1)
  fi
  echo "===== chunk $i / $CHUNKS : $filter ====="
  "$PY" -m torch.distributed.run --nproc_per_node 1 --master_port "$((27890 + i))" \
    experiments/navsim/eval_navsim.py \
    task=navsim_uncond_front_384x672_1e-4 \
    ckpt="$CKPT" \
    experiment_name="navtest_chunk$i" \
    model.skip_dit_load_from_pretrain=true \
    "${io_args[@]}" \
    EVALUATION.output_dir="$OUT/chunk$i" \
    EVALUATION.action_output_dir="$OUT/pred_actions" \
    EVALUATION.navsim_root="$DATA" \
    EVALUATION.split=navtest \
    EVALUATION.scene_filter="$filter" \
    EVALUATION.save_videos=false \
    EVALUATION.save_actions=true \
    EVALUATION.num_inference_steps="$STEPS" \
    EVALUATION.seed=0 \
    "${max_args[@]}"
done

#!/usr/bin/env bash
# Create the NAVSIM v1 experiment environment on a fresh Ubuntu container.
#
# Usage: bash scripts/tools/setup_server_env.sh
# The NAVSIM v1/v2 sources must exist under third_party/SimWAM/{navsim,navsim_v2}.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV_ROOT="${VENV_ROOT:-/root/navsim_venvs}"
VENV="${VENV_ROOT}/navsim_v1"
PYPI="${PYPI:-https://pypi.tuna.tsinghua.edu.cn/simple}"
NUPLAN_SRC="${NUPLAN_SRC:-/opt/data/private/navsim_workspace/third_party_src/nuplan-devkit-v1.2}"

mkdir -p "${VENV_ROOT}"
python3 -m pip install --break-system-packages -q -i "${PYPI}" virtualenv

if [[ ! -x "${VENV}/bin/python" ]]; then
  python3 -m virtualenv -q -p python3 "${VENV}"
fi
"${VENV}/bin/pip" install -q --upgrade pip -i "${PYPI}"
"${VENV}/bin/pip" install -q \
  torch==2.7.1 torchvision==0.22.1 \
  transformers==4.49.0 diffusers==0.34.0 accelerate==1.12.0 timm==1.0.27 \
  safetensors==0.5.3 einops==0.8.1 kornia==0.8.2 \
  "numpy==1.26.4" \
  pandas pyquaternion Pillow tqdm pyyaml omegaconf scipy matplotlib \
  scikit-learn positional-encodings shapely pyproj geopandas pyogrio rasterio \
  "SQLAlchemy==1.4.27" pyarrow ujson psutil retry rtree pytest opencv-python-headless \
  aioboto3 requests aiohttp boto3 nest_asyncio bokeh aiofiles modelscope \
  -i "${PYPI}"

if [[ -d "${NUPLAN_SRC}" ]]; then
  "${VENV}/bin/pip" install -q --no-deps "${NUPLAN_SRC}" -i "${PYPI}"
else
  echo "nuplan source not found: ${NUPLAN_SRC}" >&2
  echo "download nuplan-devkit-v1.2 and point NUPLAN_SRC at it" >&2
fi

"${VENV}/bin/pip" install -q --no-build-isolation -e "${REPO_ROOT}" -i "${PYPI}"

"${VENV}/bin/python" - <<'PY'
import torch

print("torch", torch.__version__, "cuda", torch.cuda.is_available())
PY

echo "environment ready: ${VENV}"
echo "run tests with: cd ${REPO_ROOT} && ${VENV}/bin/python -m pytest tests -q"

#!/usr/bin/env bash
# Keep vLLM and the trainer in separate Python environments.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH VIRTUAL_ENV
case "${1:-}" in
  train|serve) envdir="$PWD/.venv-$1" ;;
  *) echo "Usage: bash setup.sh train|serve" >&2; exit 2 ;;
esac
if [[ $(uname -sm) != "Linux x86_64" ]]; then
  echo "This setup targets a Linux x86_64 GPU node." >&2
  exit 1
fi
if [[ ! -x "$envdir/bin/python" ]]; then uv venv --seed --python 3.12 "$envdir"; fi
# shellcheck source=/dev/null
source "$envdir/bin/activate"
if [[ $1 == serve ]]; then
  # Public CUDA wheel at the commit that added Beam LoRA support.
  commit=109f1c4a51376e52010be115bb3744d4037f448d
  wheel=vllm-0.35.0rc1.dev13%2Bg109f1c4a5-cp38-abi3-manylinux_2_28_x86_64.whl
  uv pip install "https://wheels.vllm.ai/$commit/$wheel" transformers==5.20.2
  python -c 'import vllm, transformers; print("vLLM", vllm.__version__, "Transformers", transformers.__version__)'
  exit
fi

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
export NVTE_FRAMEWORK=pytorch NVTE_CUDA_ARCHS=90 MAX_JOBS="${MAX_JOBS:-16}"
# AutoModel uses uv sources for its Megatron FSDP dependency.
commit=00ef2d9e32498cf0369a89f8dd2f9d1ef6a47568
src="$PWD/.dependencies/Automodel-$commit"
if [[ ! -d "$src/.git" ]]; then git init -q "$src"; fi
if [[ $(git -C "$src" rev-parse --verify HEAD 2>/dev/null || true) != "$commit" ]]; then
  git -C "$src" fetch --depth=1 https://github.com/NVIDIA-NeMo/Automodel.git "$commit"
  git -C "$src" checkout --detach "$commit"
fi
uv pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu130
uv pip install setuptools wheel ninja pybind11 packaging
# A plain CUDA devel image has no system cuDNN. Use PyTorch's headers
# and libraries for both the Transformer Engine build and training.
source train_env.sh
nccl=$(python -c 'import nvidia.nccl; print(list(nvidia.nccl.__path__)[0] + "/include")')
test -f "$nccl/nccl.h"
if [[ ! -f ${CUDNN_HOME:-}/include/cudnn.h ]]; then
  echo "Missing cudnn.h in the PyTorch environment. Check the CUDA 13 wheel installation." >&2
  exit 1
fi
export CPATH="$nccl:$CUDNN_HOME/include${CPATH:+:$CPATH}"
uv pip install --no-build-isolation 'transformer-engine[pytorch]==2.18'
# This AutoModel version pins an older Transformers without the Beam config.
uv pip install -e "$src" --override requirements.txt -r requirements.txt
source train_env.sh
python - <<'PY'
import torch, transformers, transformer_engine.pytorch
import nemo_automodel.components._peft.lora_experts_nvfp4
import transformers.models.beam
print("NVFP4 expert LoRA available", torch.__version__, transformers.__version__)
PY

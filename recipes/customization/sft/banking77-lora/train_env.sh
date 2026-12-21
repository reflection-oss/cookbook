#!/usr/bin/env bash
# Source from the recipe directory. Use the venv's CUDA libraries when the
# host also provides copies of NCCL and cuDNN.
unset PYTHONPATH
# shellcheck source=/dev/null
source .venv-train/bin/activate
for lib in "$VIRTUAL_ENV"/lib/python*/site-packages/nvidia/*/lib; do
  if [[ -d $lib ]]; then export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
done
for cudnn in "$VIRTUAL_ENV"/lib/python*/site-packages/nvidia/cudnn; do
  if [[ -d $cudnn/lib ]]; then export CUDNN_HOME="$cudnn"; fi
done

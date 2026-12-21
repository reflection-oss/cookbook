#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source train_env.sh
model="${MODEL_DIR:-models/beam-nvfp4}"
revision=bf06a4cef0664104f4dec6b2dd6777c5ff8be2d8
hf download reflection/Beam-1.0-501B-A23B-NVFP4 --revision "$revision" --local-dir "$model"
python banking77.py

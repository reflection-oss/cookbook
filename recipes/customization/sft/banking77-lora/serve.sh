#!/usr/bin/env bash
# Run in a fresh shell after training exits. Base and adapter share one server.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH
# shellcheck source=/dev/null
source .venv-serve/bin/activate
model="${MODEL_DIR:-models/beam-nvfp4}"
adapter="${RUN_DIR:-outputs}/adapter"
for path in "$model/hf_quant_config.json" "$adapter"/adapter_{model.safetensors,config.json}; do
  [[ -s $path ]] || { echo "Missing $path. Check the model and convert_adapter.py output." >&2; exit 1; }
done
export HF_HUB_OFFLINE=1 VLLM_ENGINE_READY_TIMEOUT_S=3600
exec vllm serve "$model" --served-model-name beam \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --enable-lora --max-lora-rank 16 --max-loras 1 --max-cpu-loras 1 \
  --lora-modules "banking77=$(realpath "$adapter")" \
  --max-model-len 65536 --gpu-memory-utilization 0.95 \
  --max-num-seqs 32 --max-num-batched-tokens 2048 \
  --enable-auto-tool-choice --tool-call-parser beam --reasoning-parser beam \
  --host 127.0.0.1 --port 8000

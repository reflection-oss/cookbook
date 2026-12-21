#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source train_env.sh
run="${RUN_DIR:-outputs}"
model="${MODEL_DIR:-models/beam-nvfp4}"
data="$run/data"
case "${1:-}" in
  "") out="$run/checkpoints"; set -- ;;
  --smoke)
    out="$run/smoke-checkpoints"
    set -- --step_scheduler.max_steps 2 --step_scheduler.ckpt_every_steps 2 --lr_scheduler.lr_warmup_steps 1 ;;
  *) echo "Usage: bash train.sh [--smoke]" >&2; exit 2 ;;
esac
for path in "$model/hf_quant_config.json" "$data"/{manifest.json,train.jsonl,val.jsonl,chat_template_minimal.jinja}; do
  [[ -s "$path" ]] || { echo "Missing $path. Run download.sh and prepare.py first." >&2; exit 1; }
done
# A second invocation must never resume an unrelated checkpoint.
mkdir "$out" || { echo "Choose a fresh RUN_DIR and run prepare.py there." >&2; exit 1; }
export HF_HUB_OFFLINE=1 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH="$PWD"
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m nemo_automodel.cli.app "$PWD/config.yaml" \
  --model.pretrained_model_name_or_path "$(realpath "$model")" \
  --dataset.tokenizer.pretrained_model_name_or_path "$(realpath "$model")" \
  --validation_dataset.tokenizer.pretrained_model_name_or_path "$(realpath "$model")" \
  --dataset.path_or_dataset_id "$(realpath "$data/train.jsonl")" \
  --validation_dataset.path_or_dataset_id "$(realpath "$data/val.jsonl")" \
  --dataset.chat_template "$(realpath "$data/chat_template_minimal.jinja")" \
  --validation_dataset.chat_template "$(realpath "$data/chat_template_minimal.jinja")" \
  --checkpoint.checkpoint_dir "$(realpath "$out")" "$@" 2>&1 | tee "$out.log"
if [[ $out == "$run/smoke-checkpoints" ]]; then
  find "$out" -name adapter_model.safetensors -size +0c | grep .
else
  test -s "$out/epoch_1_step_143/model/adapter_model.safetensors"
fi
echo "Adapter saved under $out"

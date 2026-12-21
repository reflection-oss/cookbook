"""Convert an AutoModel Beam LoRA adapter from its fused-expert layout to the per-expert layout vLLM loads.

AutoModel saves expert LoRA in PEFT's ParamWrapper layout: one lora_A / lora_B pair per layer covering all 256
experts (`mlp.experts.lora_A.weight`, `mlp.experts.base_layer.lora_A.weight`, ...). vLLM's LoRA loader wants one pair
per expert and projection (`mlp.experts.<e>.{gate,up,down}_proj.lora_{A,B}.weight`). This converts offline on the
CPU with AutoModel's own Beam state-dict adapter (fused -> native grouped -> per expert), so the tensor math is the
trainer's. Attention and dense-MLP tensors pass through unchanged. Run it with the automodel env's python.

  python convert_adapter.py  # after train.sh, using the same RUN_DIR and MODEL_DIR
"""

import json
import os
import tempfile
from pathlib import Path

import torch
from nemo_automodel.components.models.beam.model import beam_moe_config
from nemo_automodel.components.models.beam.state_dict_adapter import BeamStateDictAdapter
from nemo_automodel.components.models.common import BackendConfig
from safetensors.torch import load_file, save_file
from transformers import AutoConfig

LORA_EXPERT_SUFFIXES = ("lora_gate_and_up_A", "lora_gate_and_up_B", "lora_down_A", "lora_down_B")

run = Path(os.environ.get("RUN_DIR", "outputs"))
base = Path(os.environ.get("MODEL_DIR", "models/beam-nvfp4"))
src = run / "checkpoints/epoch_1_step_143/model"
dst = run / "adapter"
if dst.exists():
    raise SystemExit(f"{dst} exists. Select a fresh RUN_DIR for a new run.")
if not (src / "adapter_model.safetensors").is_file():
    raise SystemExit(f"Missing final adapter in {src}. Complete both epochs first.")

config = AutoConfig.from_pretrained(base)
moe_config = beam_moe_config(config, torch.bfloat16, None)
adapter = BeamStateDictAdapter(config, moe_config, BackendConfig(), dtype=torch.bfloat16)
# peft flipped the fused layout in 0.19.1; AutoModel stamps which one it wrote and checks the stamp against the shapes.
adapter._paramwrapper_layout_hint = json.loads((src / "automodel_peft_config.json").read_text())[
    "paramwrapper_layout"
]

fused = load_file(src / "adapter_model.safetensors")
native = adapter._convert_paramwrapper_to_native(dict(fused))
per_expert = {}
for key, tensor in native.items():
    if key.rsplit(".", 1)[-1] in LORA_EXPERT_SUFFIXES:
        pieces = adapter._convert_lora_expert_to_hf(
            key, tensor, moe_config.n_routed_experts, moe_config.moe_inter_dim, adapter._expert_path_segment
        )
        per_expert.update((k, t.contiguous()) for k, t in pieces)
    else:
        per_expert[key] = tensor.contiguous()

# Round trip: regrouping the per-expert tensors with AutoModel's loader path must give back the native tensors exactly.
regrouped = adapter._recombine_lora_expert_keys(dict(per_expert))
mismatched = [k for k, t in native.items() if k not in regrouped or not torch.equal(regrouped[k], t)]
if set(regrouped) != set(native) or mismatched:
    raise SystemExit(
        f"round trip failed: {len(set(regrouped) ^ set(native))} keys differ, {len(mismatched)} tensors differ"
    )

hf_config = json.loads((src / "adapter_config.json").read_text())
hf_config.pop("target_parameters", None)
hf_config["target_modules"] = sorted(
    {k.removeprefix("base_model.model.").rsplit(".lora_", 1)[0] for k in per_expert}
)
with tempfile.TemporaryDirectory(dir=run) as tmp:
    path = Path(tmp) / "adapter"
    path.mkdir()
    (path / "adapter_config.json").write_text(json.dumps(hf_config, indent=2, sort_keys=True))
    save_file(per_expert, path / "adapter_model.safetensors", metadata={"format": "pt"})
    path.rename(dst)

expert_keys = sum(".mlp.experts." in k for k in per_expert)
print(f"source        {src}")
print(
    f"layout        {adapter._paramwrapper_layout_hint}, rank {hf_config['r']}, alpha {hf_config['lora_alpha']}"
)
print(f"tensors       {len(fused)} fused -> {len(per_expert)} per expert ({expert_keys} expert tensors)")
print(f"modules       {len(hf_config['target_modules'])}")
print(f"dtypes        {sorted({str(t.dtype) for t in per_expert.values()})}")
print("round trip    exact")

"""Check the model files and a small FP32 adapter update on one GPU.

Run python nvfp4_check.py MODEL_DIR before allocating the full node.
The BF16 reference is a tiny block constructed in memory.
"""

import json
import sys
from pathlib import Path

import torch
from nemo_automodel.components._peft.lora_experts import GroupedExpertsLoRA
from nemo_automodel.components._peft.lora_experts_nvfp4 import GroupedExpertsLoRANVFP4
from nemo_automodel.components.moe.config import MoEConfig
from nemo_automodel.components.moe.layers import GroupedExperts
from nemo_automodel.components.moe.quantized_experts import validate_nvfp4_checkpoint_config
from nemo_automodel.components.quantization.nvfp4 import dequantize_nvfp4, quantize_nvfp4

BASES = ("gate_and_up_projs", "down_projs")
ADAPTERS = ("lora_gate_and_up_A", "lora_gate_and_up_B", "lora_down_A", "lora_down_B")
nvfp4_dir = Path(sys.argv[1])
device = torch.device("cuda")


def rel(a, b):
    """Relative RMS difference of a from b."""
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


# ---- 1. the checkpoint -------------------------------------------------------------------------
validate_nvfp4_checkpoint_config(str(nvfp4_dir))
index = json.loads((nvfp4_dir / "model.safetensors.index.json").read_text())["weight_map"]
codes = [k for k in index if ".mlp.experts." in k and k.endswith("_proj.weight")]
print(
    f"checkpoint ok: {len(codes)} packed expert projections in {len(set(index.values()))} files ({nvfp4_dir})"
)

# ---- 2. FP32 LoRA on packed experts vs on BF16 experts -----------------------------------------
config = MoEConfig(
    n_routed_experts=8,
    n_shared_experts=0,
    n_activated_experts=2,
    n_expert_groups=1,
    n_limited_groups=1,
    train_gate=True,
    gate_bias_update_factor=0.0,
    aux_loss_coeff=0.0,
    score_func="softmax",
    route_scale=1.0,
    dim=256,
    inter_dim=512,
    moe_inter_dim=256,
    norm_topk_prob=False,
    expert_activation="swiglu",
    dtype=torch.bfloat16,
)
torch.manual_seed(0)
experts = GroupedExperts(config).to(device)
experts.use_torch_mm = True  # backend.experts: torch_mm, the only backend with a packed variant
with torch.no_grad():
    experts.init_weights(buffer_device=device)
    for name in BASES:  # round the weights to NVFP4 first, so both modules hold the same values
        weight = getattr(experts, name)
        packed = quantize_nvfp4(weight.data.transpose(-2, -1).contiguous())
        weight.data.copy_(dequantize_nvfp4(*packed, weight.dtype).transpose(-2, -1))

reference = GroupedExpertsLoRA(experts, lora_dim=16, alpha=32, lora_dtype=torch.float32).to(device)
packed_lora = GroupedExpertsLoRANVFP4(experts, lora_dim=16, alpha=32, lora_dtype=torch.float32).to(device)
with torch.no_grad():
    for name in ADAPTERS:  # B starts at zero; give every adapter tensor a value so each gets a gradient
        getattr(reference, name).normal_(std=0.02)
        getattr(packed_lora, name).copy_(getattr(reference, name))

trainable = {n: p.dtype for n, p in packed_lora.named_parameters() if p.requires_grad}
problems = []
if set(trainable) != set(ADAPTERS) or set(trainable.values()) != {torch.float32}:
    problems.append(f"trainable parameters should be the four FP32 adapter tensors, found {trainable}")
if packed_lora.gate_and_up_projs_nvfp4.dtype != torch.uint8 or hasattr(packed_lora, "gate_and_up_projs"):
    problems.append("the frozen expert weights are not packed")

tokens = 256
x = torch.randn(tokens, config.dim, dtype=torch.bfloat16, device=device)
indices = torch.stack([torch.randperm(8, device=device)[:2] for _ in range(tokens)])
weights = torch.rand(tokens, 2, dtype=torch.bfloat16, device=device)
weights = weights / weights.sum(dim=-1, keepdim=True)
mask = torch.ones(tokens, dtype=torch.bool, device=device)

outputs = {}
for label, module in (("bf16", reference), ("nvfp4", packed_lora)):
    outputs[label] = module(x, mask, weights, indices)
    outputs[label].float().pow(2).sum().backward()
diffs = {"output": rel(outputs["nvfp4"], outputs["bf16"])}
for name in ADAPTERS:
    grad, ref_grad = getattr(packed_lora, name).grad, getattr(reference, name).grad
    if grad is None or not torch.isfinite(grad).all() or not grad.abs().sum() > 0:
        problems.append(f"{name}: no finite, non-zero gradient through the packed experts")
        continue
    diffs[name + ".grad"] = rel(grad, ref_grad)
print("packed vs BF16 experts, relative difference: " + ", ".join(f"{k} {v:.1e}" for k, v in diffs.items()))
problems += [f"{k} differs from the BF16 module by {v:.1e}" for k, v in diffs.items() if not v < 1e-3]

before = {n: getattr(packed_lora, n).detach().clone() for n in ADAPTERS}
torch.optim.AdamW(trainable_params := [getattr(packed_lora, n) for n in ADAPTERS], lr=1e-4).step()
if any(torch.equal(before[n], getattr(packed_lora, n)) for n in ADAPTERS):
    problems.append("an AdamW step left an adapter tensor unchanged")
if any(p.dtype != torch.float32 for p in trainable_params):
    problems.append("the adapter left FP32 after an optimizer step")
if problems:
    sys.exit("NVFP4 expert LoRA check failed:\n" + "\n".join(problems))
print("FP32 rank-16 LoRA on packed NVFP4 experts: forward, backward and an AdamW step ok")

"""AutoModel's standard SFT recipe with two additions for the Banking77 run (config.yaml: recipe: banking_recipe.Recipe).

- A validation pass before the first step, logged to validation.jsonl as step -1, so the loss curve starts at the
  base model. AutoModel itself validates only after every val_every_steps steps. LoRA's B matrices start at zero, so
  this is base Beam's loss.
- setup() fails if `peft.lora_dtype: float32` was asked for but any trainable parameter has another dtype. In BF16,
  small adapter updates round away, and an adapter cast to BF16 would train without any error.
"""

import collections

import torch.distributed as dist
from nemo_automodel.recipes.llm.train_ft import TrainFinetuneRecipeForNextTokenPrediction


class Recipe(TrainFinetuneRecipeForNextTokenPrediction):
    def setup(self):
        super().setup()
        by_dtype = collections.Counter()
        for _, p in self.model_parts[0].named_parameters():
            if p.requires_grad:
                by_dtype[str(p.dtype)] += p.numel()
        if dist.get_rank() == 0:
            print(f"[banking77] trainable parameters by dtype: {dict(by_dtype)}", flush=True)
        want = str(self.cfg.get("peft", {}).get("lora_dtype", None) or "")
        if want in ("float32", "fp32", "torch.float32") and set(by_dtype) != {"torch.float32"}:
            raise RuntimeError(
                f"peft.lora_dtype={want} requested but trainable parameters are {dict(by_dtype)}"
            )

    def run_train_validation_loop(self):
        if self.step_scheduler.step == 0 and self.step_scheduler.epoch == 0:
            for name, loader in self.val_dataloaders.items():
                sample = self._run_validation_epoch(loader)
                sample.step = -1
                if dist.get_rank() == 0:
                    print(
                        f"[banking77] before training: {name} val_loss {sample.metrics['val_loss']:.4f}",
                        flush=True,
                    )
                self.log_val_metrics(name, sample, self.metric_logger_valid[name])
        super().run_train_validation_loop()

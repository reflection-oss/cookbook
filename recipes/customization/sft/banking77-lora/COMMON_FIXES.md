# Common fixes for Banking77 LoRA

| Symptom | What to check |
| --- | --- |
| `nvcc` is missing or Transformer Engine fails to build | Use a CUDA 13 development installation, set `CUDA_HOME` and rerun `bash setup.sh train`. The build needs the NCCL headers from the same environment as PyTorch. Lower `MAX_JOBS` if compilation exhausts host RAM. |
| `fatal error: cudnn.h: No such file or directory` | The plain CUDA development image omits cuDNN. After PyTorch installs, `setup.sh train` sources `train_env.sh` and adds `$CUDNN_HOME/include` to `CPATH` before compiling Transformer Engine. Check that `.venv-train/lib/python3.12/site-packages/nvidia/cudnn/include/cudnn.h` exists and rerun `bash setup.sh train`. |
| `undefined symbol: ncclCommResume` or `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED` | Start a clean shell and run `source train_env.sh` before Python. It points Transformer Engine at the environment's cuDNN and sets the CUDA library search path. Start vLLM in a separate shell. |
| Transformers doesn't recognize `beam` | Check `python -c 'import transformers; print(transformers.__version__)'`. The training setup overrides AutoModel's older pin with 5.20.2. |
| Template or pack-count check fails | Check the model revision, tokenizer, CSV hashes and Transformers version. The expected counts assume a 2,048-token pack size and a seed-0 split by label. Regenerate under a fresh `RUN_DIR` if you changed any inputs. |
| The one-GPU check rejects the checkpoint | Point `MODEL_DIR` at the experts-only NVFP4 export. It needs the quantization metadata and the complete set of model shards. |
| The trainer reports non-FP32 trainable parameters | Check `peft.lora_dtype` and the AutoModel revision. Keep `expert_weight_format: nvfp4`, `experts: torch_mm` and `ep_size: 8` for eight ranks. Small adapter updates can round away in BF16. |
| Training stops before saving the final adapter | Check available disk space. The checkpoint includes optimizer state. The two-step smoke run writes to its own directory and cannot supply the final epoch adapter. |
| The converted adapter fails its round trip | Check AutoModel's revision and the source adapter's `automodel_peft_config.json`. Conversion uses that file to determine the fused tensor layout. |
| vLLM reports `the provided PTX was compiled with an unsupported toolchain` during NVFP4 loading | On driver 580.126.20, follow the [CUDA compatibility steps](README.md#1-check-the-recipe-and-install-the-environments) for the public vLLM wheel. Start the server with the compatibility directory first on `LD_LIBRARY_PATH` as shown in step 4. Reuse the converted adapter. |
| Most answers are empty or unmatched | Confirm `/v1/models` lists `banking77`. Use the pinned server and send `enable_thinking=false` inside `chat_template_kwargs` for adapter requests. Try `--limit 128` before scoring the full set. |
| The evaluation directory already exists | Pass `--out outputs/eval/retry` for a fresh evaluation. Use `python3 compare.py --adapter outputs/eval/retry` to compare a full retry against the original base. An interrupted run has a partial predictions file. The scorer rejects incomplete sets. |
| A hosted request returns HTTP 429 | Reduce `--rpm`, check your quota and use a fresh output folder. A new evaluation sends every request again. |

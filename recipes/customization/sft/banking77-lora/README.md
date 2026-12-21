# Turn Beam into an intent classifier on one H200 node

Fine-tuning Beam with LoRA on 9,000 support messages from PolyAI’s public [Banking77 dataset](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) raised intent classification accuracy from **81.1% to 92.8%** and cut average output from **113 to 14 tokens**. Training took **67 minutes on eight H200s**.

When a customer asks how to track a card, both `card_arrival` and `card_delivery_estimate` sound plausible. The prompt gives Beam the list of allowed labels. Labeled examples teach it which one to choose.

![For “How do I track my card?” Beam chose card_delivery_estimate in 173 output tokens. The adapter chose the correct label, card_arrival, in 13.](assets/before-after.svg)

## What you'll build

You'll train a rank-16 adapter for [Beam 1.0](https://huggingface.co/reflection/Beam-1.0-501B-A23B-NVFP4) and load it alongside the base model on one vLLM server. Your application selects `beam` for general chat or `banking77` for a classification request. You can use the same node for training and serving in sequence.

![NeMo AutoModel trains the adapter, a CPU conversion splits the expert tensors, and vLLM exposes both model names on eight GPUs.](assets/classification-path.svg)

## What you'll learn

- **Fit the model on one node.** Keep Beam's frozen routed experts packed in NVFP4. H200 lacks native FP4 arithmetic. NeMo AutoModel unpacks weights for each matrix multiplication, and vLLM serves all 49 routed-expert layers with Marlin and BF16 activations. Only the adapter parameters receive updates, in FP32.
- **Train for a short answer.** Use the same prompt for training and inference. Compute loss only on the assistant turn, which contains an empty reasoning channel followed by the intent name.
- **Check the decisions that change.** Compare predictions on each test message. A higher overall score can hide a drop on individual intents.

## What you need

| Component | Tested configuration |
| --- | --- |
| Hardware | One Linux x86-64 node with 8 × H200 141 GB. Allow 256 GiB of host RAM and about 550 GB of free disk for the model, environments, optimizer state and adapters. |
| System | Bash, Git, [uv](https://docs.astral.sh/uv/), CUDA 13 development toolkit with `nvcc`, compatible NVIDIA driver and C++ compiler. On driver 580.126.20, follow the CUDA compatibility instructions below for serving. |
| Model | [Beam-1.0-501B-A23B-NVFP4 at bf06a4c](https://huggingface.co/reflection/Beam-1.0-501B-A23B-NVFP4/tree/bf06a4cef0664104f4dec6b2dd6777c5ff8be2d8), about 294 GB. The BF16 checkpoint is unnecessary. |
| Training | Python 3.12, [NeMo AutoModel at 00ef2d9](https://github.com/NVIDIA-NeMo/Automodel/commit/00ef2d9e32498cf0369a89f8dd2f9d1ef6a47568), PyTorch 2.14.0, Transformer Engine 2.18 and Transformers 5.20.2 |
| Serving | Separate Python 3.12 environment with [vLLM at 109f1c4](https://github.com/vllm-project/vllm/commit/109f1c4a51376e52010be115bb3744d4037f448d) and Beam's tool and reasoning parsers |

The disk allowance is an estimate. Keep the final training checkpoint until you finish evaluation so you can restart serving independently.

<details>
<summary>Recreate the tested system environment</summary>

We used the public NVIDIA image `nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:0eee3094c71518ad31d011a594ae6ed6de72959ee07e318cb31cffe71690e90c` with host driver 580.126.20 and uv 0.11.8. In that image, run the following as root before installing the recipe. Skip this step if the prerequisites are already available.

```bash
apt-get update
apt-get install -y --no-install-recommends git ca-certificates curl build-essential python3
curl -fsSL --retry 3 https://github.com/astral-sh/uv/releases/download/0.11.8/uv-x86_64-unknown-linux-gnu.tar.gz \
  | tar -xz --strip-components=1 -C /usr/local/bin uv-x86_64-unknown-linux-gnu/uv
export UV_PYTHON_PREFERENCE=only-managed
```

Keep the recipe, model and outputs on persistent storage. Expose all eight GPUs to the container for training and serving.

</details>

## Run it

### 1. Check the recipe and install the environments

Run all commands from this folder. Use Python 3.12. The first check uses synthetic messages and mocked replies, so you can run it without a GPU, network access or model files.

```bash
python3 smoke_test.py
```

```text
ok: deterministic split, shared prompt and answer-only loss
ok: request settings, label matching, saved answers and paired scores
```

On the GPU node, install the two environments and download the pinned checkpoint and CSVs. The [setup script](setup.sh) builds Transformer Engine against the training environment's NCCL and cuDNN headers, installs the versions in [requirements.txt](requirements.txt) and uses a public vLLM wheel for serving.

The defaults are `models/beam-nvfp4` for the checkpoint and `outputs` for this run. To change them, export absolute paths as `MODEL_DIR` and `RUN_DIR` **before** downloading and use them in every terminal. Allow internet access for setup, downloads and the first server start, when FlashInfer may fetch and compile kernels. Local evaluation sends requests to `127.0.0.1` and needs no API key.

```bash
bash setup.sh train
bash setup.sh serve
bash download.sh
source train_env.sh
python smoke_test.py --tokenizer
```

```text
Banking77@57ec275: 10003 train, 3080 test, 77 intents
ok: train 9000 rows, 4552894 tokens
ok: val 1003 rows, 507650 tokens
```

**CUDA compatibility for serving on driver 580.126.20.** Training worked with the CUDA 13.0 development image alone. The public vLLM wheel hit an unsupported PTX error when preparing the NVFP4 weights. On this driver, download NVIDIA's forward compatibility libraries from the image's configured Ubuntu repository while you still have network access. Extract them under the recipe directory. This leaves the host driver and training environment unchanged.

```bash
mkdir -p .dependencies
(
  set -e
  cd .dependencies
  apt-get download cuda-compat-13-5=620.70.10-1ubuntu1
  dpkg-deb --extract cuda-compat-13-5_620.70.10-1ubuntu1_amd64.deb compat
  test -f compat/usr/local/cuda-13.5/compat/libcuda.so.1
)
```

### 2. Prepare the data

```bash
python prepare.py
python nvfp4_check.py "${MODEL_DIR:-models/beam-nvfp4}"
```

PolyAI publishes [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The dataset and example messages in this guide come from Casanueva et al. (2020), [*Efficient Intent Detection with Dual Sentence Encoders*](https://arxiv.org/abs/2003.04807).

The recipe downloads the CSVs directly from PolyAI. [prepare.py](prepare.py) splits the training data by intent, reserving 10% for validation with seed 0, and formats both splits as conversations. The 3,080 test messages stay unchanged, with 40 examples for each of the 77 intents.

The system prompt lists the intents in sorted order. The user turn contains the customer message. The assistant turn contains the label. Before training, the script checks the first 50 rows of each split against the serving prompt and verifies the answer-only loss mask. Look for 9,000 training rows in 2,303 packs and 1,003 validation rows in 260 packs in `outputs/data/manifest.json`.

The one-GPU check validates the checkpoint and runs forward, backward and one optimizer step on a small expert block. It compares the packed weights with the same values unpacked to BF16.

### 3. Train the adapter

```bash
bash train.sh --smoke
```

The two-step smoke test uses all eight GPUs and saves under `outputs/smoke-checkpoints`. It took about ten minutes, and validation loss fell from 3.4842 to 1.3058. Check that the trainer reports `{'torch.float32': 3638640640}` for trainable parameters and prints `Adapter saved` before starting the full run.

The full run starts from the base checkpoint and saves under `outputs/checkpoints`. Allow about 44 GB per checkpoint, including 15 GB for the adapter and 29 GB for optimizer state. You get one checkpoint from the smoke test and one per full epoch. Follow `outputs/checkpoints.log` for live progress. The trainer buffers entries in `training.jsonl` and `validation.jsonl` until it flushes them.

```bash
bash train.sh
```

[config.yaml](config.yaml) uses FSDP2 with expert parallelism across all eight GPUs. LoRA targets the attention and dense projections and the routed experts, with rank 16, alpha 32 and 3.64B trainable parameters. The trainer packs sequences to 2,048 tokens and processes 32 packs per update. Two epochs give 144 updates at a peak learning rate of `1e-4`.

Validation loss fell from 3.4842 before training to 0.0178 after one epoch and 0.0154 after two. The distributed validation loader drops four incomplete-batch packs, so this loss covers 990 of the 1,003 validation messages. The final evaluation scores every test message.

### 4. Convert and serve

```bash
python convert_adapter.py
```

AutoModel saves fused expert tensors. [convert_adapter.py](convert_adapter.py) reads `outputs/checkpoints/epoch_1_step_143/model`, splits the tensors by expert for vLLM and verifies that combining them again recovers the original tensors exactly. The converted adapter occupies about 18.7 GB in `outputs/adapter`. Check for `round trip    exact`.

After training and conversion finish, start the server in a **fresh shell** to keep the training environment's CUDA libraries out of vLLM. The commands below use the CUDA compatibility libraries only for serving if you extracted them in step 1.

```bash
compat="$PWD/.dependencies/compat/usr/local/cuda-13.5/compat"
if [[ -f "$compat/libcuda.so.1" ]]; then
  LD_LIBRARY_PATH="$compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" bash serve.sh
else
  bash serve.sh
fi
```

Leave the server running. In another terminal, check that both names are registered and try a test message.

```bash
curl -fsS http://127.0.0.1:8000/v1/models
python3 evaluate.py --model banking77 --message "Why am I being charged when I withdraw cash?"
```

```text
cash_withdrawal_charge
```

**Turn thinking off for the adapter.** The pinned vLLM chat grammar expects reasoning text by default. It can reject the token that closes an empty reasoning channel. [evaluate.py](evaluate.py) sends `chat_template_kwargs={"enable_thinking": false}` for `banking77` and leaves the base model's thinking setting unchanged. Keep this distinction in your own client.

### 5. Evaluate before and after

```bash
python3 evaluate.py --model banking77 --limit 128
python3 evaluate.py --model beam
python3 evaluate.py --model banking77
python3 compare.py
```

The first command checks a subset and writes to its own folder. The next two send one chat request per test message with the same prompt, minimal effort, temperature 0.7 and `top_p` 0.99. The evaluator normalizes case, spaces, quotes and surrounding punctuation. If the answer still doesn't match a label, it accepts a single unambiguous intent name in the text. Unmatched answers count as errors.

Each run writes `asked.json`, `predictions.jsonl` and `report.json` under `outputs/eval/`. [compare.py](compare.py) checks every index, message and reference label against the pinned test set before pairing answers. Stop the server with Ctrl+C when you're done.

## Results

We scored the same 3,080 test messages twice on one NVFP4 server, first with base Beam and then with the adapter. Sampling can change individual answers.

| Model | Correct / 3,080 | Accuracy | Unmatched | Mean output tokens |
| --- | ---: | ---: | ---: | ---: |
| Base Beam | 2,498 | 81.10% | 3 | 113.2 |
| Beam with Banking77 LoRA | 2,858 | **92.79%** | 1 | **14.0** |

The adapter corrected **416** answers and missed **56** that Beam had right. That gave **360 more correct classifications**, a gain of **11.69 percentage points**. Mean output length fell **87.6%**.

Training took 66 minutes 50 seconds including model loading, validation and checkpointing, with a peak of 47.02 GiB per GPU. Allow extra time for setup, downloads and conversion. Our server took about eight minutes to start. The adapter got 114 of 128 messages right on the initial check, and scoring the full test set with both models took about seven minutes.

### Which intents changed?

Run `python3 compare.py --by-intent` to see the largest regressions first. Accuracy rose for 54 intents, stayed level for 14 and fell for nine. Beam went from 0 to 40 correct on `get_physical_card`, but from 39 to 33 on `compromised_card`.

For example, a customer asked, “I see random purchases to my account, was it hacked?” Base Beam correctly chose `compromised_card`. The adapter chose `card_payment_not_recognised`. If those labels send a customer to different teams, review examples like this before deploying the adapter.

### How do untuned models compare?

![The best hosted result is 81.7% for Beam at high effort. The specialized adapter reaches 92.8% on the same messages.](assets/accuracy-comparison.svg)

We also scored four untuned models through the Reflection API using the same prompt, test messages and scorer. The hosted models used their own sampling defaults at low and high reasoning effort. We compared each high-effort answer with the local adapter’s prediction from step 5.

| Hosted model | Low | High | Adapter fixes / regressions vs. high |
| --- | ---: | ---: | ---: |
| Beam 1.0 | 81.0% | 81.7% | 401 / 60 |
| DeepSeek V4.1 Flash | 80.8% | 81.1% | 416 / 56 |
| GLM 5.3 Flash | 79.3% | 81.2% | 417 / 59 |
| GLM 5.3 | 78.1% | 78.8% | 486 / 56 |

<details>
<summary>Reproduce the optional hosted comparison</summary>

This step sends public test messages to the Reflection API. It requires `REFLECTION_API_KEY` in your environment and access to the model IDs in [evaluate.py](evaluate.py). The full sweep makes 24,640 requests before retries and may incur charges. Check availability and quotas first. Try a subset with `python3 evaluate.py --hosted beam --effort low --limit 8`.

```bash
for effort in low high; do
  for model in beam deepseek-flash glm-flash glm; do
    python3 evaluate.py --hosted "$model" --effort "$effort"
  done
done
python3 compare.py "${RUN_DIR:-outputs}"/eval/api-*-low "${RUN_DIR:-outputs}"/eval/api-*-high
```

</details>

## Common fixes

See [Common fixes](COMMON_FIXES.md) for CUDA library conflicts, precision checks, checkpoint conversion, empty answers and rerunning an evaluation.

## Next steps

To classify your own messages, start with two CSVs with `text,category` columns and a separate held-out test split. Replace the pinned loader in [banking77.py](banking77.py), update the dataset-size checks, and keep one shared prompt. Inspect the new pack counts before setting the checkpoint interval in `config.yaml` and the final checkpoint path in `convert_adapter.py`. Review the labels with the most regressions as well as overall accuracy.

**Want to work directly with Reflection to customize Beam for your use case?** Email us at [developers@reflection.ai](mailto:developers@reflection.ai) and tell us what you’d like Beam to do.

"""Banking77 training rows in Beam's chat format, and a check that AutoModel tokenizes them as vLLM will serve them.

Each row is the evaluation's classification prompt (the same system message, listing the 77 intents, then the
customer's message) followed by an assistant turn whose answer is the intent name and whose reasoning is empty. So
the adapter learns to answer at once, and Beam's template renders the turn as
`<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>{intent}<|return|>`.

The rows are rendered at reasoning effort `minimal`, the effort the adapter is evaluated at. This writes a copy of
Beam's template whose default effort is `minimal` instead of `max`; nothing else in it changes. The check renders the
prompt with the original template the way vLLM does (`reasoning_effort="minimal"`, generation prompt) and requires
AutoModel's tokens to start with it and to supervise exactly the answer after it.

10% of each intent's training messages are held out for validation (seed 0); the 3,080 test messages are untouched.
Run python prepare.py in the training environment.
"""

import json

import banking77 as b77

data_dir, model_dir = b77.RUN / "data", b77.MODEL
SEQ = 2048  # the packed sequence length of config.yaml
DEFAULT_EFFORT = (
    "{%- if reasoning_effort is not defined or reasoning_effort is none %}\n"
    "        {%- set reasoning_effort = 512 %}"
)


def minimal_template(template):
    if template.count(DEFAULT_EFFORT) != 1:
        raise ValueError("Beam's template changed. Check the pinned model revision.")
    return template.replace(DEFAULT_EFFORT, DEFAULT_EFFORT.replace("= 512", '= "minimal"'))


def answer_text(label):
    return (
        "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"
        + label
        + "<|return|>"
    )


def verify_tokens(item, prompt_ids, answer, tokenizer):
    # Labels are shifted by one. labels[j] is the token after input_ids[j].
    full = item["input_ids"] + [item["labels"][-1]]
    suffix = full[len(prompt_ids) :]
    if full[: len(prompt_ids)] != prompt_ids:
        raise ValueError("Training and serving prompts differ")
    if tokenizer.decode(suffix) != answer:
        raise ValueError("Wrong answer format or truncated training row")
    if [t for t in item["labels"] if t != -100] != suffix:
        raise ValueError("Only the assistant answer should be supervised")


def main():
    train = b77.fetch("train.csv")
    labels = b77.intent_names(train)
    system = b77.system_prompt(labels)
    fit, val = b77.split(train)
    if (len(fit), len(val), len(labels)) != (9000, 1003, 77):
        raise ValueError("Unexpected Banking77 split")
    if (b77.RUN / "checkpoints").exists():
        raise SystemExit("Choose a fresh RUN_DIR to prepare another run.")
    data_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = data_dir / "manifest.json"
    manifest_file.unlink(missing_ok=True)
    for name, part in (("train", fit), ("val", val)):
        with (data_dir / f"{name}.jsonl").open("w") as f:
            for row in part:
                f.write(json.dumps(b77.training_row(system, row)) + "\n")

    template = (model_dir / "chat_template.jinja").read_text()
    (data_dir / "chat_template_minimal.jinja").write_text(minimal_template(template))

    # The check, with AutoModel's own dataset and packing code.
    from nemo_automodel.components.datasets.llm.chat_dataset import ChatDataset
    from nemo_automodel.components.datasets.llm.packed_sequence import pack_dataset
    from transformers import AutoTokenizer

    served = AutoTokenizer.from_pretrained(model_dir)
    counts = {}
    for name in ("train", "val"):
        ds = ChatDataset(
            str(data_dir / f"{name}.jsonl"),
            AutoTokenizer.from_pretrained(model_dir),
            seq_length=SEQ,
            truncation=True,
            chat_template=str(data_dir / "chat_template_minimal.jinja"),
        )
        lines = (data_dir / f"{name}.jsonl").read_text().splitlines()
        lengths = []
        for i in range(len(ds)):
            item = ds[i]
            lengths.append(len(item["input_ids"]) + 1)
            if i < 50:
                messages = json.loads(lines[i])["messages"]
                prompt = served.apply_chat_template(
                    messages[:2], add_generation_prompt=True, reasoning_effort="minimal", tokenize=False
                )
                prompt_ids = served.encode(prompt, add_special_tokens=False)
                answer = answer_text(messages[2]["content"])
                verify_tokens(item, prompt_ids, answer, served)
        packs = pack_dataset(ds, split=name, packed_sequence_size=SEQ, padding_idx=ds.pad_token_id)
        lengths.sort()
        counts[name] = {
            "rows": len(ds),
            "packs": len(packs),
            "tokens": sum(lengths),
            "row_tokens": {"min": lengths[0], "median": lengths[len(lengths) // 2], "max": lengths[-1]},
            "supervised_tokens_per_row": sum(t != -100 for t in ds[0]["labels"]),
        }
    manifest = {
        "source": f"PolyAI-LDN/task-specific-datasets@{b77.COMMIT} banking_data/train.csv",
        "holdout": 0.10,
        "seed": 0,
        "labels": len(labels),
        "reasoning_effort": "minimal",
        "packed_sequence_size": SEQ,
        **counts,
    }
    if (counts["train"]["packs"], counts["val"]["packs"]) != (2303, 260):
        raise ValueError(f"Unexpected pack counts for the 144-step configuration: {counts}")
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

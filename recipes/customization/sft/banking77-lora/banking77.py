"""Pinned Banking77 data, shared prompt, split and answer matching. Standard library only."""

import collections
import csv
import hashlib
import io
import os
import random
import urllib.request
from pathlib import Path

COMMIT = "57ec275d8078af65b7731c2a98be812d844a6d6b"
SOURCE = f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{COMMIT}/banking_data"
SHA256 = {
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}
RUN = Path(os.environ.get("RUN_DIR", "outputs"))
MODEL = Path(os.environ.get("MODEL_DIR", "models/beam-nvfp4"))


def fetch(name, cache=None):
    """Verify cached files too. A corrupt or changed file must never silently alter the score."""
    path = (cache or RUN / "datasets") / name
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(f"{SOURCE}/{name}", timeout=120) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256[name]:
        raise ValueError(f"Checksum mismatch for {path}. Check the CSV against {SOURCE}/{name}.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def intent_names(train):
    return sorted({row["category"] for row in train})


def split(train):
    """Hold out 10% within each label. Keep the source test set out of this function."""
    by_label = collections.defaultdict(list)
    for row in train:
        by_label[row["category"]].append(row)
    rng = random.Random(0)
    fit, val = [], []
    for label in sorted(by_label):
        group = by_label[label]
        rng.shuffle(group)
        k = round(len(group) * 0.10)
        val.extend(group[:k])
        fit.extend(group[k:])
    rng.shuffle(fit)
    return fit, val


def system_prompt(labels):
    return (
        "You route messages sent to a bank's customer support. Classify the customer's message into exactly one "
        f"of the following {len(labels)} intents:\n\n"
        + "\n".join(labels)
        + "\n\nReply with the intent name only, written exactly as in the list."
    )


def prompt(system, text):
    return [{"role": "system", "content": system}, {"role": "user", "content": text}]


def training_row(system, row):
    answer = {"role": "assistant", "content": row["category"]}
    return {"messages": [*prompt(system, row["text"]), answer]}


def normalize(text):
    return text.strip().strip("`'\".* \n").strip().lower().replace(" ", "_")


def match(content, labels):
    """The intent an answer names, case-insensitively (one intent is spelled Refund_not_showing_up), or None."""
    by_lower = {label.lower(): label for label in labels}
    answer = by_lower.get(normalize(content))
    if answer is None:
        # Accept an answer that names exactly one intent, e.g. "Intent: card_arrival".
        named = [label for key, label in by_lower.items() if key in content.lower()]
        answer = named[0] if len(named) == 1 else None
    return answer


if __name__ == "__main__":
    train, test = fetch("train.csv"), fetch("test.csv")
    print(
        f"Banking77@{COMMIT[:7]}: {len(train)} train, {len(test)} test, {len(intent_names(train))} intents"
    )

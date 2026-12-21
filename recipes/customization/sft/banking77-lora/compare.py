"""Rescore saved answers against the pinned test set and compare them message by message."""

import argparse
import collections
import json
from pathlib import Path

import banking77 as b77
import evaluate


def read_answers(folder, test, labels):
    rows = {}
    with (folder / "predictions.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            i = row["index"]
            if i in rows or not 0 <= i < len(test):
                raise ValueError(f"{folder}: duplicate or invalid test index {i}")
            if (row["text"], row["label"]) != (test[i]["text"], test[i]["category"]):
                raise ValueError(f"{folder}: test row {i} differs from the pinned data")
            row["prediction"] = b77.match(row["content"], labels)
            rows[i] = row
    if len(rows) != len(test):
        raise ValueError(f"{folder}: expected {len(test)} test rows, got {len(rows)}")
    return [rows[i] for i in range(len(test))]


def paired(base, adapter):
    a = [r["prediction"] == r["label"] for r in base]
    b = [r["prediction"] == r["label"] for r in adapter]
    fixed = sum(y and not x for x, y in zip(a, b, strict=True))
    broken = sum(x and not y for x, y in zip(a, b, strict=True))
    return {"fixed": fixed, "regressed": broken, "gain_points": round(100 * (fixed - broken) / len(a), 2)}


def by_intent(base, adapter):
    counts = collections.defaultdict(collections.Counter)
    for left, right in zip(base, adapter, strict=True):
        label = left["label"]
        row = counts[label]
        row["n"] += 1
        row["base_correct"] += int(left["prediction"] == label)
        row["adapter_correct"] += int(right["prediction"] == label)
    results = [
        {"label": label, **row, "change": row["adapter_correct"] - row["base_correct"]}
        for label, row in counts.items()
    ]
    return sorted(results, key=lambda row: (row["change"], row["label"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = b77.RUN / "eval"
    parser.add_argument("--adapter", type=Path, default=root / "banking77")
    parser.add_argument("baselines", type=Path, nargs="*", default=[root / "beam"])
    parser.add_argument("--by-intent", action="store_true", help="List changes by label, worst first")
    args = parser.parse_args()
    labels = b77.intent_names(b77.fetch("train.csv"))
    test = b77.fetch("test.csv")
    adapter = read_answers(args.adapter, test, labels)
    print(json.dumps({"adapter": args.adapter.name, **evaluate.summarize(adapter)}))
    for folder in args.baselines:
        base = read_answers(folder, test, labels)
        print(json.dumps({"baseline": folder.name, **evaluate.summarize(base), **paired(base, adapter)}))
        if args.by_intent:
            for row in by_intent(base, adapter):
                print(json.dumps({"baseline": folder.name, **row}))


if __name__ == "__main__":
    main()

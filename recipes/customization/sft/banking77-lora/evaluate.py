"""Classify Banking77 messages with local vLLM or an explicitly selected hosted baseline."""

import argparse
import concurrent.futures
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import banking77 as b77

LOCAL = "http://127.0.0.1:8000/v1"
API = "https://api.reflection.ai/openai/v1"
HOSTED = {
    "beam": "Beam-1.0-501B-A23B",
    "deepseek-flash": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "glm-flash": "RadixArk/GLM-5.3-Flash-NVFP4",
    "glm": "nvidia/GLM-5.3-NVFP4",
}


def settings(name, hosted=False, effort="low"):
    request = {
        "model": HOSTED[name] if hosted else name,
        "reasoning_effort": effort if hosted else "minimal",
        "max_tokens": 32768,
    }
    if not hosted:
        request.update(temperature=0.7, top_p=0.99)
        if name == "banking77":
            # The adapter learned an empty reasoning channel. The thinking-on
            # grammar in this vLLM build forbids closing that channel immediately.
            request["chat_template_kwargs"] = {"enable_thinking": False}
    return request


class Client:
    """Rate-limit only the optional hosted run. Local requests never use the API key."""

    def __init__(self, hosted, rpm):
        self.url = (API if hosted else LOCAL) + "/chat/completions"
        self.headers = {"Content-Type": "application/json"}
        self.lock = threading.Lock()
        self.next_request = 0.0
        self.interval = 60 / rpm if hosted else 0
        if hosted:
            if not os.getenv("REFLECTION_API_KEY"):
                raise SystemExit("Set REFLECTION_API_KEY for the optional hosted comparison.")
            self.headers["User-Agent"] = "banking77-eval"
            self.headers["Authorization"] = "Bearer " + os.environ["REFLECTION_API_KEY"]

    def ask(self, body):
        req = urllib.request.Request(self.url, json.dumps(body).encode())
        for key, value in self.headers.items():
            req.add_unredirected_header(key, value)
        for attempt in range(6):
            if self.interval:
                with self.lock:
                    time.sleep(max(0, self.next_request - time.monotonic()))
                    self.next_request = time.monotonic() + self.interval
            try:
                with urllib.request.urlopen(req, timeout=600) as response:
                    return json.load(response)
            except urllib.error.HTTPError as e:
                if (e.code != 429 and e.code < 500) or attempt == 5:
                    raise
                retry = e.headers.get("Retry-After", "")
                time.sleep(max(2**attempt, int(retry) if retry.isdigit() else 0))


def classify(client, options, system, labels, item):
    index, row = item
    response = client.ask({**options, "messages": b77.prompt(system, row["text"])})
    choice = response["choices"][0]
    content = choice["message"].get("content") or ""
    return {
        "index": index,
        "text": row["text"],
        "label": row["category"],
        "prediction": b77.match(content, labels),
        "content": content,
        "finish_reason": choice["finish_reason"],
        "completion_tokens": response["usage"]["completion_tokens"],
    }


def summarize(rows):
    n = len(rows)
    correct = sum(r["prediction"] == r["label"] for r in rows)
    return {
        "n": n,
        "correct": correct,
        "accuracy": round(correct / n, 4),
        "invalid": sum(r["prediction"] is None for r in rows),
        "truncated": sum(r["finish_reason"] == "length" for r in rows),
        "mean_completion_tokens": round(sum(r["completion_tokens"] for r in rows) / n, 1),
    }


def evaluate(client, options, labels, items, folder, workers):
    # An existing directory could contain predictions for a different adapter.
    # Never silently reuse them, even if the model name is unchanged.
    try:
        folder.mkdir(parents=True)
    except FileExistsError:
        raise SystemExit(f"{folder} exists. Use --out with a fresh directory.") from None
    system = b77.system_prompt(labels)
    (folder / "asked.json").write_text(json.dumps(options, indent=2) + "\n")
    results = []

    def predict(item):
        return classify(client, options, system, labels, item)

    with (
        (folder / "predictions.jsonl").open("w") as out,
        concurrent.futures.ThreadPoolExecutor(workers) as pool,
    ):
        for result in pool.map(predict, items):
            results.append(result)
            print(json.dumps(result), file=out, flush=True)
            if len(results) % 250 == 0:
                print(f"{len(results)}/{len(items)}", flush=True)

    report = {
        "model": options["model"],
        "data": f"{b77.SOURCE}/test.csv",
        "subset": len(items) < 3080,
        **summarize(results),
    }
    (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if options["model"] == "banking77" and report["invalid"] > 0.1 * report["n"]:
        raise SystemExit("Too many unmatched adapter answers. Check thinking and the loaded adapter.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model", choices=("beam", "banking77"), help="Local vLLM model name")
    model.add_argument("--hosted", choices=HOSTED, help="Optional paid API run")
    parser.add_argument("--effort", choices=("low", "high"), help="Hosted models only (default low)")
    parser.add_argument("--rpm", type=int, default=300, help="Hosted request rate")
    parser.add_argument("--out", type=Path, help="New result directory")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--limit", type=int, help="Evenly spaced test subset for a smoke run")
    inputs.add_argument("--message", help="Classify one message without writing results")
    args = parser.parse_args()
    if args.rpm < 1 or (args.limit is not None and not 1 <= args.limit <= 3080):
        parser.error("Require positive --rpm and --limit between 1 and 3080")
    if args.effort and not args.hosted:
        parser.error("Local scoring uses minimal effort. Use --effort only with --hosted.")
    hosted = bool(args.hosted)
    client = Client(hosted, args.rpm)
    effort = args.effort or "low"
    options = settings(args.hosted or args.model, hosted, effort)
    labels = b77.intent_names(b77.fetch("train.csv"))
    if args.message is not None:
        response = client.ask({**options, "messages": b77.prompt(b77.system_prompt(labels), args.message)})
        print(response["choices"][0]["message"]["content"])
        return
    items = list(enumerate(b77.fetch("test.csv")))
    name = f"api-{args.hosted}-{effort}" if hosted else args.model
    if args.limit and args.limit < len(items):
        items = items[:: len(items) // args.limit][: args.limit]
        name += f"-limit{args.limit}"
    evaluate(client, options, labels, items, args.out or b77.RUN / "eval" / name, 16 if hosted else 32)


if __name__ == "__main__":
    main()

"""Run offline on a CPU. --tokenizer also checks local CSVs and the Beam template."""

import argparse
import contextlib
import io
import json
import tempfile
from pathlib import Path
from unittest import mock

import banking77 as b77
import compare
import evaluate
import prepare


def check_rows():
    train = [{"text": f"{name} {i}", "category": name} for name in ("fees", "card") for i in range(10)]
    fit, val = b77.split(train)
    assert (fit, val) == b77.split(train)
    assert len(fit) == 18 and len(val) == 2 and b77.intent_names(val) == ["card", "fees"]
    assert not {r["text"] for r in fit}.intersection(r["text"] for r in val)
    system = b77.system_prompt(b77.intent_names(train))
    messages = b77.training_row(system, val[0])["messages"]
    assert messages[:-1] == b77.prompt(system, val[0]["text"])
    assert messages[-1] == {"role": "assistant", "content": "card"}
    assert 'set reasoning_effort = "minimal"' in prepare.minimal_template(prepare.DEFAULT_EFFORT)
    item = {"input_ids": [1, 2, 3], "labels": [-100, 3, 4]}
    tok = mock.Mock()
    tok.decode.return_value = "card"
    prepare.verify_tokens(item, [1, 2], "card", tok)
    tok.decode.assert_called_once_with([3, 4])
    item["labels"][0] = 2
    try:
        prepare.verify_tokens(item, [1, 2], "card", tok)
    except ValueError as exc:
        assert "supervised" in str(exc)
    else:
        raise AssertionError("Supervising a prompt token must fail")
    print("ok: deterministic split, shared prompt and answer-only loss")


def check_scoring(root):
    labels = ["card_arrival", "cash_withdrawal_charge"]
    assert b77.match("Intent: card_arrival", labels) == labels[0]
    assert b77.match(" or ".join(labels), labels) is None
    assert b77.match("", labels) is None
    assert b77.match("Refund_not_showing_up", ["Refund_not_showing_up"]) == "Refund_not_showing_up"
    test = [
        {"text": "When will the card arrive?", "category": labels[0]},
        {"text": "Why did I pay a fee for withdrawing cash?", "category": labels[1]},
        {"text": "My card is late.", "category": labels[0]},
    ]
    with mock.patch.dict("os.environ", {"REFLECTION_API_KEY": "unused-test-value"}):
        client = evaluate.Client(False, 300)
        assert "Authorization" not in client.headers
    assert "temperature" not in evaluate.settings("glm", True, "high")
    answers = {"beam": ["", labels[1], labels[1]], "banking77": ["Card Arrival", labels[0], labels[0]]}

    def response(req, timeout):
        body = json.loads(req.data)
        assert req.full_url == evaluate.LOCAL + "/chat/completions"
        assert body["temperature"] == 0.7 and body["top_p"] == 0.99
        assert body["reasoning_effort"] == "minimal"
        if body["model"] == "banking77":
            assert body["chat_template_kwargs"] == {"enable_thinking": False}
        else:
            assert "chat_template_kwargs" not in body
        name = body["messages"][1]["content"]
        i = next(j for j, row in enumerate(test) if row["text"] == name)
        choice = {"message": {"content": answers[body["model"]][i]}, "finish_reason": "stop"}
        return io.BytesIO(json.dumps({"choices": [choice], "usage": {"completion_tokens": 14}}).encode())

    with (
        mock.patch("urllib.request.urlopen", side_effect=response),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        for model in answers:
            result = evaluate.evaluate(
                client, evaluate.settings(model), labels, list(enumerate(test)), root / model, 2
            )
            assert result["correct"] == (1 if model == "beam" else 2)
            assert result["invalid"] == (1 if model == "beam" else 0)
            assert result["mean_completion_tokens"] == 14.0
        try:
            evaluate.evaluate(
                client, evaluate.settings("beam"), labels, list(enumerate(test)), root / "beam", 1
            )
        except SystemExit as exc:
            assert "exists" in str(exc)
        else:
            raise AssertionError("Overwriting a finished run must fail")
    base, adapter = [compare.read_answers(root / model, test, labels) for model in answers]
    assert compare.paired(base, adapter) == {"fixed": 2, "regressed": 1, "gain_points": 33.33}
    assert [r["change"] for r in compare.by_intent(base, adapter)] == [-1, 2]
    try:
        compare.read_answers(root / "beam", test + [test[0]], labels)
    except ValueError as exc:
        assert "expected 4 test rows" in str(exc)
    else:
        raise AssertionError("Incomplete sets must fail comparison")
    print("ok: request settings, label matching, saved answers and paired scores")


def check_tokenizer():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(b77.MODEL, local_files_only=True)
    template = prepare.minimal_template(tokenizer.chat_template)
    train = b77.fetch("train.csv")
    labels = b77.intent_names(train)
    system = b77.system_prompt(labels)
    assert len(labels) == 77 and len(b77.fetch("test.csv")) == 3080
    for name, rows, expected in zip(("train", "val"), b77.split(train), (4552894, 507650), strict=True):
        total = 0
        for i, row in enumerate(rows):
            messages = b77.training_row(system, row)["messages"]
            enc = tokenizer.apply_chat_template(
                messages, chat_template=template, return_dict=True, return_assistant_tokens_mask=True
            )
            full = enc["input_ids"]
            total += len(full)
            if i < 50:
                prompt = tokenizer.apply_chat_template(
                    messages[:2], reasoning_effort="minimal", add_generation_prompt=True, return_dict=True
                )["input_ids"]
                masked = [t if m else -100 for t, m in zip(full, enc["assistant_masks"], strict=True)]
                item = {"input_ids": full[:-1], "labels": masked[1:]}
                prepare.verify_tokens(item, prompt, prepare.answer_text(row["category"]), tokenizer)
        assert total == expected, (name, total, expected)
        print(f"ok: {name} {len(rows)} rows, {total} tokens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", action="store_true")
    check = parser.parse_args()
    check_rows()
    with tempfile.TemporaryDirectory() as tmp:
        check_scoring(Path(tmp))
    if check.tokenizer:
        check_tokenizer()

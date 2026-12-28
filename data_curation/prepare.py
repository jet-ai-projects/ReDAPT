"""Prepare local JSONL conversations for supervised training or OPD rollouts."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


IGNORE = -100


def _ids(values):
    if not isinstance(values, list) or not values or any(
        type(x) is not int or x < 0 for x in values
    ):
        raise ValueError("input_ids must be a nonempty list of nonnegative integers")
    return values


def _tokenized(row, stage):
    ids = _ids(row["input_ids"])
    if stage == "opd":
        if "labels" in row:
            raise ValueError("OPD takes prompt IDs only, without labels")
        return {"input_ids": ids}
    labels = row.get("labels")
    if not isinstance(labels, list) or len(ids) != len(labels):
        raise ValueError("SFT requires one unshifted label per input token")
    if any(type(y) is not int or y not in (IGNORE, x) for x, y in zip(ids, labels)):
        raise ValueError("each label must be -100 or the corresponding input ID")
    if labels[0] != IGNORE or all(y == IGNORE for y in labels):
        raise ValueError("mask the prompt and include at least one supervised token")
    return {"input_ids": ids, "labels": labels}


def _messages(row, stage):
    if "messages" in row:
        if "prompt" in row or "response" in row:
            raise ValueError("use messages or prompt/response, not both")
        messages = row["messages"]
    else:
        messages = [{"role": "user", "content": row.get("prompt")}]
        if stage == "sft":
            messages.append({"role": "assistant", "content": row.get("response")})
        elif "response" in row:
            raise ValueError("OPD requires a prompt without a response")
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    allowed = {
        None: ("system", "user"),
        "system": ("user",),
        "user": ("assistant",),
        "assistant": ("user", "tool"),
        "tool": ("tool", "assistant"),
    }
    previous = None
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict) or msg.get("role") not in allowed[previous]:
            raise ValueError(f"invalid role or turn order at messages[{i}]")
        if not isinstance(msg.get("content"), str) or not msg["content"].strip():
            raise ValueError(f"expected nonempty text at messages[{i}].content")
        previous = msg["role"]
    if stage == "sft" and previous != "assistant":
        raise ValueError("an SFT conversation must end with an assistant response")
    if stage == "opd" and previous not in ("user", "tool"):
        raise ValueError("an OPD prompt must end with a user or tool message")
    return messages


def prepare_record(row, stage, tokenizer=None, *, thinking=True):
    """Yield one example per assistant turn for SFT, or one prompt for OPD."""
    if stage not in ("sft", "opd") or not isinstance(row, dict):
        raise ValueError("expected a JSON object and stage sft or opd")
    if "input_ids" in row:
        if any(k in row for k in ("prompt", "response", "messages")):
            raise ValueError("do not mix token IDs with text")
        yield _tokenized(row, stage)
        return
    if "labels" in row:
        raise ValueError("labels require input_ids")
    messages = _messages(row, stage)
    if tokenizer is None:
        raise ValueError("text records require --model with a chat template")

    def render(turns, generate):
        return _ids(tokenizer.apply_chat_template(
            turns, tokenize=True, return_dict=False,
            add_generation_prompt=generate, enable_thinking=thinking,
        ))

    if stage == "opd":
        yield {"input_ids": render(messages, True)}
        return

    # Qwen3 may drop earlier reasoning once a new user turn is added. Render
    # the target as the final turn so its reasoning is present for supervision.
    for i, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        prefix = render(messages[:i], True)
        ids = render(messages[:i + 1], False)
        if ids[:len(prefix)] != prefix:
            raise ValueError(
                f"messages[{i}]: generation prompt is not an exact token prefix "
                "of the completed turn. Check the chat template and thinking mode "
                "or supply pretokenized input_ids and labels."
            )
        target = ids[len(prefix):]
        eos = getattr(tokenizer, "eos_token_id", None)
        if not target or (eos is not None and eos not in target[1:]):
            raise ValueError(f"messages[{i}]: missing assistant response or EOS token")
        yield {"input_ids": ids, "labels": [IGNORE] * len(prefix) + target}


def prepare_file(source, destination, stage, *, model=None, thinking=True, local_files_only=False):
    """Stream JSONL and publish the output only once every row has validated."""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("choose different input and output files")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tokenizer = None
    count = 0
    with source.open(encoding="utf-8") as src:
        tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False)
        try:
            with tmp:
                for line_number, line in enumerate(src, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        if (tokenizer is None and model and isinstance(row, dict)
                                and "input_ids" not in row):
                            from transformers import AutoTokenizer

                            tokenizer = AutoTokenizer.from_pretrained(
                                model, local_files_only=local_files_only
                            )
                        for example in prepare_record(row, stage, tokenizer, thinking=thinking):
                            tmp.write(json.dumps(example, separators=(",", ":")) + "\n")
                            count += 1
                    except Exception as exc:
                        raise ValueError(f"{source}:{line_number}: {exc}") from exc
            if not count:
                raise ValueError(f"{source}: no training examples")
            Path(tmp.name).replace(destination)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("sft", "opd"), required=True)
    parser.add_argument("--model", help="Tokenizer name or directory, required for text inputs")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-files-only", action="store_true", help="Only load local tokenizer files")
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True,
                        help="Pass enable_thinking to the template (default: enabled)")
    args = parser.parse_args()
    try:
        count = prepare_file(args.input, args.output, args.stage, model=args.model,
                             thinking=args.thinking, local_files_only=args.local_files_only)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Wrote {count} {args.stage} examples to {args.output}")


if __name__ == "__main__":
    main()

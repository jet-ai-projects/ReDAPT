"""Sample on-policy trajectories and cache a fixed tilted target for each saved position."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

from data_curation.prepare import prepare_record
from redapt.checkpoint import load_model, load_native
from redapt.distillation import build_cache
from redapt.generation import generate


def validate_vocabulary(student, anchor):
    """Allow extra control tokens at the end of an otherwise shared vocabulary."""
    left = student.get_vocab()
    right = anchor.get_vocab()
    cutoff = min(max(left.values()), max(right.values()))
    if ({k: v for k, v in left.items() if v <= cutoff}
            != {k: v for k, v in right.items() if v <= cutoff}):
        raise ValueError("Different token ID mappings. This scorer requires a shared vocabulary.")


def prediction_positions(prompt_length, response_length, skip=48):
    """Logits at position i predict token i+1. Keep all positions for short responses."""
    if prompt_length < 1 or response_length < 1 or skip < 0:
        raise ValueError("Invalid prompt length, response length or prefix mask")
    start = prompt_length - 1
    return torch.arange(start + (skip if response_length > skip else 0), start + response_length)


def anchor_features(anchor, ids):
    decoder = getattr(anchor.model, "language_model", anchor.model)
    return decoder(input_ids=ids, use_cache=False, return_dict=True).last_hidden_state[0]


@torch.no_grad()
def score_trajectory(student, reference, teacher, prompt, response, *, top_k=16, alpha=2.0,
                     skip=48, chunk_size=128):
    """Score identical tokens under three policies, projecting only response positions."""
    device = next(student.parameters()).device
    tokens = torch.tensor(prompt + response, device=device, dtype=torch.long)
    inputs = tokens[None, :-1]
    positions = prediction_positions(len(prompt), len(response), skip).to(device)
    s = student.hidden_states(inputs)[0, positions]
    ref = anchor_features(reference, inputs)[positions]
    post = anchor_features(teacher, inputs)[positions]
    chunks = []
    for first in range(0, len(positions), chunk_size):
        span = slice(first, first + chunk_size)
        targets = build_cache(
            student.project(s[span]), reference.lm_head(ref[span]), teacher.lm_head(post[span]),
            top_k=top_k, alpha=alpha,
        )
        chunks.append({key: val.cpu() for key, val in targets.items()})
    result = {key: torch.cat([part[key] for part in chunks]) for key in chunks[0]}
    return {"input_ids": tokens.cpu(), "positions": positions.cpu(), **result}


def collect(student, reference, teacher, prompts, output, *, samples=4, max_new_tokens=2048,
            alpha=2.0, top_k=16, skip=48):
    """Write one safetensors file per rollout. The manifest marks the completed block."""
    if samples < 1 or max_new_tokens < 1:
        raise ValueError("samples and max_new_tokens must be positive")
    vocabs = [m.lm_head.weight.shape[0] for m in (student.base_model, reference, teacher)]
    if len(set(vocabs)) != 1:
        raise ValueError("Student and anchors must have matching output vocabularies")
    student.eval()
    reference.eval()
    teacher.eval()
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=False)
    count = 0
    for prompt in prompts:
        for _ in range(samples):
            response = generate(student, prompt, max_new_tokens)
            item = score_trajectory(student, reference, teacher, prompt, response,
                                    top_k=top_k, alpha=alpha, skip=skip)
            save_file(item, str(folder / f"{count:06d}.safetensors"))
            count += 1
    if count == 0:
        raise ValueError("Empty prompt file")
    info = {"count": count, "alpha": alpha, "top_k": top_k, "skip": skip,
            "layout": student.layout, "vocab_size": vocabs[0]}
    (folder / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
    return count


def read_prompts(path):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = next(prepare_record(json.loads(line), "opd"))
                yield row["input_ids"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("student", "reference", "teacher", "prompts", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--skip", type=int, default=48)
    parser.add_argument("--top-k", type=int, default=16, help="Target support size before adding OTHER")
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    settings = dict(device=args.device, dtype=torch.bfloat16 if args.bf16 else torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(args.student)
    for source in (args.reference, args.teacher):
        validate_vocabulary(tokenizer, AutoTokenizer.from_pretrained(source))
    student = load_model(args.student, require_loop=True, **settings)
    reference = load_native(args.reference, **settings)
    teacher = load_native(args.teacher, **settings)
    count = collect(student, reference, teacher, read_prompts(args.prompts), args.output,
                    samples=args.samples, max_new_tokens=args.max_new_tokens, alpha=args.alpha,
                    top_k=args.top_k, skip=args.skip)
    print(f"Cached {count} trajectories in {args.output}")


if __name__ == "__main__":
    main()

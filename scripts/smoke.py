"""Run a complete tiny ReDAPT training cycle locally on CPU, without downloading weights."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from data_curation.cache import collect
from redapt.checkpoint import load_model, save_model
from redapt.generation import generate
from redapt.model import ReDAPTModel
from train import train


def tiny_lm():
    config = Qwen3Config(
        vocab_size=48, hidden_size=32, intermediate_size=48,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, max_position_embeddings=128, eos_token_id=2, pad_token_id=0,
        attn_implementation="sdpa",
    )
    return Qwen3ForCausalLM(config).eval()


def run(folder):
    torch.manual_seed(42)
    prompt = [1, 12, 13]
    demo = {"input_ids": prompt + [7, 14, 2], "labels": [-100] * len(prompt) + [7, 14, 2]}
    data = folder / "demo.jsonl"
    data.write_text(json.dumps(demo) + "\n")
    student = ReDAPTModel(tiny_lm(), passes=3)
    ids = torch.tensor([prompt])
    original = student(ids).detach()
    train(student, data, stage="sft", steps=1)
    adapted = student(ids).detach()
    if not torch.isfinite(adapted).all() or torch.equal(original, adapted):
        raise RuntimeError("Expected SFT to change the predictions")
    save_model(student, folder / "sft")
    student = load_model(folder / "sft", require_loop=True)
    torch.testing.assert_close(student(ids), adapted)

    cache = folder / "cache"
    collect(student, tiny_lm(), tiny_lm(), [prompt], cache, samples=1, max_new_tokens=6)
    train(student, cache, stage="opd", steps=1)
    distilled = student(ids).detach()
    if not torch.isfinite(distilled).all() or torch.equal(adapted, distilled):
        raise RuntimeError("Expected OPD to change the predictions")
    save_model(student, folder / "opd")
    restored = load_model(folder / "opd", require_loop=True)
    torch.testing.assert_close(restored(ids), distilled)
    tokens = generate(restored, prompt, max_new_tokens=4, temperature=0)
    print(f"Reloaded the checkpoint and generated token IDs {tokens}")


if __name__ == "__main__":
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    with TemporaryDirectory() as directory:
        run(Path(directory))

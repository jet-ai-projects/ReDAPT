"""Single-device ReDAPT training on demonstrations or a fixed on-policy cache."""

import argparse
import json
import math
import random
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

from data_curation.prepare import prepare_record
from redapt.checkpoint import load_model, save_model
from redapt.distillation import opd_loss


class Demonstrations:
    """Index offsets once so the entire tokenized dataset need not fit in RAM."""

    def __init__(self, path):
        self.path = Path(path)
        self.offsets = []
        with self.path.open("rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(offset)

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[index])
            row = next(prepare_record(json.loads(stream.readline()), "sft"))
        # A label at token i supervises the distribution at position i-1.
        labels = torch.tensor(row["labels"][1:], dtype=torch.long)
        positions = (labels != -100).nonzero(as_tuple=True)[0]
        return {"input_ids": torch.tensor(row["input_ids"]), "positions": positions,
                "labels": labels[positions]}


class Trajectories:
    def __init__(self, path, model):
        self.path = Path(path)
        self.info = json.loads((self.path / "manifest.json").read_text())
        if self.info["layout"] != model.layout or self.info["vocab_size"] != model.base_model.lm_head.weight.shape[0]:
            raise ValueError("The cache and the student must use the same architecture and vocabulary")

    def __len__(self):
        return self.info["count"]

    def __getitem__(self, index):
        return load_file(str(self.path / f"{index:06d}.safetensors"))


def token_loss(model, hidden, targets, alpha):
    logits = model.project(hidden).float()
    if "labels" in targets:
        return F.cross_entropy(logits, targets["labels"], reduction="sum")
    return opd_loss(logits, targets, alpha=alpha).sum()


def example_loss(model, example, alpha=2.0, chunk_size=128):
    """Sum valid token losses, limiting the size of the vocabulary projection."""
    ids = example["input_ids"]
    positions = example["positions"]
    if not positions.numel() or (positions < 0).any() or (positions >= len(ids) - 1).any():
        raise ValueError("Expected valid next-token prediction positions")
    hidden = model.hidden_states(ids[None, :-1])[0, positions]
    losses = []
    for start in range(0, len(hidden), chunk_size):
        span = slice(start, start + chunk_size)
        targets = {k: v[span] for k, v in example.items() if k not in {"input_ids", "positions"}}
        losses.append(checkpoint(token_loss, model, hidden[span], targets, alpha, use_reentrant=False))
    return torch.stack(losses).sum()


def sft_rate(step, steps, peak):
    """Linear warmup, followed by cosine decay to one tenth of the peak."""
    warmup = max(1, math.ceil(steps * 0.03))
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup) / (steps - warmup)
    return peak * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))


def train(model, data, *, stage, steps, batch_size=1, lr=None, seed=42, bf16=False):
    """Accumulate gradients using one common valid-token denominator per update."""
    if stage not in ("sft", "opd") or steps < 1 or batch_size < 1:
        raise ValueError("Expected stage sft/opd and positive steps and batch size")
    distill = stage == "opd"
    dataset = Trajectories(data, model) if distill else Demonstrations(data)
    if not len(dataset):
        raise ValueError("Empty training data")
    if distill and steps * batch_size > len(dataset):
        raise ValueError("Requested more trajectories than cached. Refresh the cache before the next block.")
    alpha = dataset.info["alpha"] if distill else 2.0
    if lr is None:
        lr = 1e-6 if distill else 3e-5
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Learning rate must be positive")
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            use_decay = param.ndim >= 2 and not (distill and name.startswith("side."))
            (decay if use_decay else no_decay).append(param)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.999 if distill else 0.95), eps=1e-8, foreach=False,
    )
    device = next(model.parameters()).device
    order = []
    epoch = 0
    model.train()
    for step in range(1, steps + 1):
        batch = []
        for _ in range(batch_size):
            if not order:
                order = list(range(len(dataset)))
                random.Random(seed + epoch).shuffle(order)
                epoch += 1
            batch.append(dataset[order.pop()])
        count = sum(len(item["positions"]) for item in batch)
        for group in optimizer.param_groups:
            group["lr"] = lr if distill else sft_rate(step, steps, lr)
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for row in batch:
            row = {k: v.to(device) for k, v in row.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                loss = example_loss(model, row, alpha) / count
            loss.backward()
            total += loss.detach().item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        print(f"{stage} step={step} tokens={count} loss={total:.6g} lr={optimizer.param_groups[0]['lr']:.3g}")
    model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["sft", "opd"])
    parser.add_argument("--model", required=True, help="HF model ID or local checkpoint")
    parser.add_argument("--data", required=True, help="Tokenized JSONL for SFT or a cache directory for OPD")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--passes", type=int, help="Defaults to three for a fresh conversion")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bf16", action="store_true", help="BF16 autocast with FP32 weights and optimizer")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new directory for --output")
    torch.manual_seed(args.seed)
    model = load_model(args.model, device=args.device, passes=args.passes, require_loop=args.stage == "opd")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train(model, args.data, stage=args.stage, steps=args.steps, batch_size=args.batch_size,
          lr=args.lr, seed=args.seed, bf16=args.bf16)
    save_model(model, args.output, tokenizer=tokenizer)


if __name__ == "__main__":
    main()

"""Load a starting LM or restore a trained recurrent checkpoint."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

from .model import ReDAPTModel


def load_native(source, *, device="cpu", dtype=torch.float32):
    config = AutoConfig.from_pretrained(source)
    # HF distributes Ministral 3 with a vision tower. Only its text decoder is used.
    loader = AutoModelForImageTextToText if config.model_type == "mistral3" else AutoModelForCausalLM
    native = loader.from_pretrained(source, config=config, dtype=dtype)
    return native.to(device).eval()


def load_model(source, *, passes=None, device="cpu", dtype=torch.float32, require_loop=False):
    """Introduce recurrence on an HF LM, or restore a local ReDAPT directory."""
    folder = Path(source)
    config = folder / "loop_config.json"
    side = folder / "loop_side.safetensors"
    if config.exists() != side.exists():
        raise ValueError("Incomplete checkpoint. Both loop_config.json and loop_side.safetensors are required.")
    if require_loop and not config.is_file():
        raise ValueError("Expected a local ReDAPT checkpoint with trained residual weights")
    layout = json.loads(config.read_text()) if config.is_file() else None
    if layout is not None:
        if passes is not None and passes != layout["passes"]:
            raise ValueError("Requested pass count differs from the saved checkpoint")
        passes = layout["passes"]
    native = load_native(source, device=device, dtype=dtype)
    model = ReDAPTModel(native, 3 if passes is None else passes)
    if layout is not None:
        if any(layout.get(k) != value for k, value in model.layout.items()):
            raise ValueError("The recurrent layout does not match this decoder")
        weights = load_file(str(side))
        model.side.load_state_dict({k.removeprefix("loopres."): v for k, v in weights.items()})
    return model.eval()


def save_model(model, output, *, tokenizer=None):
    """Write the backbone and residual weights separately, without overwriting a run."""
    path = Path(output)
    path.mkdir(parents=True, exist_ok=False)
    model.base_model.save_pretrained(path)
    if tokenizer is not None:
        tokenizer.save_pretrained(path)
    side = {"loopres." + k: v.detach().cpu().contiguous() for k, v in model.side.state_dict().items()}
    save_file(side, str(path / "loop_side.safetensors"), metadata={"format": "pt"})
    (path / "loop_config.json").write_text(json.dumps(model.layout, indent=2) + "\n")

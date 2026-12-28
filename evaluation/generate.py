"""Generate an answer with a trained ReDAPT model."""

import argparse

import torch
from transformers import AutoTokenizer

from redapt.checkpoint import load_model
from redapt.generation import generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    model = load_model(args.model, device=args.device, require_loop=True,
                       dtype=torch.bfloat16 if args.bf16 else torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}], add_generation_prompt=True,
        tokenize=True, return_dict=False,
    )
    completion = generate(model, prompt, args.max_new_tokens, temperature=args.temperature,
                          top_p=args.top_p, top_k=args.top_k)
    print(tokenizer.decode(completion, skip_special_tokens=True))


if __name__ == "__main__":
    main()

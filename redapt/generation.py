"""Unpadded, full-prefix sampling for the reference implementation."""

import torch


def stop_ids(model):
    config = getattr(model.base_model, "generation_config", None)
    ids = getattr(config, "eos_token_id", None)
    if ids is None:
        ids = model.base_model.config.get_text_config().eos_token_id
    return {ids} if isinstance(ids, int) else set(ids or [])


@torch.no_grad()
def generate(model, prompt, max_new_tokens, *, temperature=1.0, top_p=1.0, top_k=0):
    """Return only the new IDs, including EOS if emitted. Zero temperature is greedy."""
    if not prompt or max_new_tokens <= 0:
        raise ValueError("Supply a nonempty prompt and a positive generation budget")
    if not 0 <= temperature < float("inf") or not 0 < top_p <= 1 or top_k < 0:
        raise ValueError("Invalid sampling parameters")
    device = next(model.parameters()).device
    ids = torch.tensor([prompt], dtype=torch.long, device=device)
    stop = stop_ids(model)
    model.eval()
    for _ in range(max_new_tokens):
        last = model.hidden_states(ids)[:, -1]
        scores = model.project(last)[0].float()
        if temperature == 0:
            token = scores.argmax()
        else:
            scores = scores / temperature
            if 0 < top_k < scores.numel():
                scores[scores < scores.topk(top_k).values[-1]] = -torch.inf
            if top_p < 1:
                ordered, indices = scores.sort(descending=True)
                probs = ordered.softmax(dim=-1)
                scores[indices[probs.cumsum(0) - probs >= top_p]] = -torch.inf
            token = torch.multinomial(scores.softmax(dim=-1), 1)[0]
        ids = torch.cat((ids, token.view(1, 1)), dim=1)
        if token.item() in stop:
            break
    return ids[0, len(prompt):].tolist()

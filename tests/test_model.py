"""Small, randomly initialized Transformers models. No checkpoints are downloaded."""

import unittest

import torch
from transformers import (
    AutoModelForCausalLM,
    Ministral3Config,
    Olmo3Config,
    Qwen3Config,
    Qwen3MoeConfig,
)

from redapt.model import ReDAPTModel


def tiny_lm(config_class=Qwen3Config, *, depth=6, attention="sdpa"):
    options = dict(
        num_hidden_layers=depth, vocab_size=32, hidden_size=16, intermediate_size=32,
        num_attention_heads=2, num_key_value_heads=2, bos_token_id=1, eos_token_id=2,
        pad_token_id=0, attn_implementation=attention,
    )
    if config_class in (Qwen3Config, Ministral3Config):
        options["head_dim"] = 8
    if config_class is Qwen3MoeConfig:
        options.update(num_experts=3, num_experts_per_tok=2, moe_intermediate_size=16,
                       experts_implementation="eager")
    if config_class is Olmo3Config:
        options["sliding_window"] = 2
    return AutoModelForCausalLM.from_config(config_class(**options))


class TestReDAPTModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(123)
        self.tokens = torch.tensor([[1, 2, 3, 4, 5], [1, 6, 7, 8, 9]])

    def test_forward_backward(self):
        for config in (Qwen3Config, Qwen3MoeConfig, Olmo3Config, Ministral3Config):
            with self.subTest(config=config.model_type):
                base = tiny_lm(config)
                model = ReDAPTModel(base)
                self.assertIs(model.base_model, base)
                self.assertEqual(model.layout["core_blocks"], [[1, 3], [3, 5]])
                hidden = model.hidden_states(self.tokens)
                self.assertEqual(hidden.shape, (2, 5, 16))
                logits = model.project(hidden)
                self.assertEqual(logits.shape, (2, 5, 32))
                self.assertTrue(torch.isfinite(logits).all())
                logits[:, -1].sum().backward()
                for param in (base.model.layers[1].self_attn.q_proj.weight,
                              model.side.output.loop_key,
                              *model.side.layer["2"]["mlp"].content_key):
                    self.assertTrue(torch.isfinite(param.grad).all())
                    self.assertGreater(param.grad.abs().sum().item(), 0)

                model.eval()
                with torch.no_grad():
                    prefix = model(self.tokens[:1, :3])
                # A prefix cannot depend on another row or on later tokens.
                torch.testing.assert_close(prefix, logits[:1, :3], atol=2e-5, rtol=1e-4)

    def test_shared_moe_router(self):
        model = ReDAPTModel(tiny_lm(Qwen3MoeConfig, depth=4), passes=4)
        visits = []
        for i, layer in enumerate(model.base_model.model.layers):
            layer.mlp.gate.register_forward_hook(lambda *_, i=i: visits.append(i))
        with torch.no_grad():
            model(self.tokens)
        self.assertEqual(visits, [0] + [1, 2] * 4 + [3])
        self.assertTrue(set(model.side.parameters()).isdisjoint(model.base_model.parameters()))

    def test_source_window(self):
        model = ReDAPTModel(tiny_lm(depth=4, attention="eager"))
        side = model.side
        observed = []
        names = {id(key): name for name, key in side.named_parameters()}

        def record(module, args):
            observed.append([names[id(key)] for _, key in args[0]])

        for layer in side.layer.values():
            layer["attn"].register_forward_pre_hook(record)
        side.output.register_forward_pre_hook(record)
        with torch.no_grad():
            model(self.tokens)
        p = "prelude_key"
        a, b, c, d, e, f = [f"block_key.{i}.{j}" for i in range(3) for j in range(2)]
        self.assertEqual(observed, [
            [p], [p, a], [p, a, b], [p, a, b, c],
            [p, c, d], [p, c, d, e], [p, c, d, e, f],
        ])

    def test_read_weights(self):
        model = ReDAPTModel(tiny_lm(), passes=1)
        read = model.side.output
        states = torch.randn(2, 3, 16)
        keys = torch.randn(2, 16)
        sources = list(zip(states, keys))
        torch.testing.assert_close(read(sources), states.mean(0))
        with torch.no_grad():
            read.loop_key.normal_(std=0.15)
            read.content_key.normal_(std=0.15)
            read.content_norm.uniform_(0.2, 1.0)
        normalized = torch.nn.functional.rms_norm(states, (16,), read.content_norm, eps=read.eps)
        scores = normalized @ read.content_key + (keys @ read.loop_key)[:, None]
        expected = (scores.softmax(0).unsqueeze(-1) * states).sum(0)
        torch.testing.assert_close(read(sources), expected)

    def test_validation(self):
        base = tiny_lm()
        for invalid in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                ReDAPTModel(base, passes=invalid)
        with self.assertRaises(ValueError):
            ReDAPTModel(tiny_lm(depth=5))
        model = ReDAPTModel(base)
        for invalid in (self.tokens[0], self.tokens[:, :0]):
            with self.assertRaises(ValueError):
                model(invalid)


if __name__ == "__main__":
    unittest.main()

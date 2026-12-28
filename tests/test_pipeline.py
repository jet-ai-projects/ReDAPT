"""Exercise the boundaries between generation, cached scoring and optimization."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch.nn import functional as F

from data_curation.cache import collect, prediction_positions, score_trajectory, validate_vocabulary
from redapt.checkpoint import load_model
from redapt.model import ReDAPTModel
from scripts.smoke import run, tiny_lm
from train import Demonstrations, example_loss, sft_rate, train


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_training_and_roundtrip(self):
        with TemporaryDirectory() as folder:
            run(Path(folder))
            with self.assertRaisesRegex(ValueError, "pass count"):
                load_model(Path(folder) / "opd", passes=2)

    def test_mask_boundary(self):
        self.assertEqual(prediction_positions(2, 48).tolist(), list(range(1, 49)))
        self.assertEqual(prediction_positions(2, 49).tolist(), [49])
        self.assertEqual(prediction_positions(3, 2, skip=0).tolist(), [2, 3])

    def test_shift_and_loss(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "demo.jsonl"
            path.write_text(json.dumps({"input_ids": [2, 4, 3, 5, 7], "labels": [-100, -100, 3, -100, 7]}))
            item = Demonstrations(path)[0]
        self.assertEqual(item["positions"].tolist(), [1, 3])
        m = ReDAPTModel(tiny_lm()).eval()
        logits = m(item["input_ids"][None])[0, [1, 3]]
        expected = F.cross_entropy(logits, torch.tensor([3, 7]), reduction="sum")
        torch.testing.assert_close(example_loss(m, item, chunk_size=1), expected)

    def test_cache_alignment(self):
        m = ReDAPTModel(tiny_lm()).eval()
        anchor = tiny_lm()
        row = score_trajectory(m, anchor, anchor, [1, 7], [8, 9, 6], chunk_size=2)
        ids = row["input_ids"]
        self.assertEqual(row["positions"].tolist(), [1, 2, 3])
        for i, pos in enumerate(row["positions"].tolist()):
            expected = m(ids[None, :pos + 1])[0, -1].topk(16).indices
            torch.testing.assert_close(row["indices"][i], expected)
        torch.testing.assert_close(row["target"], row["behavior"])
        self.assertLess(example_loss(m, row).item(), 1e-8)

    def test_cache_cannot_be_exhausted_silently(self):
        with TemporaryDirectory() as folder:
            m = ReDAPTModel(tiny_lm()).eval()
            cache = Path(folder) / "cache"
            collect(m, tiny_lm(), tiny_lm(), [[1, 6]], cache, samples=1, max_new_tokens=1)
            with self.assertRaisesRegex(ValueError, "Refresh"):
                train(m, cache, stage="opd", steps=2)

    def test_incompatible_token_ids(self):
        class Vocab:
            def __init__(self, **tokens):
                self.tokens = tokens

            def get_vocab(self):
                return self.tokens

        validate_vocabulary(Vocab(a=0, b=1), Vocab(a=0, b=1, extra=2))
        with self.assertRaises(ValueError):
            validate_vocabulary(Vocab(a=0, b=1), Vocab(a=1, b=0))

    def test_warmup_and_cosine(self):
        self.assertAlmostEqual(sft_rate(1, 100, 3e-5), 1e-5)
        self.assertAlmostEqual(sft_rate(3, 100, 3e-5), 3e-5)
        self.assertAlmostEqual(sft_rate(100, 100, 3e-5), 3e-6)

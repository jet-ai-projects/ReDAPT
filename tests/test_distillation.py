import math
import unittest

import torch

from redapt.distillation import build_cache, opd_loss


class DistillationTests(unittest.TestCase):
    def test_matches_dense_formula_and_gradient(self):
        rng = torch.Generator().manual_seed(19)
        b, ref, teacher, current = [
            torch.randn(4, 29, generator=rng, dtype=torch.float64, requires_grad=True)
            for _ in range(4)
        ]
        alpha = 1.3
        cache = build_cache(b, ref, teacher, alpha=alpha)
        self.assertTrue(all(not t.requires_grad for t in cache.values()))
        self.assertEqual(cache["indices"].shape, (4, 16))
        self.assertEqual(cache["behavior"].shape, (4, 17))

        # Compute the full-vocabulary tilt before pooling unselected tokens.
        ids = b.detach().argsort(dim=1, descending=True)[:, :16]
        mask = torch.zeros_like(b, dtype=torch.bool).scatter_(1, ids, True)

        def pool(p):
            return torch.cat((p.gather(1, ids), (p * ~mask).sum(1, keepdim=True)), dim=1)

        weights = pool(b.detach().softmax(1))
        ratio = teacher.detach().softmax(1) / ref.detach().softmax(1)
        unnormalized = b.detach().softmax(1) * ratio.masked_fill(~mask, 1).pow(1 / alpha)
        target = pool(unnormalized / unnormalized.sum(1, keepdim=True))
        torch.testing.assert_close(cache["indices"], ids)
        torch.testing.assert_close(cache["behavior"], weights)
        torch.testing.assert_close(cache["target"], target)

        log_ratio = (pool(current.softmax(1)) / target).log()
        expected = (weights * log_ratio.square()).sum(1) * alpha / (2 * (1 - weights[:, -1]))
        actual = opd_loss(current, cache, alpha=alpha)
        self.assertEqual(actual.shape, (4,))
        torch.testing.assert_close(actual, expected)
        grad, = torch.autograd.grad(expected.sum(), current)
        actual.sum().backward()
        torch.testing.assert_close(current.grad, grad)
        self.assertTrue(all(x.grad is None for x in (b, ref, teacher)))

    def test_anchor_normalization_uses_unselected_tokens(self):
        b = torch.tensor([[2., 1., 0.]])
        ref = torch.zeros_like(b)
        teacher = torch.tensor([[0., 0., 5.]])
        cache = build_cache(b, ref, teacher, top_k=2)
        self.assertGreater(cache["target"][0, -1], cache["behavior"][0, -1])
        shifted = build_cache(b, ref + 100, teacher - 300, top_k=2)
        torch.testing.assert_close(shifted["target"], cache["target"])

    def test_small_vocab_and_empty_rows(self):
        for n, v in [(0, 20), (1, 1), (2, 5), (2, 16)]:
            b = torch.arange(n * v, dtype=torch.float32).reshape(n, v)
            with torch.inference_mode():
                cache = build_cache(b, b, b)
            self.assertEqual(cache["target"].shape, (n, min(16, v) + 1))
            if v <= 16:
                self.assertTrue((cache["target"][:, -1] == 0).all())
                self.assertTrue((cache["behavior"][:, -1] == 0).all())
            loss = opd_loss(b.requires_grad_(), cache)
            torch.testing.assert_close(loss, torch.zeros(n))
            loss.sum().backward()
            self.assertTrue(torch.isfinite(b.grad).all())

    def test_small_tail_survives_roundoff(self):
        b = torch.tensor([[0., -17.5, -17.5]])
        cache = build_cache(b, b, b, top_k=1)
        expected = b.double().softmax(1)[0, 1:].sum()
        self.assertAlmostEqual(cache["behavior"][0, -1].item(), expected.item(), delta=1e-13)

    def test_log_target_survives_probability_underflow(self):
        b = torch.zeros(1, 3, dtype=torch.bfloat16)
        teacher = torch.tensor([[2000., -2000., 0.]], dtype=b.dtype)
        cache = build_cache(b, b, teacher)
        self.assertEqual(cache["target"].min(), 0)
        self.assertTrue(torch.isfinite(cache["log_target"]).all())
        current = b.clone().requires_grad_()
        loss = opd_loss(current, cache)
        expected = sum((d - math.log(3)) ** 2 for d in (0, 1000, 2000)) / 3
        torch.testing.assert_close(loss, torch.tensor([expected]))
        loss.sum().backward()
        self.assertTrue(torch.isfinite(current.grad).all())

    def test_bad_inputs(self):
        b = torch.zeros(2, 8)
        for opts in ({"alpha": -1}, {"alpha": math.inf}, {"top_k": 0}, {"top_k": 1.5}):
            with self.assertRaises(ValueError):
                build_cache(b, b, b, **opts)
        with self.assertRaises(ValueError):
            build_cache(b, b[:, :7], b)
        with self.assertRaises(ValueError):
            opd_loss(b[:1], build_cache(b, b, b))


if __name__ == "__main__":
    unittest.main()

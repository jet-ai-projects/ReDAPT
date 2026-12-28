import json
import unittest

from evaluation.summarize import summarize


def score(name, problem, correct, attempts):
    return json.dumps({
        "benchmark": name, "problem_id": str(problem),
        "correct": correct, "attempts": attempts,
    })


def full_scores(name, size, attempts, hits):
    for i in range(size):
        correct = min(attempts, max(0, hits - i * attempts))
        yield score(name, i, correct, attempts)


class EvaluationTests(unittest.TestCase):
    def test_table_mean_and_pooled_accuracy_have_different_weights(self):
        rows = [
            score("aime25", 1, 32, 32),
            score("aime26", 1, 16, 32),
            score("hmmt25", 1, 0, 32),
            score("lcb_v5", 1, 4, 4),
            score("lcb_v5", 2, 4, 4),
            score("lcb_v6", 1, 0, 4),
            score("bfcl", 1, 1, 1),
        ]
        report = summarize(rows)
        self.assertEqual(report["math_avg32"], 50)
        self.assertEqual(report["code_avg4"], 66.67)
        self.assertEqual(report["avg"], 50)
        self.assertEqual(report["benchmarks"]["bfcl"], {"problems": 1, "percent": 100})

    def test_full_sizes_and_table_rounding(self):
        # Synthetic per-problem distributions with Qwen3-8B ReDAPT totals.
        rows = [
            *full_scores("aime25", 30, 32, 806),
            *full_scores("aime26", 30, 32, 829),
            *full_scores("hmmt25", 30, 32, 669),
            *full_scores("lcb_v5", 279, 4, 843),
            *full_scores("lcb_v6", 131, 4, 352),
        ]
        report = summarize(rows, require_full=True)
        self.assertEqual(report["avg"], 76.54)
        self.assertEqual(report["math_avg32"], 80)
        self.assertEqual(report["code_avg4"], 72.87)
        self.assertNotIn("bfcl", report["benchmarks"])
        rows.extend(full_scores("bfcl", 800, 1, 415))
        with self.assertRaisesRegex(ValueError, "bfcl requires 800"):
            summarize(rows[:-1], require_full=True)
        complete = summarize(rows, require_full=True)
        self.assertEqual(complete["benchmarks"]["bfcl"]["percent"], 51.88)
        self.assertEqual(complete["avg"], report["avg"])

    def test_partial_report_uses_per_sample_correctness(self):
        report = summarize(["\n", score("aime25", "a", 1, 32)])
        self.assertEqual(report["math_avg32"], 3.13)
        self.assertIsNone(report["avg"])
        self.assertIsNone(report["code_avg4"])
        with self.assertRaisesRegex(ValueError, "aime25 requires 30"):
            summarize([score("aime25", "a", 1, 32)], require_full=True)

    def test_rejects_duplicates_and_invalid_scores(self):
        valid = score("hmmt25", 2, 1, 32)
        with self.assertRaisesRegex(ValueError, "line 2: duplicate"):
            summarize([valid, valid])
        with self.assertRaisesRegex(ValueError, "no scores"):
            summarize([" "])
        for bad in (
            "bad json", "null", "{}", score("math", 1, 1, 32),
            score("bfcl", 1, 2, 1), score("bfcl", 1, 0, True),
            score("aime25", 1, -1, 32), score("lcb_v6", "", 1, 4),
            score("lcb_v5", 1, 1, 32), score("hmmt25", 1, 1.5, 32),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "line 2:"):
                summarize([valid, bad])


if __name__ == "__main__":
    unittest.main()

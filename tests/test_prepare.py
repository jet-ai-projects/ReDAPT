import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from data_curation.prepare import prepare_file, prepare_record


class ChatTokenizer:
    """Toy template with a thinking prefix and a distinct end-of-turn token."""

    eos_token_id = 9
    roles = {"system": 1, "user": 2, "assistant": 3, "tool": 4}

    def apply_chat_template(self, messages, *, tokenize, return_dict,
                            add_generation_prompt, enable_thinking):
        assert tokenize and not return_dict
        ids = []
        for i, message in enumerate(messages):
            ids.append(self.roles[message["role"]])
            if message["role"] == "assistant" and i == len(messages) - 1:
                # Like Qwen3, drop reasoning from historical assistant turns.
                ids.extend([5, 6] if enable_thinking else [5, 7])
            ids.extend(map(ord, message["content"]))
            ids.append(self.eos_token_id)
        if add_generation_prompt:
            ids.append(self.roles["assistant"])
            if not enable_thinking:
                ids.extend([5, 7])
        return ids


class PrepareTests(unittest.TestCase):
    def setUp(self):
        self.tok = ChatTokenizer()
        self.single = {"prompt": "Q", "response": "A"}

    def test_sft_labels_are_unshifted_and_include_eos(self):
        row, = prepare_record(self.single, "sft", self.tok)
        self.assertEqual(row, {
            "input_ids": [2, 81, 9, 3, 5, 6, 65, 9],
            "labels": [-100] * 4 + [5, 6, 65, 9],
        })

    def test_thinking_mode_changes_where_generation_starts(self):
        for thinking, expected in ((True, [2, 81, 9, 3]), (False, [2, 81, 9, 3, 5, 7])):
            prompt, = prepare_record({"prompt": "Q"}, "opd", self.tok, thinking=thinking)
            self.assertEqual(prompt, {"input_ids": expected})
            sft, = prepare_record(self.single, "sft", self.tok, thinking=thinking)
            self.assertEqual(sft["input_ids"][:len(expected)], expected)
            self.assertEqual(sft["labels"][:len(expected)], [-100] * len(expected))
            self.assertEqual(sft["labels"][-2:], [65, 9])

    def test_multi_turn_supervises_each_answer_once(self):
        messages = [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "A"},
            {"role": "tool", "content": "T"},
            {"role": "assistant", "content": "B"},
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": "C"},
        ]
        rows = list(prepare_record({"messages": messages}, "sft", self.tok))
        self.assertEqual(len(rows), 3)
        for i, row in enumerate(rows):
            prompt, = prepare_record({"messages": messages[:2 * i + 2]}, "opd", self.tok)
            prefix = prompt["input_ids"]
            self.assertEqual(row["input_ids"][:len(prefix)], prefix)
            self.assertEqual(row["labels"], [-100] * len(prefix) + [5, 6, 65 + i, 9])

    def test_rejects_mismatched_prefix_and_missing_eos(self):
        class BrokenTemplate(ChatTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                result = super().apply_chat_template(messages, **kwargs)
                if kwargs["add_generation_prompt"]:
                    result[-1] += 1
                return result

        with self.assertRaisesRegex(ValueError, "exact token prefix"):
            list(prepare_record(self.single, "sft", BrokenTemplate()))

        class UnfinishedTemplate(ChatTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                result = super().apply_chat_template(messages, **kwargs)
                return result if kwargs["add_generation_prompt"] else result[:-1]

        with self.assertRaisesRegex(ValueError, "EOS"):
            list(prepare_record(self.single, "sft", UnfinishedTemplate()))

    def test_bad_text_inputs(self):
        for stage, record in [
            ("sft", {"prompt": "Q"}),
            ("sft", {"messages": [{"role": "assistant", "content": "A"}]}),
            ("sft", {"messages": [{"role": "user", "content": "Q"}]}),
            ("opd", {"messages": [{"role": "user", "content": "Q"},
                                  {"role": "assistant", "content": "A"}]}),
            ("opd", self.single),
            ("opd", {"prompt": " "}),
            ("opd", {"prompt": "Q", "input_ids": [1]}),
        ]:
            with self.subTest(record=record), self.assertRaises(ValueError):
                list(prepare_record(record, stage, self.tok))

    def test_pretokenized_records_do_not_require_a_tokenizer(self):
        ids = [1, 2, 3, 4]
        for stage, row in [
            ("sft", {"input_ids": ids, "labels": [-100, 2, -100, 4]}),
            ("opd", {"input_ids": ids}),
        ]:
            self.assertEqual(list(prepare_record(row, stage)), [row])
        for labels in ([], [1, 2], [-100, 3, 4, -100], [1, 2, 3, 4],
                       [-100] * 4, [-100, 2.0, 3, 4]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                list(prepare_record({"input_ids": ids, "labels": labels}, "sft"))
        for record in ({"input_ids": ids, "labels": [-100, 2, 3, 4]},
                       {"input_ids": []}, {"input_ids": [False]}, {"input_ids": [-1]}):
            with self.subTest(record=record), self.assertRaises(ValueError):
                list(prepare_record(record, "opd"))

    def test_streaming_reports_bad_line_and_preserves_existing_output(self):
        with TemporaryDirectory() as directory:
            src = Path(directory) / "in.jsonl"
            dest = Path(directory) / "out.jsonl"
            row = {"input_ids": [42, 43]}
            src.write_text(json.dumps(row) + "\n\n", encoding="utf-8")
            self.assertEqual(prepare_file(src, dest, "opd"), 1)
            self.assertEqual(json.loads(dest.read_text(encoding="utf-8")), row)
            src.write_text('{"input_ids":[99]}\n{"input_ids":[]}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"in\.jsonl:2:"):
                prepare_file(src, dest, "opd")
            self.assertEqual(json.loads(dest.read_text(encoding="utf-8")), row)
            with self.assertRaisesRegex(ValueError, "different input"):
                prepare_file(src, src, "opd")


if __name__ == "__main__":
    unittest.main()

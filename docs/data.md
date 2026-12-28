# Preparing data

Run the commands below from the repository root. Each input line is one
UTF-8 JSON object. Use the student's tokenizer for both stages.

```bash
python -m data_curation.prepare --stage sft --model Qwen/Qwen3-4B \
  --input examples/demos.jsonl --output runs/sft.jsonl
python -m data_curation.prepare --stage opd --model Qwen/Qwen3-4B \
  --input examples/prompts.jsonl --output runs/prompts.jsonl
```

For offline use, point `--model` at a local tokenizer directory or a cached
model and add `--local-files-only`. The command loads only the tokenizer.
It reads one record at a time and replaces the output after the entire file
passes validation. Errors identify the input line.

## SFT demonstrations

Supply a user prompt and an assistant response, or a list of chat messages
ending with an assistant response. Keep reasoning inside the response when
using a thinking model. The following two lines are independent examples.

```jsonl
{"prompt":"What is 7 times 8?","response":"<think>7 times 4 is 28. Doubling gives 56.</think>\n\n56"}
{"messages":[{"role":"system","content":"Answer briefly."},{"role":"user","content":"What is 3 squared?"},{"role":"assistant","content":"9"},{"role":"user","content":"Double that."},{"role":"assistant","content":"18"}]}
```

Each assistant turn produces one training example. The second line above
produces two examples. The first supervises `9`. The second includes `9` in
the prompt and supervises `18`. This keeps each answer's reasoning available
for training even when the template removes reasoning from previous turns.

The tokenizer renders the history with `add_generation_prompt=True`, then
renders the same history with the assistant answer appended and
`add_generation_prompt=False`. The prompt IDs must exactly match the beginning
of the completed turn. The remaining tokens include the response and its
template-supplied ending. The output uses `-100` for every prompt token and
copies the response IDs into `labels`. The training loop applies the causal
shift. No padding, truncation or packing occurs here.

## OPD prompts

Supply a prompt alone, or a history ending with a user message or a text
tool result. The student generates the next response during
[cache construction](distillation.md).

```jsonl
{"prompt":"Find the smallest positive integer divisible by 8 and 12."}
{"messages":[{"role":"user","content":"What is 4 cubed?"},{"role":"assistant","content":"64"},{"role":"user","content":"Now take its square root."}]}
```

Each line produces one `input_ids` array containing the entire prompt and
the template's generation prefix. Text messages require nonempty string
content. An optional system message goes first. Tool results can follow
an assistant message. Preparing a conversation does not execute tools.

## Thinking mode and template compatibility

The default `--thinking` passes `enable_thinking=True` to the chat template.
For Qwen3, this puts the assistant's thinking tokens in the SFT target.
Use `--no-thinking` with plain answers to move Qwen3's empty thinking block
into the masked prompt. Use the same setting when preparing OPD prompts.

If a template rewrites the prompt when the answer is added, the command
stops at the affected turn. Check the tokenizer version and thinking mode.
If the template uses a different end-of-turn token from its configured EOS,
or you need a custom mask, supply tokenized records directly.

## Tokenized input and output

Both stages accept their own output format as input. Omit `--model` when
every record is already tokenized. These examples use illustrative IDs.

| Stage | One JSONL record |
| --- | --- |
| SFT | `{"input_ids":[10,11,12,13,14],"labels":[-100,-100,-100,13,14]}` |
| OPD | `{"input_ids":[10,11,12]}` |

Use nonnegative integer IDs from the student's vocabulary. For SFT, the
first label must be masked, each label must be `-100` or its corresponding
token ID, and at least one token must be supervised. For OPD, include the
generation prefix yourself. The command checks the arrays and preserves
their contents. It cannot infer role boundaries from IDs alone.

## Data sources in the paper

To use the following sources, obtain the data under each source's terms
and convert the selected records to one of the formats above. The command
processes local files and leaves dataset selection, filtering and mixing
to the caller.

| Task | SFT demonstrations | OPD prompts |
| --- | --- | --- |
| Math | [Logics-STEM](https://huggingface.co/datasets/Logics-MLLM/Logics-STEM-SFT-Dataset-Open-1.6M) · 70% | [Skywork-OR1-RL-Data](https://huggingface.co/datasets/Skywork/Skywork-OR1-RL-Data) |
| Code | [TESSY-Code-80K](https://huggingface.co/datasets/CoopReason/TESSY-Code-80K) · 25% | [KlearReasoner-CodeSub-15K](https://huggingface.co/datasets/Kwai-Klear/KlearReasoner-CodeSub-15K) |
| Multi-turn tool use | Successful demonstrations generated on [EnvFactory](https://github.com/LARK-AI-Lab/EnvFactory) · 5% | EnvFactory tasks for Qwen3 |

The SFT percentages refer to the paper's 96,000 packed sequences per epoch.
The portable example writes individual examples. See the
[training recipe](training.md) for the full schedule.

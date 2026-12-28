"""Aggregate externally graded JSONL results for a single model and method."""

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path


MATH = ("aime25", "aime26", "hmmt25")
CODE = ("lcb_v5", "lcb_v6")
ATTEMPTS = {**dict.fromkeys(MATH, 32), **dict.fromkeys(CODE, 4), "bfcl": 1}
PROBLEMS = {**dict.fromkeys(MATH, 30), "lcb_v5": 279, "lcb_v6": 131, "bfcl": 800}


def _percent(rate):
    # Round half up, only after computing the aggregate from exact fractions.
    return int(rate * 10_000 + Fraction(1, 2)) / 100


def _read_score(line):
    row = json.loads(line)
    if not isinstance(row, dict):
        raise ValueError("expected a JSON object")
    benchmark = row.get("benchmark")
    if not isinstance(benchmark, str) or benchmark not in ATTEMPTS:
        raise ValueError(f"benchmark must be one of {', '.join(ATTEMPTS)}")
    problem = row.get("problem_id")
    if not isinstance(problem, str) or not problem.strip():
        raise ValueError("problem_id must be a nonempty string")
    attempts = row.get("attempts")
    if type(attempts) is not int or attempts != ATTEMPTS[benchmark]:
        raise ValueError(f"{benchmark} requires {ATTEMPTS[benchmark]} attempts per problem")
    correct = row.get("correct")
    if type(correct) is not int or not 0 <= correct <= attempts:
        raise ValueError(f"correct must be an integer from 0 to {attempts}")
    return benchmark, problem, correct


def summarize(lines, *, require_full=False):
    """Return benchmark percentages, pooled domain scores and the Table 1 mean."""
    seen = set()
    counts, correct = Counter(), Counter()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            benchmark, problem, hits = _read_score(line)
            key = (benchmark, problem)
            if key in seen:
                raise ValueError(f"duplicate problem {benchmark}/{problem}")
        except ValueError as exc:
            raise ValueError(f"line {number}: {exc}") from exc
        seen.add(key)
        counts[benchmark] += 1
        correct[benchmark] += hits

    if not seen:
        raise ValueError("no scores found")
    if require_full:
        for name, expected in PROBLEMS.items():
            if name == "bfcl" and not counts[name]:
                continue
            if counts[name] != expected:
                raise ValueError(f"{name} requires {expected} problems, got {counts[name]}")

    def pool(names):
        attempts = sum(counts[name] * ATTEMPTS[name] for name in names)
        if attempts:
            return _percent(Fraction(sum(correct[name] for name in names), attempts))
        return None

    rates = {
        name: Fraction(correct[name], counts[name] * ATTEMPTS[name])
        for name in ATTEMPTS if counts[name]
    }
    tasks = MATH + CODE
    avg = None
    if all(name in rates for name in tasks):
        avg = _percent(sum(rates[name] for name in tasks) / len(tasks))
    return {
        "benchmarks": {
            name: {"problems": counts[name], "percent": _percent(rate)}
            for name, rate in rates.items()
        },
        "math_avg32": pool(MATH),
        "code_avg4": pool(CODE),
        "avg": avg,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Per-problem JSONL scores")
    parser.add_argument(
        "--require-full", action="store_true",
        help="Check all five math and code benchmark sizes and BFCL size if present",
    )
    args = parser.parse_args()
    try:
        with args.input.open(encoding="utf-8") as stream:
            report = summarize(stream, require_full=args.require_full)
    except (ValueError, OSError) as exc:
        parser.error(f"{args.input}: {exc}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

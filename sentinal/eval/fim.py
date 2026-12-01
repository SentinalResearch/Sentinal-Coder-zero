"""HumanEval single-line infilling, scored by exact match (no code execution).

Each problem hides one line of a HumanEval solution; the model sees the code before and after
it (FIM) and must produce that line. Exact match compares the first generated line to the
hidden line, ignoring surrounding whitespace.
"""

from __future__ import annotations

import json
from pathlib import Path

from sentinal.donors import fim_prompt


def first_line(text: str) -> str:
    return text.split("\n", 1)[0].strip()


def score_exact_match(completions: list[str], targets: list[str]) -> list[bool]:
    return [first_line(c) == first_line(t) for c, t in zip(completions, targets)]


def run_fim_single_line(
    completer, family: str = "qwen", limit: int | None = None, samples_path: Path | None = None
) -> dict:
    from human_eval_infilling.data import read_problems

    problems = read_problems(benchmark_name="single-line")
    task_ids = sorted(problems)[:limit] if limit else sorted(problems)
    prompts = [fim_prompt(problems[t]["prompt"], problems[t]["suffix"], family) for t in task_ids]
    targets = [problems[t]["canonical_solution"] for t in task_ids]

    completions = completer.complete(prompts, max_new_tokens=48)
    hits = score_exact_match(completions, targets)

    if (
        samples_path is not None
    ):  # same format the package's pass@1 evaluator expects (later, in Docker)
        samples_path.parent.mkdir(parents=True, exist_ok=True)
        with samples_path.open("w") as f:
            for t, c in zip(task_ids, completions):
                f.write(json.dumps({"task_id": t, "completion": c.split("\n", 1)[0] + "\n"}) + "\n")

    return {
        "benchmark": "humaneval-single-line-fim",
        "n": len(task_ids),
        "exact_match": sum(hits) / len(hits),
    }

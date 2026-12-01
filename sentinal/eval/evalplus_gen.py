"""Generate HumanEval+ / MBPP+ completions with any Completer, in EvalPlus's samples format.

Scoring runs in EvalPlus's Docker image, so model-written code never executes on the host.
"""

from __future__ import annotations

import json
from pathlib import Path

# Same stop strings EvalPlus uses for base models: cut the completion where the function ends.
STOPS = [
    "\nif __name__",
    "\ndef main(",
    "\nprint(",
    "\ndef ",
    "\nclass ",
    "\nimport ",
    "\nfrom ",
    "\nassert ",
]


def truncate(text: str) -> str:
    cut = min((i for s in STOPS if (i := text.find(s)) != -1), default=len(text))
    return text[:cut]


def load_problems(dataset: str) -> dict:
    from evalplus.data import get_human_eval_plus, get_mbpp_plus

    return get_human_eval_plus() if dataset == "humaneval" else get_mbpp_plus()


def generate_samples(
    completer, dataset: str, out_path: Path, limit: int | None = None, max_new_tokens: int = 512
) -> int:
    problems = load_problems(dataset)
    task_ids = list(problems)[:limit] if limit else list(problems)
    prompts = [problems[t]["prompt"] for t in task_ids]
    outs = completer.complete(prompts, max_new_tokens=max_new_tokens)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for t, p, o in zip(task_ids, prompts, outs):
            f.write(json.dumps({"task_id": t, "solution": p + truncate(o)}) + "\n")
    return len(task_ids)

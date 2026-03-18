#!/usr/bin/env python3
"""Generate Q few-shot exemplars (simple random sampling across the full training set)."""

from __future__ import annotations

import argparse
import json
import random
import re

from datasets import load_dataset

from sft_python_q_problems import _clean_problem_description

STARTER_PATTERN = re.compile(
    r"\n+\s*Use the following starter code to write the solution to the problem and enclose your code within delimiters\.\s*\n+```python\n.*?```\n*(?:- .*\n?)*",
    re.DOTALL,
)

RAW_PROMPT_TEMPLATE = """Write a Q solve function that solves the following problem:\n\n{problem_description}\n\nYou must implement a function called 'solve' that accepts the arguments specified in the problem description. The function should return the correct output for the given inputs.\n\nOutput ONLY the Q solve function inside a single fenced code block. Do not include any other text, explanations, or test harnesses.\n\nExample format:\n```q\nsolve:{{[args] // your implementation here}}\n```\n"""
INSTRUCTION_PREFIX = "Write a Q solve function that solves the following problem:"
FOOTER_MARKER = "You must implement a function called 'solve'"


def _strip_starter_block(text: str) -> str:
    if not text:
        return ""
    return re.sub(STARTER_PATTERN, "", text).rstrip()


def _strip_instruction_wrappers(text: str) -> str:
    if not text:
        return ""
    result = text.strip()
    if result.startswith(INSTRUCTION_PREFIX):
        result = result[len(INSTRUCTION_PREFIX) :].lstrip()
    footer_idx = result.find(FOOTER_MARKER)
    if footer_idx != -1:
        result = result[:footer_idx].rstrip()
    return result


def _build_raw_prompt(problem_description: str) -> str:
    if not problem_description:
        return ""
    return RAW_PROMPT_TEMPLATE.format(problem_description=problem_description.strip())


def _prepare_examples(dataset_split):
    examples = []
    for row in dataset_split:
        question = _clean_problem_description(row.get("problem_description", "") or "")
        question = _strip_starter_block(question)
        question = _strip_instruction_wrappers(question)
        if not question:
            continue

        answer = (row.get("q_solution") or "").strip()
        if not answer:
            continue

        tags = row.get("tags") or []
        if not isinstance(tags, list):
            continue

        raw_prompt = _build_raw_prompt(question)
        if not raw_prompt:
            continue

        examples.append({"question": raw_prompt, "answer": f"```q\n{answer}\n```", "tags": tags})
    return examples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample Q few-shot examples uniformly at random.")
    parser.add_argument(
        "--output_path",
        type=str,
        default="qprog_fewshots.json",
        help="Where to write the few-shot JSON file.",
    )
    parser.add_argument(
        "--num_examples",
        type=int,
        default=50,
        help="How many examples to sample (capped by dataset size).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for sampling.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    dataset = load_dataset("morganstanley/sft-python-q-problems", split="train")
    examples = _prepare_examples(dataset)
    if not examples:
        raise ValueError("No valid examples found in the dataset.")

    sample_size = min(args.num_examples, len(examples))
    selected = random.sample(examples, sample_size)

    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(selected, f, ensure_ascii=False, indent=2)

    print(f"Wrote {len(selected)} few-shot examples to {args.output_path}")


if __name__ == "__main__":
    main()

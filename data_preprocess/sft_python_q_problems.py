"""Preprocess the morganstanley/sft-python-q-problems dataset to parquet format."""

import os
import argparse
import datasets

from verl.utils.hdfs_io import copy, makedirs


def _clean_problem_description(problem_description: str) -> str:
    """Normalize problem description to match few-shot prompt style."""
    if not problem_description:
        return ""

    text = problem_description

    # Replace original header with Q-style header but keep the question body.
    question_marker = "### Question:"
    idx = text.find(question_marker)
    if idx != -1:
        after = text[idx + len(question_marker) :]
        text = after

    # Drop the starter-code / Python-format block and everything after it.
    format_marker = (
        "Format: You will use the following starter code to write the solution to the problem and enclose your code within delimiters."
    )
    alt_format_marker = (
        "### Format: You will use the following starter code to write the solution to the problem and enclose your code within delimiters."
    )
    for marker in (format_marker, alt_format_marker):
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx].rstrip()
            break

    # Strip trailing blank lines and a dangling "###" footer if present.
    lines = text.splitlines()

    footer = (
        "NOTE: This problem is described for Python, but your task is to implement it in Q programming language. "
        "Q is a vector programming language developed by Kx Systems, designed for high-performance data analysis and "
        "time-series processing with a concise, functional syntax."
    )
    lines = [line for line in lines if line.strip() != footer.strip()]

    while lines and not lines[-1].strip():
        lines.pop()
    if lines and lines[-1].strip() == "###":
        lines.pop()
        while lines and not lines[-1].strip():
            lines.pop()

    text = "\n".join(lines)

    return text


def make_map_fn(split: str, data_source: str):
    def process_fn(example, idx):
        problem_id = example.get("problem_id")
        problem_name = example.get("problem_name")
        leetcode_id = example.get("leetcode_id")
        difficulty = example.get("difficulty")
        tags = example.get("tags")
        problem_description = example.get("problem_description")
        python_solution = example.get("python_solution")
        q_solution = example.get("q_solution")
        test_cases = example.get("test_cases", [])
        metadata = example.get("metadata", {})

        cleaned_description = _clean_problem_description(problem_description or "")

        prompt_text = cleaned_description

        data = {
            "data_source": data_source,
            "prompt": [
                {
                    "role": "user",
                    "content": prompt_text,
                }
            ],
            "ability": "code_translation_q",
            "reward_model": {
                "style": "rule",
                "ground_truth": {
                    "ground_truth_q": q_solution,
                    "ground_truth_python": python_solution,
                    "test_cases": test_cases,
                },
                "ground_truth_q": q_solution,
                "ground_truth_python": python_solution,
                "test_cases": test_cases,
            },
            "extra_info": {
                "split": split,
                "index": idx,
                "problem_id": problem_id,
                "problem_name": problem_name,
                "leetcode_id": leetcode_id,
                "difficulty": difficulty,
                "tags": tags,
                "metadata": metadata,
            },
        }
        return data

    return process_fn


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_dir", default="~/data/sft_python_q_problems")
    parser.add_argument("--hdfs_dir", default=None)

    args = parser.parse_args()

    data_source = "morganstanley/sft-python-q-problems"

    dataset = datasets.load_dataset(data_source)

    local_dir = os.path.expanduser(args.local_dir)
    os.makedirs(local_dir, exist_ok=True)

    for split_name, split_dataset in dataset.items():
        # Keep only Easy problems (uncomment to filter)
        # split_dataset = split_dataset.filter(lambda ex: ex["difficulty"] == "Easy")

        mapped = split_dataset.map(
            function=make_map_fn(split_name, data_source),
            with_indices=True,
        )
        output_path = os.path.join(local_dir, f"{split_name}.parquet")
        mapped.to_parquet(output_path)

    if args.hdfs_dir is not None:
        makedirs(args.hdfs_dir)
        copy(src=local_dir, dst=args.hdfs_dir)



"""Annotate qprog few-shot examples with tags from the main Q dataset.

Usage (from repo root, with venv activated and parquet already generated):

    python3 qprog/data_preprocess/annotate_qprog_fewshots_tags.py \
        --parquet_dir ~/data/sft_python_q_problems \
        --fewshots_path qprog/qprog_fewshots.json

This will:
  1) Load train/test parquet files, collect all unique tags, and print them.
  2) Match each few-shot question to a problem (via the '### Question:' section)
     and add a 'tags' field to the few-shot JSON.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

import pandas as pd

from data_preprocess.sft_python_q_problems import _clean_problem_description


def _question_key_from_text(text: str) -> str:
    """Extract a normalized key from a prompt / question text."""
    if not text:
        return ""
    marker = "### Question:"
    idx = text.find(marker)
    if idx != -1:
        body = text[idx:]
    else:
        body = text
    # Normalize whitespace a bit
    lines = [line.rstrip() for line in body.splitlines()]
    # Drop leading/trailing empty lines
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def build_tag_index(parquet_dir: Path) -> Dict[str, List[str]]:
    """Build a mapping from normalized question text -> tags list."""
    paths = []
    for name in ("train.parquet", "test.parquet"):
        p = parquet_dir / name
        if p.exists():
            paths.append(p)
    if not paths:
        raise FileNotFoundError(f"No parquet files found under {parquet_dir}")

    dfs = [pd.read_parquet(p) for p in paths]
    df = pd.concat(dfs, ignore_index=True)

    index: Dict[str, List[str]] = {}
    for _, row in df.iterrows():
        desc = row.get("problem_description", "") or ""
        cleaned = _clean_problem_description(desc)
        key = _question_key_from_text(cleaned)
        if not key:
            continue
        tags = row.get("tags") or []
        # Ensure list of strings
        if not isinstance(tags, list):
            continue
        index[key] = tags
    return index


def annotate_fewshots(fewshots_path: Path, tag_index: Dict[str, List[str]]) -> List[str]:
    """Annotate few-shot examples with tags, return all unique tags used."""
    with open(fewshots_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    all_tags: set[str] = set()
    for entry in data:
        question = entry.get("question", "")
        key = _question_key_from_text(question)
        tags = tag_index.get(key, [])
        entry["tags"] = tags
        for t in tags:
            all_tags.add(t)

    with open(fewshots_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return sorted(all_tags)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parquet_dir",
        type=str,
        default="~/data/sft_python_q_problems",
        help="Directory containing train.parquet / test.parquet from sft_python_q_problems.py",
    )
    parser.add_argument(
        "--fewshots_path",
        type=str,
        default="qprog/qprog_fewshots.json",
        help="Path to the few-shot JSON file to annotate.",
    )
    args = parser.parse_args()

    parquet_dir = Path(os.path.expanduser(args.parquet_dir))
    fewshots_path = Path(args.fewshots_path)

    tag_index = build_tag_index(parquet_dir)
    all_tags = annotate_fewshots(fewshots_path, tag_index)

    print("All unique tags found in main dataset:")
    for t in all_tags:
        print(f"- {t}")


if __name__ == "__main__":
    main()



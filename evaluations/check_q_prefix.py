#!/usr/bin/env python3
"""Check how many records in a Parquet file already start with the canonical instruction."""

import argparse
import sys
from pathlib import Path

import pandas as pd

PREFIX = "Write a Q solve function"


def extract_question(row):
    # Try common fields
    for key in ("question", "prompt", "problem", "problem_description"):
        if key in row and isinstance(row[key], str) and row[key].strip():
            return row[key]
    # Some datasets store prompt as list of messages
    prompt = row.get("prompt")
    if isinstance(prompt, list) and prompt:
        # Join user messages if they are dicts
        pieces = []
        for msg in prompt:
            if isinstance(msg, dict):
                content = msg.get("content")
                if isinstance(content, str):
                    pieces.append(content)
            elif isinstance(msg, str):
                pieces.append(msg)
        if pieces:
            return "\n".join(pieces)
    return None


def main():
    parser = argparse.ArgumentParser(description="Check fraction of prompts that already start with the canonical Q instruction.")
    parser.add_argument("parquet", type=Path, help="Path to parquet file")
    args = parser.parse_args()

    if not args.parquet.exists():
        print(f"Parquet file not found: {args.parquet}", file=sys.stderr)
        sys.exit(2)

    df = pd.read_parquet(args.parquet)
    total = len(df)
    if total == 0:
        print("File is empty.")
        return

    matches = 0
    missing = 0
    for _, row in df.iterrows():
        question = extract_question(row)
        
        if question is None:
            missing += 1
            continue
        if question.lstrip().startswith(PREFIX):
            matches += 1

    effective_total = total - missing
    fraction = (matches / effective_total) if effective_total else 0.0
    print(f"Total rows: {total}")
    print(f"Rows with usable question/prompt: {effective_total}")
    print(f"Rows starting with '{PREFIX}': {matches}")
    print(f"Fraction: {fraction:.4f}")
    if missing:
        print(f"Rows missing question/prompt: {missing}")


if __name__ == "__main__":
    main()

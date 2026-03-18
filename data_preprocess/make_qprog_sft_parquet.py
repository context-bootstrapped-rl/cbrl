#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def load_json_examples(json_path: Path) -> list[dict]:
    raw = json_path.read_text(encoding="utf-8")
    if json_path.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        records = json.loads(raw)
    if isinstance(records, dict):
        records = records.get("data", [])
    if not isinstance(records, list):
        raise ValueError(f"Expected list of examples in {json_path}, found {type(records)}")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert qprog few-shot JSON to a Parquet file for SFT.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "qprog_fewshots.json",
        help="Path to qprog_fewshots.json (or JSONL) source.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "qprog_fewshots.parquet",
        help="Destination Parquet path.",
    )
    args = parser.parse_args()

    records = load_json_examples(args.input)

    rows = []
    for idx, entry in enumerate(records):
        question_raw = entry.get("question") or entry.get("prompt")
        answer_raw = entry.get("answer") or entry.get("completion")
        if not question_raw or not answer_raw:
            continue
        rows.append({
            "data_source": "qprog_fewshots",
            "prompt": [{"role": "user", "content": question_raw}],
            "ability": "q_programming",
            "reward_model": {"style": "rule", "ground_truth": answer_raw},
            "extra_info": {
                "split": "train",
                "index": idx,
                "answer": answer_raw,
                "question": question_raw,
            },
        })

    if not rows:
        raise ValueError("No valid (question, answer) pairs were found.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, args.output)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()



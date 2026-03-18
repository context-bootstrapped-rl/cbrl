"""Utility to export Sokoban samples into parquet files with a held-out split."""

import argparse
import json
from pathlib import Path
from random import Random
from typing import Iterable, List, Tuple

import reasoning_gym

DATASET_NAME = "sokoban"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Sokoban samples to parquet with a reserved split.")
    parser.add_argument("output_dir", type=Path, help="Directory where parquet files will be written.")
    parser.add_argument("--total-size", type=int, default=20000, help="Total number of samples to generate.")
    parser.add_argument("--reserve-count", type=int, default=20, help="Number of samples to hold out for manual annotation.")
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Seed used for dataset generation and splitting (defaults to the training seed).",
    )
    parser.add_argument("--min-w", type=int, default=6, help="Minimum board width (inclusive).")
    parser.add_argument("--max-w", type=int, default=10, help="Maximum board width (inclusive).")
    parser.add_argument("--min-h", type=int, default=6, help="Minimum board height (inclusive).")
    parser.add_argument("--max-h", type=int, default=10, help="Maximum board height (inclusive).")
    parser.add_argument("--min-boxes", type=int, default=4, help="Minimum number of boxes.")
    parser.add_argument("--max-boxes", type=int, default=10, help="Maximum number of boxes.")
    parser.add_argument("--max-depth", type=int, default=80, help="Maximum search depth.")
    parser.add_argument(
        "--train-filename",
        type=str,
        default="train.parquet",
        help="Filename for the training parquet file.",
    )
    parser.add_argument(
        "--train-json-filename",
        type=str,
        default="train.json",
        help="Filename for the training data saved as JSON.",
    )
    parser.add_argument(
        "--reserved-filename",
        type=str,
        default="reserved_samples.jsonl",
        help="Filename for reserved samples (JSONL for easier annotation).",
    )
    return parser.parse_args()


def _rows_from_entries(entries: Iterable[dict]) -> List[dict]:
    rows: List[dict] = []
    for idx, entry in enumerate(entries):
        rows.append(
            {
                "id": idx,
                "prompt": entry["question"],
                "answer": entry["answer"],
                "metadata_json": json.dumps(entry.get("metadata", {}), ensure_ascii=True),
            }
        )
    return rows


def _write_parquet(rows: List[dict], path: Path) -> None:
    if not rows:
        raise ValueError("Attempting to write an empty parquet file.")

    try:
        import pandas as pd
    except ImportError as exc:  # pragma: no cover - informative failure for missing dependency
        raise RuntimeError(
            "Writing parquet requires pandas (and pyarrow or fastparquet). Please install them first."
        ) from exc

    df = pd.DataFrame(rows)
    df.to_parquet(path, index=False)


def _write_jsonl(entries: Iterable[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as fout:
        for entry in entries:
            fout.write(json.dumps(entry, ensure_ascii=True) + "\n")


def _write_json(entries: Iterable[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8") as fout:
        json.dump(list(entries), fout, ensure_ascii=True, indent=2)


def _generate_dataset(
    *,
    total_size: int,
    seed: int,
    min_w: int,
    max_w: int,
    min_h: int,
    max_h: int,
    min_boxes: int,
    max_boxes: int,
    max_depth: int,
) -> List[dict]:
    dataset = reasoning_gym.create_dataset(
        DATASET_NAME,
        size=total_size,
        seed=seed,
        min_w=min_w,
        max_w=max_w,
        min_h=min_h,
        max_h=max_h,
        min_boxes=min_boxes,
        max_boxes=max_boxes,
        max_depth=max_depth,
    )
    return list(dataset)


def _split_entries(entries: List[dict], reserve_count: int, seed: int) -> Tuple[List[dict], List[dict]]:
    if reserve_count < 0:
        raise ValueError("reserve_count must be non-negative")
    if reserve_count > len(entries):
        raise ValueError("reserve_count cannot exceed the number of generated entries")

    indices = list(range(len(entries)))

    rng = Random(seed)
    rng.shuffle(indices)

    reserved_indices = set(indices[:reserve_count])

    train_entries = [entries[i] for i in range(len(entries)) if i not in reserved_indices]
    reserved_entries = [entries[i] for i in indices[:reserve_count]]
    return train_entries, reserved_entries


def main() -> None:
    args = parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    entries = _generate_dataset(
        total_size=args.total_size,
        seed=args.seed,
        min_w=args.min_w,
        max_w=args.max_w,
        min_h=args.min_h,
        max_h=args.max_h,
        min_boxes=args.min_boxes,
        max_boxes=args.max_boxes,
        max_depth=args.max_depth,
    )

    train_entries, reserved_entries = _split_entries(entries, args.reserve_count, args.seed)

    train_rows = _rows_from_entries(train_entries)
    _write_parquet(train_rows, args.output_dir / args.train_filename)
    _write_json(train_entries, args.output_dir / args.train_json_filename)

    if reserved_entries:
        reserved_path = args.output_dir / args.reserved_filename
        _write_jsonl(reserved_entries, reserved_path)

    print(
        f"Export complete. Training rows: {len(train_rows)}, reserved rows: {len(reserved_entries)}."
    )


if __name__ == "__main__":
    main()


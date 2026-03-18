"""Utility to export Maze samples into parquet files with a held-out split for annotation."""

import argparse
import json
from pathlib import Path
from random import Random
from typing import Iterable, List, Tuple

import reasoning_gym

DATASET_NAME = "maze"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Maze samples to parquet with a reserved split.")
    parser.add_argument("output_dir", type=Path, help="Directory where parquet files will be written.")
    parser.add_argument("--total-size", type=int, default=20000, help="Total number of samples to generate.")
    parser.add_argument("--reserve-count", type=int, default=20, help="Number of samples to hold out for annotation.")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed used for dataset generation and splitting (defaults to the training seed).",
    )
    parser.add_argument("--min-dist", type=int, default=5, help="Minimum shortest-path distance.")
    parser.add_argument("--max-dist", type=int, default=12, help="Maximum shortest-path distance.")
    parser.add_argument("--min-grid-size", type=int, default=5, help="Minimum maze grid size.")
    parser.add_argument("--max-grid-size", type=int, default=12, help="Maximum maze grid size.")
    parser.add_argument(
        "--prob-path",
        type=float,
        default=0.7,
        help="Probability that an interior cell is carved as a path (controls maze density).",
    )
    parser.add_argument(
        "--num-retries",
        type=int,
        default=1000,
        help="How many attempts to make when searching for a maze that matches the distance constraints.",
    )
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
    min_dist: int,
    max_dist: int,
    min_grid_size: int,
    max_grid_size: int,
    prob_path: float,
    num_retries: int,
) -> List[dict]:
    dataset = reasoning_gym.create_dataset(
        DATASET_NAME,
        size=total_size,
        seed=seed,
        min_dist=min_dist,
        max_dist=max_dist,
        min_grid_size=min_grid_size,
        max_grid_size=max_grid_size,
    )
    # Override stochastic parameters exposed on the dataset (these are not part of MazeConfig)
    if hasattr(dataset, "prob_path"):
        dataset.prob_path = prob_path
    if hasattr(dataset, "num_retries"):
        dataset.num_retries = num_retries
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
        min_dist=args.min_dist,
        max_dist=args.max_dist,
        min_grid_size=args.min_grid_size,
        max_grid_size=args.max_grid_size,
        prob_path=args.prob_path,
        num_retries=args.num_retries,
    )

    train_entries, reserved_entries = _split_entries(entries, args.reserve_count, args.seed)

    train_rows = _rows_from_entries(train_entries)
    _write_parquet(train_rows, args.output_dir / args.train_filename)
    _write_json(train_entries, args.output_dir / args.train_json_filename)

    if reserved_entries:
        reserved_path = args.output_dir / args.reserved_filename
        _write_jsonl(reserved_entries, reserved_path)

    print(f"Export complete. Training rows: {len(train_rows)}, reserved rows: {len(reserved_entries)}.")


if __name__ == "__main__":
    main()

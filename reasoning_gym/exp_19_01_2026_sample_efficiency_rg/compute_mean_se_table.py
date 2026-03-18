#!/usr/bin/env python3
"""
Generate a markdown table of mean ± SE from a result_file_mappings.json and a key.

Usage:
  python compute_mean_se_table.py --mapping /path/to/result_file_mappings.json --key sample_efficiency_exps
"""

import argparse
import json
import math
import os
from collections import defaultdict


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mapping", required=True, help="Path to result_file_mappings.json")
    parser.add_argument("--key", required=True, help="Experiment key in the mapping file")
    return parser.parse_args()


def load_mapping(path, key):
    with open(path, "r") as f:
        data = json.load(f)
    if key not in data:
        raise KeyError(f"Key '{key}' not found in {path}. Available: {list(data.keys())}")
    return data[key]


def compute_mean_se(result_path):
    with open(result_path, "r") as f:
        data = json.load(f)

    run_sums = []
    run_counts = []

    for cat in data.get("categories", []):
        for ds in cat.get("datasets", []):
            for item in ds.get("results", []):
                for i, comp in enumerate(item.get("completions", [])):
                    score = comp.get("score")
                    if score is None:
                        continue
                    while len(run_sums) <= i:
                        run_sums.append(0.0)
                        run_counts.append(0)
                    run_sums[i] += float(score)
                    run_counts[i] += 1

    run_means = [s / c for s, c in zip(run_sums, run_counts) if c > 0]
    if not run_means:
        return None

    mean = sum(run_means) / len(run_means)
    if len(run_means) > 1:
        variance = sum((x - mean) ** 2 for x in run_means) / (len(run_means) - 1)
        se = math.sqrt(variance) / math.sqrt(len(run_means))
    else:
        se = 0.0
    return mean, se


def parse_exp_name(exp_name):
    parts = exp_name.split("_")
    if len(parts) < 3:
        return None
    model = parts[0]
    method = parts[-2]
    last = parts[-1]
    steps = last if last.isdigit() else None
    if steps:
        env = "_".join(parts[1:-2])
    else:
        env = "_".join(parts[1:-1])
    return model, env, method, steps


def fmt_mean_se(val):
    if val is None:
        return "N/A"
    mean, se = val
    return f"{mean:.2f} +/- {se:.2f}"


def main():
    args = parse_args()
    mapping = load_mapping(args.mapping, args.key)

    results = {}
    for exp, path in mapping.items():
        if not path or not os.path.exists(path):
            results[exp] = None
            continue
        results[exp] = compute_mean_se(path)

    rows = []
    has_steps = False
    for exp, val in results.items():
        parsed = parse_exp_name(exp)
        if not parsed:
            continue
        model, env, method, steps = parsed
        if steps:
            has_steps = True
        rows.append((model, env, method, steps, val))

    if not rows:
        print("No valid experiments found.")
        return

    # Order environments
    preferred_envs = ["arc1d", "word_sorting", "puzzle24", "spell_backward", "manipulate_matrix"]
    env_order = {e: i for i, e in enumerate(preferred_envs)}

    def sort_key(r):
        model, env, method, steps, _ = r
        env_rank = env_order.get(env, 999)
        step_rank = int(steps) if steps else 0
        method_rank = 0 if method == "baseline" else 1
        return (model, env_rank, env, step_rank, method_rank)

    rows.sort(key=sort_key)

    # Print markdown
    if has_steps:
        print("| model | env | method | steps | mean +/- se |")
        print("|---|---|---|---|---|")
        for model, env, method, steps, val in rows:
            print(f"| {model} | {env} | {method} | {steps} | {fmt_mean_se(val)} |")
    else:
        print("| model | env | method | mean +/- se |")
        print("|---|---|---|---|")
        for model, env, method, _, val in rows:
            print(f"| {model} | {env} | {method} | {fmt_mean_se(val)} |")


if __name__ == "__main__":
    main()

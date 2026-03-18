#!/usr/bin/env python3
"""Eval script that replicates verl's exact prompt format.

verl's SingleTurnAgentLoop does:
    messages = list(kwargs["raw_prompt"])   # messages list from parquet
    prompt_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True)

So the correct eval prompt is: apply the chat template directly to the raw messages
from the parquet, with NO system prompt and NO instruction rewrapping added.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import sys

import pyarrow.parquet as pq
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from q_reward import _extract_q_code, _run_q_script, _has_q_error  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run k stochastic trials per qprog test problem using verl's exact prompt format.")
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path.home() / "data" / "sft_python_q_problems" / "test.parquet",
        help="Parquet file containing qprog evaluation problems.",
    )
    parser.add_argument("--model-path", type=str, required=True, help="Path to the HF checkpoint (converted from FSDP).")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON file for all trial data.")
    parser.add_argument("--trials", type=int, default=5, help="Number of generations per problem.")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--difficulty",
        type=str,
        default="easy",
        help="Difficulty filter (e.g., 'easy'). Use 'all' to include every problem.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of problems.")
    parser.add_argument("--eval-workers", type=int, default=16, help="Number of parallel workers for Q evaluation.")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85, help="GPU memory utilization for vLLM.")
    parser.add_argument("--max-num-seqs", type=int, default=256, help="Max number of sequences for vLLM warmup.")
    return parser.parse_args()


def load_dataset(parquet_path: Path, difficulty_filter: str | None = "easy") -> list[dict]:
    table = pq.read_table(parquet_path)
    rows = table.to_pylist()
    cleaned: list[dict] = []
    for rec in rows:
        extra = rec.get("extra_info") or {}
        difficulty = (extra.get("difficulty") or "").strip()
        if (
            difficulty_filter
            and difficulty_filter.lower() != "all"
            and difficulty
            and difficulty.lower() != difficulty_filter.lower()
        ):
            continue
        reward = rec.get("reward_model") or {}
        cleaned.append(
            {
                "prompt": list(rec["prompt"]),
                "tags": [str(t) for t in (rec.get("tags") or [])],
                "test_cases": reward.get("test_cases") or extra.get("test_cases") or [],
                "extra_info": extra,
            }
        )
    return cleaned


def build_prompt(chat_prompt: list[dict], tokenizer) -> str:
    """Apply chat template directly to parquet messages, exactly as verl does.

    No system prompt is added, no question rewrapping. The messages list from
    the parquet (e.g. [{"role": "user", "content": "<raw problem>"}]) is passed
    straight to apply_chat_template with add_generation_prompt=True.
    """
    return tokenizer.apply_chat_template(
        chat_prompt,
        tokenize=False,
        add_generation_prompt=True,
    )


def evaluate_solution(solution: str, record: dict) -> dict:
    test_cases = record["test_cases"]
    total = len(test_cases)
    if total == 0:
        return {"valid_q": False, "tests_passed": 0, "total_tests": 0}
    q_code = _extract_q_code(solution)
    script_parts = [q_code, ""]
    for tc in test_cases:
        script_parts.append(tc.get("q_test_code", ""))
    script = "\n".join(script_parts) + "\n"
    completed = _run_q_script(script)
    valid_q = completed.returncode == 0 and not _has_q_error(completed.stderr)
    if not valid_q:
        return {"valid_q": False, "tests_passed": 0, "total_tests": total}
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if len(lines) < total:
        return {"valid_q": True, "tests_passed": 0, "total_tests": total}
    outputs = lines[-total:]
    passed = 0
    for out, tc in zip(outputs, test_cases):
        expected = str(tc.get("q_expected_output", "")).strip()
        if out == expected:
            passed += 1
    return {"valid_q": True, "tests_passed": passed, "total_tests": total}


def pass_at_k(num_samples: int, success: int, k: int) -> float:
    if k > num_samples or success == 0:
        return 0.0
    inner = 1.0
    for i in range(k):
        inner *= (num_samples - success - i) / (num_samples - i)
    return 1.0 - inner


def main() -> None:
    args = parse_args()
    records = load_dataset(args.parquet, args.difficulty)
    if args.limit:
        records = records[: args.limit]

    print("Prompt format: verl_chat_template (apply_chat_template directly on parquet messages, no system prompt)")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.max_num_seqs,
    )
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        n=args.trials,
        seed=args.seed,
    )

    prompts = [build_prompt(r["prompt"], tokenizer) for r in records]
    all_outputs = llm.generate(prompts, sampling_params, use_tqdm=True)

    # Flatten all (completion, record, problem_idx, trial_idx) for parallel eval
    eval_tasks = []
    for prob_idx, (record, output) in enumerate(zip(records, all_outputs)):
        for trial_idx, choice in enumerate(output.outputs):
            eval_tasks.append((choice.text, record, prob_idx, trial_idx))

    def eval_task(task):
        completion, record, prob_idx, trial_idx = task
        result = evaluate_solution(completion, record)
        return (prob_idx, trial_idx, completion, result)

    print(f"Evaluating {len(eval_tasks)} completions with {args.eval_workers} workers...")
    with ThreadPoolExecutor(max_workers=args.eval_workers) as pool:
        eval_results = list(tqdm(pool.map(eval_task, eval_tasks), total=len(eval_tasks), desc="Q evaluation"))

    # Reorganize results by problem
    problem_trials: dict[int, list] = {i: [] for i in range(len(records))}
    for prob_idx, trial_idx, completion, result in eval_results:
        problem_trials[prob_idx].append((trial_idx, completion, result))

    problems_payload: list[dict] = []
    success_counts: list[int] = []
    validity_flags: list[int] = []
    pass_fractions: list[float] = []

    for idx, record in enumerate(records):
        trials = sorted(problem_trials[idx], key=lambda x: x[0])
        trial_entries = []
        solved = 0
        for trial_idx, completion, eval_result in trials:
            valid_q = eval_result["valid_q"]
            tests_passed = eval_result["tests_passed"]
            total_tests = eval_result["total_tests"]
            solved += int(total_tests > 0 and tests_passed == total_tests)
            validity_flags.append(int(valid_q))
            pass_fractions.append((tests_passed / total_tests) if total_tests else 0.0)
            trial_entries.append(
                {
                    "completion": completion,
                    "valid_q": valid_q,
                    "tests_passed": tests_passed,
                    "total_tests": total_tests,
                }
            )
        success_counts.append(solved)
        problems_payload.append(
            {
                "index": idx,
                "problem_id": record["extra_info"].get("problem_id"),
                "prompt": prompts[idx],
                "trials": trial_entries,
            }
        )

    metadata = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "model_path": args.model_path,
        "parquet": str(args.parquet),
        "num_problems": len(problems_payload),
        "trials_per_problem": args.trials,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "difficulty_filter": args.difficulty,
        "prompt_format": "verl_chat_template",
    }
    aggregates = {
        "valid_q_rate": sum(validity_flags) / len(validity_flags) if validity_flags else 0.0,
        "avg_test_pass_fraction": sum(pass_fractions) / len(pass_fractions) if pass_fractions else 0.0,
    }
    if success_counts:
        for k in (1, 5, 10):
            if args.trials >= k:
                per_problem = [pass_at_k(args.trials, count, k) for count in success_counts]
                aggregates[f"pass_at_{k}"] = sum(per_problem) / len(per_problem)

    payload = {"metadata": metadata, "aggregates": aggregates, "problems": problems_payload}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(aggregates, indent=2))


if __name__ == "__main__":
    main()

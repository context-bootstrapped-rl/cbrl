#!/usr/bin/env python3

import argparse
import json
import random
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

RAW_PROMPT_TEMPLATE = """Write a Q solve function that solves the following problem:\n\n{problem_description}\n\nYou must implement a function called 'solve' that accepts the arguments specified in the problem description. The function should return the correct output for the given inputs.\n\nOutput ONLY the Q solve function implementation. Do not include any other text, explanations, or test harnesses.\n\nExample format:\nsolve:{{[args] // your implementation here}}\n"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pass@k evaluation with tag-matched few-shot injection."
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        default=Path.home() / "data" / "sft_python_q_problems" / "test.parquet",
        help="Parquet file containing qprog evaluation problems.",
    )
    parser.add_argument("--model-path", type=str, required=True, help="Path to the HF checkpoint (converted from FSDP).")
    parser.add_argument("--output", type=Path, required=True, help="Destination JSON file for all trial data.")
    parser.add_argument(
        "--fewshots",
        type=Path,
        required=True,
        help="Few-shot JSON file with question/answer (+optional tags/reasoning).",
    )
    parser.add_argument("--num-shots", type=int, default=3, help="How many few-shot exemplars to prepend.")
    parser.add_argument("--fewshot-seed", type=int, default=0, help="Sampling seed for few-shot selection.")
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
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument(
        "--use-chat-template", action="store_true", default=True, help="Use tokenizer's chat template (default)"
    )
    prompt_group.add_argument("--no-chat-template", action="store_true", help="Use plain text format without system prompt")
    prompt_group.add_argument("--raw-prompt", action="store_true", help="Use completely raw prompt (RAW_PROMPT_TEMPLATE).")
    parser.add_argument(
        "--use-reasoning-format",
        action="store_true",
        default=False,
        help="Use reasoning/answer format with <reasoning> and <answer> tags.",
    )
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


def load_fewshot_examples(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    valid = []
    for entry in data:
        q = (entry.get("question") or entry.get("prompt") or "").strip()
        a = (entry.get("answer") or entry.get("completion") or "").strip()
        if q and a:
            valid.append(
                {
                    "question": q,
                    "answer": a,
                    "reasoning": (entry.get("reasoning") or "").strip(),
                    "tags": entry.get("tags") or [],
                }
            )
    if not valid:
        raise ValueError(f"No valid few-shot entries found in {path}")
    return valid


def create_system_prompt() -> str:
    return """You are an expert Q language programmer. Your task is to write correct Q code that solves the given programming problem.

Always provide complete, runnable Q code that solves the problem correctly."""


def _extract_problem_description(chat_prompt: list[dict]) -> str:
    question_parts = []
    for turn in chat_prompt:
        if isinstance(turn, dict) and turn.get("role") == "user":
            question_parts.append(turn.get("content", ""))
    return "\n\n".join(part.strip() for part in question_parts if part and part.strip()).strip()


def _format_question(problem_description: str, *, raw_prompt: bool, use_reasoning_format: bool) -> str:
    if raw_prompt:
        return RAW_PROMPT_TEMPLATE.format(problem_description=problem_description)
    if use_reasoning_format:
        return f"""Write a Q solve function that solves the following problem. Use a structured approach with reasoning and answer.

Problem:
{problem_description}

Please provide your response in this format:
<reasoning>
[Your step-by-step reasoning about how to solve this problem]
</reasoning>

<answer>
[Your Q solve function code]
</answer>

Make sure your Q solve function is complete and executable."""
    return f"""Write a Q solve function that solves the following problem:

{problem_description}

Output ONLY the Q solve function. Do not include any other text, explanations, or a test harness."""


def _clean_injection_question(question: str) -> str:
    prefixes_to_strip = [
        "Write a Q solve function that solves the following problem:\n\n### Question:\n",
        "Write a Q solve function that solves the following problem:\n\n### Question:",
        "Write a Q solve function that solves the following problem:\n### Question:\n",
        "Write a Q solve function that solves the following problem:\n### Question:",
        "### Question:\n",
        "### Question:",
    ]
    for prefix in prefixes_to_strip:
        if question.startswith(prefix):
            return question[len(prefix) :].lstrip()
    return question


def _record_tag_set(record: dict) -> set[str] | None:
    extra_info = record.get("extra_info") or {}
    tags_val = extra_info.get("tags")
    if tags_val is None:
        tags_val = record.get("tags")
    if tags_val is None:
        return None
    try:
        current_tags = list(tags_val)
    except TypeError:
        current_tags = [tags_val]
    tag_set = {str(t) for t in current_tags} if current_tags else None
    return tag_set


def _select_fewshot_pairs(
    record: dict,
    examples: list[dict],
    num_shots: int,
    rng: random.Random,
) -> list[tuple[str, str]]:
    population = examples
    required_tags = _record_tag_set(record)
    if required_tags:
        filtered = []
        for entry in population:
            tags = entry.get("tags") or []
            if any(t in required_tags for t in tags):
                filtered.append(entry)
        population = filtered
    count = min(num_shots, len(population))
    if count == 0:
        return []
    selected = rng.sample(population, count)
    pairs: list[tuple[str, str]] = []
    for entry in selected:
        question = _clean_injection_question(entry.get("question", ""))
        answer = entry.get("answer", "")
        reasoning = entry.get("reasoning", None)
        if reasoning:
            assistant_response = f"<think>{reasoning}</think>\n<answer>{answer}</answer>"
        else:
            assistant_response = answer
        pairs.append((question, assistant_response))
    return pairs


def build_prompt(
    chat_prompt: list[dict],
    tokenizer,
    fewshot_pairs: list[tuple[str, str]],
    *,
    use_chat_template: bool,
    use_reasoning_format: bool,
    raw_prompt: bool,
) -> str:
    problem_description = _extract_problem_description(chat_prompt)
    question_text = _format_question(problem_description, raw_prompt=raw_prompt, use_reasoning_format=use_reasoning_format)

    if use_chat_template:
        system_prompt = create_system_prompt()
        messages = [{"role": "system", "content": system_prompt}]
        for q_text, a_text in fewshot_pairs:
            messages.append({"role": "user", "content": q_text})
            messages.append({"role": "assistant", "content": a_text})
        messages.append({"role": "user", "content": question_text})
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    blocks: list[str] = []
    for q_text, a_text in fewshot_pairs:
        if q_text.strip():
            blocks.append(q_text.strip())
        if a_text.strip():
            blocks.append(a_text.strip())
    blocks.append(question_text)
    return "\n\n".join(blocks)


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

    fewshot_examples = load_fewshot_examples(args.fewshots)
    fewshot_rng = random.Random(args.fewshot_seed)

    raw_prompt = getattr(args, "raw_prompt", False)
    use_chat_template = not args.no_chat_template and not raw_prompt
    use_reasoning_format = args.use_reasoning_format

    if raw_prompt:
        format_desc = "raw prompt (with tag-matched few-shot prefixes)"
    elif use_chat_template:
        format_desc = "chat template"
    else:
        format_desc = "plain text"
    if use_reasoning_format:
        format_desc += " + reasoning format"
    print(f"Prompt format: {format_desc}")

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
    prompts = []
    per_problem_shots = []
    for r in records:
        fewshot_pairs = _select_fewshot_pairs(r, fewshot_examples, args.num_shots, fewshot_rng)
        per_problem_shots.append(len(fewshot_pairs))
        prompts.append(
            build_prompt(
                r["prompt"],
                tokenizer,
                fewshot_pairs,
                use_chat_template=use_chat_template,
                use_reasoning_format=use_reasoning_format,
                raw_prompt=raw_prompt,
            )
        )

    all_outputs = llm.generate(prompts, sampling_params, use_tqdm=True)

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
                "num_shots": per_problem_shots[idx],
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
        "prompt_format": "raw_prompt" if raw_prompt else ("chat_template" if use_chat_template else "plain_text"),
        "use_reasoning_format": use_reasoning_format,
        "fewshots_path": str(args.fewshots),
        "num_shots_requested": args.num_shots,
        "fewshot_seed": args.fewshot_seed,
        "tag_matching": True,
        "avg_shots_used": (sum(per_problem_shots) / len(per_problem_shots)) if per_problem_shots else 0.0,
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

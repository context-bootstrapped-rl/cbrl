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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run k stochastic trials per qprog test problem and save raw results.")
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
    # Prompt formatting options
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument("--use-chat-template", action="store_true", default=True,
                              help="Use tokenizer's chat template (default)")
    prompt_group.add_argument("--no-chat-template", action="store_true",
                              help="Use plain text format: ### Question: ... ### Answer")
    prompt_group.add_argument("--raw-prompt", action="store_true",
                              help="Use completely raw prompt without any special tokens, chat template, or system prompt")
    parser.add_argument("--use-reasoning-format", action="store_true", default=False,
                        help="Use reasoning/answer format with <reasoning> and <answer> tags (compatible with RL training prompt)")
    # Few-shot injection options
    parser.add_argument("--fewshot-json", type=Path, default=None,
                        help="Path to JSON file with few-shot examples (same format as training qprog_fewshots.json)")
    parser.add_argument("--num-fewshots", type=int, default=2,
                        help="Number of few-shot examples to prepend to each prompt (default: 2)")
    parser.add_argument("--fewshot-seed", type=int, default=42,
                        help="Random seed for few-shot example selection (default: 42)")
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


RAW_INSTRUCTION_WRAPPER = (
    "Write a Q solve function that solves the following problem:\n\n"
    "{problem}\n\n"
    "You must implement a function called 'solve' that accepts the arguments specified "
    "in the problem description. The function should return the correct output for the given inputs.\n\n"
    "Output ONLY the Q solve function implementation. Do not include any other text, "
    "explanations, or test harnesses.\n\n"
    "Example format:\nsolve:{{[args] // your implementation here}}\n"
)


def _clean_injection_question(question: str) -> str:
    """Strip redundant prefixes and boilerplate from fewshot questions (matches training code)."""
    import re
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
            question = question[len(prefix):].lstrip()
            break
    boilerplate_pattern1 = (
        r"You will use the following starter code to write the solution to the problem "
        r"and enclose your code within delimiters\.\s*"
        r"(```python\s*)?def solve\([^)]*\)[^\n]*\n?(```\s*)?"
        r"- Use the same solve function approach and equivalent logic\s*"
        r"- Follow Q syntax and conventions\s*"
        r"- Your Q implementation should have the same function signature and return the same results\s*"
        r"- Use Q data structures and operations that are equivalent to the Python version\s*"
    )
    question = re.sub(boilerplate_pattern1, "", question, flags=re.DOTALL)
    boilerplate_pattern2 = (
        r"\n+def solve\([^)]*\)[^\n]*\n+"
        r"- Use the same solve function approach and equivalent logic\s*"
        r"- Follow Q syntax and conventions\s*"
        r"- Your Q implementation should have the same function signature and return the same results\s*"
        r"- Use Q data structures and operations that are equivalent to the Python version\s*"
    )
    question = re.sub(boilerplate_pattern2, "\n\n", question, flags=re.DOTALL)
    question = re.sub(
        r"You will use the following starter code to write the solution to the problem "
        r"and enclose your code within delimiters\.\s*",
        "",
        question
    )
    return question.strip()


def build_fewshot_prefix(fewshot_examples: list[dict], num_fewshots: int, seed: int = 42,
                         raw_prompt: bool = False, tags: set[str] | None = None) -> str:
    """Build a few-shot prefix string from example dicts, matching the training injection format.

    If tags are provided, filters examples to those sharing at least one tag with the problem
    (same behavior as training).
    """
    if not fewshot_examples or num_fewshots <= 0:
        return ""
    rng = random.Random(seed)
    population = fewshot_examples
    if tags:
        filtered = [e for e in population if any(t in tags for t in (e.get("tags") or []))]
        if filtered:
            population = filtered
    selected = rng.sample(population, min(num_fewshots, len(population)))
    parts = []
    for entry in selected:
        q = _clean_injection_question(entry.get("question", ""))
        if raw_prompt:
            q = RAW_INSTRUCTION_WRAPPER.format(problem=q)
        a = entry.get("answer", "")
        reasoning = entry.get("reasoning", None)
        assistant_response = f"<think>{reasoning}</think>\n<answer>{a}</answer>" if reasoning else a
        parts.append(q)
        parts.append(assistant_response + "\n\n")
    return "".join(parts)


def create_system_prompt() -> str:
    """Create system prompt for Q language training."""
    return """You are an expert Q language programmer. Your task is to write correct Q code that solves the given programming problem.

Always provide complete, runnable Q code that solves the problem correctly."""


def build_prompt(chat_prompt: list[dict], tokenizer, use_chat_template: bool = True, use_reasoning_format: bool = False,
                 raw_prompt: bool = False, fewshot_examples: list[dict] | None = None,
                 num_fewshots: int = 0, fewshot_seed: int = 42, tags: set[str] | None = None) -> str:
    """Format the prompt for the model.

    Args:
        chat_prompt: List of message dicts with 'role' and 'content' keys
        tokenizer: HuggingFace tokenizer for chat template
        use_chat_template: If True, use tokenizer's chat template. If False, use plain text.
        use_reasoning_format: If True, use reasoning/answer format with <reasoning> and <answer> tags.
        raw_prompt: If True, use completely raw prompt without any special formatting.
        fewshot_examples: List of few-shot example dicts (optional).
        num_fewshots: Number of few-shot examples to prepend.
        fewshot_seed: Random seed for few-shot selection.
        tags: Tags for the current problem, used for tag-matched few-shot selection.
    """
    # Extract user content from chat messages (this is the problem description)
    question_parts = []
    for turn in chat_prompt:
        if isinstance(turn, dict) and turn.get("role") == "user":
            question_parts.append(turn.get("content", ""))
    problem_description = "\n\n".join(question_parts).strip()

    # Raw prompt mode - completely plain text, no special tokens or formatting
    if raw_prompt:
        prompt = RAW_INSTRUCTION_WRAPPER.format(problem=problem_description)
        fewshot_prefix = build_fewshot_prefix(fewshot_examples or [], num_fewshots, fewshot_seed, raw_prompt=True, tags=tags)
        return fewshot_prefix + prompt
    
    # Apply reasoning format wrapper if requested
    if use_reasoning_format:
        question = f"""Write a Q solve function that solves the following problem. Use a structured approach with reasoning and answer.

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
    else:
        # Simple format without reasoning tags
        question = f"""Write a Q solve function that solves the following problem:

{problem_description}

Output ONLY the Q solve function. Do not include any other text, explanations, or a test harness."""
    
    if use_chat_template:
        # Use tokenizer's chat template (e.g., Qwen format with <|im_start|> tokens)
        system_prompt = create_system_prompt()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        # Plain text format (no system prompt)
        return f"{question}\n"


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
    
    # Determine prompt format mode
    raw_prompt = getattr(args, 'raw_prompt', False)
    use_chat_template = not args.no_chat_template and not raw_prompt
    use_reasoning_format = args.use_reasoning_format
    
    if raw_prompt:
        format_desc = 'raw prompt (no chat template, no special tokens, no system prompt)'
    elif use_chat_template:
        format_desc = 'chat template'
    else:
        format_desc = 'plain text'
    if use_reasoning_format:
        format_desc += ' + reasoning format (<reasoning>/<answer> tags)'
    # Load few-shot examples if provided
    fewshot_examples = None
    if args.fewshot_json:
        with open(args.fewshot_json, "r") as f:
            fewshot_examples = json.load(f)
        format_desc += f" + {args.num_fewshots} tag-matched few-shot examples"
        print(f"Loaded {len(fewshot_examples)} few-shot examples from {args.fewshot_json}")

    print(f"Prompt format: {format_desc}")

    # Load tokenizer for chat template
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
    # Generate all completions first
    prompts = [
        build_prompt(
            r["prompt"], tokenizer, use_chat_template, use_reasoning_format, raw_prompt,
            fewshot_examples=fewshot_examples,
            num_fewshots=args.num_fewshots if fewshot_examples else 0,
            fewshot_seed=args.fewshot_seed,
            tags=set(r.get("tags") or []) or None,
        )
        for r in records
    ]
    all_outputs = llm.generate(prompts, sampling_params, use_tqdm=True)

    # Flatten all (completion, record, problem_idx, trial_idx) for parallel eval
    eval_tasks = []
    for prob_idx, (record, output) in enumerate(zip(records, all_outputs)):
        for trial_idx, choice in enumerate(output.outputs):
            eval_tasks.append((choice.text, record, prob_idx, trial_idx))

    # Parallel evaluation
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
        "prompt_format": "raw_prompt" if raw_prompt else ("chat_template" if use_chat_template else "plain_text"),
        "use_reasoning_format": use_reasoning_format,
        "fewshot_json": str(args.fewshot_json) if args.fewshot_json else None,
        "num_fewshots": args.num_fewshots if args.fewshot_json else 0,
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



import logging
import os
import re
import subprocess
import tempfile

from verl.utils.reward_score import _default_compute_score

logger = logging.getLogger(__name__)

# Q interpreter configuration
DEFAULT_TIMEOUT = 10.
Q_EXECUTABLE = os.getenv("Q_INTERPRETER_PATH", "q/l64/q")
MAX_Q_REWARD_TESTS = int(os.getenv("Q_REWARD_MAX_TESTS", "5"))
# Metrics collector for validation
_q_metrics_collector = []

# Running reward stats (logged every 50 calls)
_reward_call_count = 0
_reward_running_passed = 0
_reward_running_executed = 0
_reward_running_perfect = 0
_REWARD_LOG_INTERVAL = 50


def clear_q_metrics():
    """Clear the metrics collector before validation."""
    _q_metrics_collector.clear()


def get_q_metrics():
    """Retrieve collected metrics after validation."""
    return list(_q_metrics_collector)


def _extract_q_code(solution_str: str) -> str:
    """Extract Q code block from model output.

    Strategy:
      1) If any fenced block exists, take the LAST fenced block.
      2) From that text (or full text if no fences), take the LAST `solve:` block
         with balanced braces if possible.
    """
    # Prefer the last fenced block (```q ... ``` or ``` ... ```)
    pattern_q = re.compile(r"```(?:q|Q)?\s*(.*?)```", re.DOTALL)
    matches = pattern_q.findall(solution_str)
    text = matches[-1].strip() if matches else solution_str.strip()

    # Find the last solve: occurrence
    solve_idx = text.rfind("solve:")
    if solve_idx == -1:
        return text

    # Find first '{' after the last solve:
    brace_start = text.find("{", solve_idx)
    if brace_start == -1:
        code = text[solve_idx:].strip()
        code = re.sub(r'`+\s*$', '', code)
        return code

    depth = 0
    end_idx = None
    for i in range(brace_start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end_idx = i + 1
                break

    if end_idx is None:
        code = text[solve_idx:].strip()
        code = re.sub(r'`+\s*$', '', code)
        return code

    code = text[solve_idx:end_idx].strip()
    code = re.sub(r'`+\s*$', '', code)
    return code


def _run_q_script(script: str, cwd: str | None = None):
    """Run a Q script using temp file (Q stdin treats input as interactive, not script mode)."""
    code = script.strip()
    if not code.endswith("exit 0;"):
        code = code + "\nexit 0;"

    workdir = cwd or os.path.expanduser("~")

    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.q', delete=False) as f:
            f.write(code)
            tmp_path = f.name

        # Q license requires max 24 CPUs. Get the CPUs available to this process
        # and limit to the first 24 (SLURM may have allocated different CPU IDs than 0-23)
        try:
            available_cpus = os.sched_getaffinity(0)
            cpu_list = sorted(available_cpus)[:24]  # Take first 24 available CPUs
            cpu_str = ",".join(str(c) for c in cpu_list)
            cmd = ["taskset", "-c", cpu_str, Q_EXECUTABLE, tmp_path]
        except (AttributeError, OSError):
            # Fallback if sched_getaffinity not available
            cmd = ["taskset", "-c", "0-23", Q_EXECUTABLE, tmp_path]
        
        completed = subprocess.run(
            cmd,
            capture_output=True,
            cwd=workdir,
            timeout=DEFAULT_TIMEOUT,
            encoding='utf-8',
            errors='replace',
        )
        return completed
    except subprocess.TimeoutExpired:
        class TimeoutResult:
            returncode = 1
            stdout = ""
            stderr = f"Timeout after {DEFAULT_TIMEOUT}s"

        return TimeoutResult()
    finally:
        if 'tmp_path' in locals():
            os.unlink(tmp_path)


# def _compute_q_reward(solution_str: str, ground_truth: dict) -> float:
#     """Compute reward: small bonuses for parsing/partial tests + 1.0 only if ALL tests pass."""
#     q_code = _extract_q_code(solution_str)
#     # print("=== Q reward: extracted Q code ===")
#     # print(q_code)
#     # print("=== end Q code ===")

#     has_solve = ("solve:" in q_code) or ("solve : " in q_code)
#     if not has_solve:
#         _q_metrics_collector.append({
#             "num_correct": 0,
#             "num_total": 0,
#             "all_passed": False,
#         })
#         return 0.0

#     test_cases = ground_truth.get("test_cases", [])
#     if not isinstance(test_cases, list):
#         test_cases = list(test_cases)

#     num_correct, num_total = _run_tests(q_code, test_cases)
#     code_parses = num_correct is not None
#     all_passed = num_correct == num_total and num_total > 0

#     _q_metrics_collector.append({
#         "num_correct": num_correct or 0,
#         "num_total": num_total,
#         "all_passed": all_passed,
#     })

#     if not code_parses:
#         return 0.0
#     parse_bonus = 0.01
#     if num_total == 0:
#         return parse_bonus
#     test_bonus = 0.01 * (num_correct / num_total)
#     all_pass_reward = 1.0 if all_passed else 0.0
#     return parse_bonus + test_bonus + all_pass_reward

def _compute_q_reward(
        solution_str: str,
        ground_truth: dict,
        *,
        binary_reward: bool = False,
        base_reward_weight: float = 1.0,
        perfect_bonus: float = 2.0,
        perfect_reward_weight: float = 1.0,
    ) -> float:
        """Reward = pass-rate * base_weight + perfect_bonus when every executed test passes."""
        q_code = _extract_q_code(solution_str).strip()
        if not q_code:
            _q_metrics_collector.append({"num_correct": 0, "num_total": 0, "all_passed": False})
            return 0.0

        if q_code.endswith("exit 0;"):
            q_code = q_code[:-7].strip()

        test_cases = ground_truth.get("test_cases", []) or []
        if not isinstance(test_cases, list):
            test_cases = list(test_cases)
        if MAX_Q_REWARD_TESTS and len(test_cases) > MAX_Q_REWARD_TESTS:
            test_cases = test_cases[:MAX_Q_REWARD_TESTS]

        passed = 0
        executed = 0

        for test_case in test_cases:
            test_code = test_case.get("test_code") or test_case.get("q_test_code", "")
            expected_output = test_case.get("expected_output") or test_case.get("q_expected_output", "")
            if not test_code:
                continue

            executed += 1
            script = f"{q_code}\n\n{test_code}"
            result = _run_q_script(script)

            success = result.returncode == 0 and not _has_q_error(result.stderr)
            if success:
                actual = (result.stdout or "").strip()
                expected = str(expected_output).strip()
                equivalent_empty = (actual in ("", '""') and expected in ("", '""'))
                if equivalent_empty or actual == expected:
                    passed += 1
            # Any failure (timeout, runtime error, mismatched output) just leaves this test unpassed.

        all_passed = executed > 0 and passed == executed
        _q_metrics_collector.append({
            "num_correct": passed,
            "num_total": executed,
            "all_passed": all_passed,
        })

        global _reward_call_count, _reward_running_passed, _reward_running_executed, _reward_running_perfect
        _reward_call_count += 1
        _reward_running_passed += passed
        _reward_running_executed += executed
        _reward_running_perfect += int(all_passed)
        if _reward_call_count % _REWARD_LOG_INTERVAL == 0:
            logger.info(
                "[REWARD] calls=%d  avg_pass_rate=%.3f  perfect_rate=%.3f",
                _reward_call_count,
                _reward_running_passed / max(_reward_running_executed, 1),
                _reward_running_perfect / _reward_call_count,
            )

        if executed == 0:
            return 0.0

        if binary_reward:
            return 1.0 if all_passed else 0.0

        base_reward = (passed / executed) * base_reward_weight
        perfect_reward = (perfect_bonus if all_passed else 0.0) * perfect_reward_weight
        return base_reward + perfect_reward

def _has_q_error(stderr: str) -> bool:
    """Check if stderr contains actual Q errors (not just the license banner)."""
    if not stderr:
        return False
    # Q errors start with 'TIMESTAMP (e.g., '2025.12.24T10:38:40.668)
    # License banner starts with "KDB+"
    for line in stderr.strip().split('\n'):
        line = line.strip()
        if line.startswith("'") or "timeout" in line.lower():
            return True
    return False


def _run_tests(q_code: str, test_cases: list) -> tuple:
    """Run Q code and tests, return (num_correct, num_total). num_correct=None if code fails to parse."""
    code_check = _run_q_script(q_code)
    if code_check.returncode != 0 or _has_q_error(code_check.stderr):
        return None, len(test_cases)

    num_total = len(test_cases)
    if num_total == 0:
        return 0, 0

    script = q_code + "\n\n" + "\n".join(tc.get("q_test_code", "") for tc in test_cases) + "\n"
    completed = _run_q_script(script)
    if completed.returncode != 0 or _has_q_error(completed.stderr):
        return 0, num_total

    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if len(lines) < num_total:
        return 0, num_total

    outputs = lines[-num_total:]
    num_correct = sum(out == str(tc.get("q_expected_output", "")).strip() for out, tc in zip(outputs, test_cases))
    return num_correct, num_total


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs) -> float:
    """Custom compute_score that adds Q-code evaluation on top of Verl defaults."""
    if data_source == "morganstanley/sft-python-q-problems":
        return _compute_q_reward(solution_str, ground_truth, **kwargs)
    return _default_compute_score(data_source=data_source, solution_str=solution_str, ground_truth=ground_truth, extra_info=extra_info)


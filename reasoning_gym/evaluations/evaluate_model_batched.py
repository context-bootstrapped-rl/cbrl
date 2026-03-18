#!/usr/bin/env python

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import math

import torch
import yaml
from tqdm import tqdm
from vllm import LLM, SamplingParams

import reasoning_gym
from reasoning_gym.utils import SYSTEM_PROMPTS, extract_answer


@dataclass
class DatasetConfig:
    dataset: str
    size: Optional[int] = None
    seed: Optional[int] = None
    params: Dict[str, Any] = None

    def __post_init__(self) -> None:
        if self.params is None:
            self.params = {}


@dataclass
class CategoryConfig:
    category: str
    datasets: List[DatasetConfig]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CategoryConfig":
        datasets = [DatasetConfig(**d) for d in data["datasets"]]
        return cls(category=data["category"], datasets=datasets)


@dataclass
class EvalConfig:
    model_path: str
    max_tokens: int
    temperature: float
    dtype: str
    top_p: float
    output_dir: str
    save_metadata: bool
    save_full_results: bool
    categories: List[CategoryConfig]

    developer_prompt: Optional[str] = None
    developer_role: str = "system"
    base_model_mode: bool = False
    eval_repeats: int = 1

    @classmethod
    def from_yaml(cls, path: str) -> "EvalConfig":
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        categories = [CategoryConfig.from_dict(cat) for cat in data["categories"]]
        data["categories"] = categories
        return cls(**data)


class LocalModelEvaluatorBatched:
    def __init__(
        self,
        model_path: str,
        config: EvalConfig,
        device: str = "cuda:0",
        batch_size: int = 1,
        verbose: bool = False,
    ) -> None:
        self.config = config
        self.device = device
        self.batch_size = max(1, batch_size)
        self.verbose = verbose
        self.base_model_mode = bool(getattr(config, "base_model_mode", False))

        self.llm = LLM(model=model_path, dtype=config.dtype)
        self.tokenizer = self.llm.get_tokenizer()
        self.sampling_params = SamplingParams(
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
        )

        self.start_time = datetime.now()
        self.developer_prompt = None
        if self.config.developer_prompt:
            self.developer_prompt = SYSTEM_PROMPTS[self.config.developer_prompt]
        self.developer_role = self.config.developer_role

    def _build_base_prompt(self, chat: list[dict]) -> str:
        sections: list[str] = []
        sections.append(
            "The reasoning process and answer must be enclosed within <think> </think> and <answer> </answer> tags, "
            "respectively. Do not explain your reasoning inside the answer tags, provide only the final answer. "
            "When an example is provided, you should strictly follow the format of the output/answer in that example.\n\n"
        )
        pairs: list[tuple[str, str]] = []
        pending_question: Optional[str] = None
        for turn in chat:
            role = turn.get("role")
            content = (turn.get("content") or "").strip()
            if role == "user":
                pending_question = content
            elif role == "assistant" and pending_question is not None:
                pairs.append((pending_question, content))
                pending_question = None
        for question, answer in pairs:
            sections.append("### Question:\n")
            sections.append(question)
            sections.append("\n### Answer\n")
            sections.append(answer)
            sections.append("\n\n")
        final_question = pending_question or ""
        if final_question:
            sections.append("### Question:\n")
            sections.append(final_question)
            sections.append("\n### Answer\n")
        return "".join(sections)

    def _build_prompt(self, question: str) -> str:
        chat = []
        if self.developer_prompt:
            chat.append({"role": self.developer_role, "content": self.developer_prompt})
        chat.append({"role": "user", "content": question})

        if self.base_model_mode:
            return self._build_base_prompt(chat)
        return self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

    def _score_response(self, dataset, entry: Dict[str, Any], raw_response: str) -> Dict[str, Any]:
        model_answer = extract_answer(raw_response)
        score = dataset.score_answer(answer=model_answer, entry=entry)
        score = 0.0 if score < 1 else score
        return {
            "model_answer": model_answer,
            "full_model_response": raw_response,
            "score": score,
        }

    def _build_batch_prompts(
        self, batch_entries: List[Dict[str, Any]]
    ) -> Tuple[List[str], List[Tuple[int, int]]]:
        prompts: List[str] = []
        mapping: List[Tuple[int, int]] = []
        repeats = max(1, self.config.eval_repeats)
        for repeat_idx in range(repeats):
            for entry_idx, entry in enumerate(batch_entries):
                prompts.append(self._build_prompt(entry["question"]))
                mapping.append((entry_idx, repeat_idx))
        return prompts, mapping

    def _generate_batch(self, prompts: List[str]) -> List[str]:
        outputs = self.llm.generate(prompts, self.sampling_params, use_tqdm=False)
        responses = []
        for output in outputs:
            responses.append(output.outputs[0].text)
        return responses

    def evaluate_dataset(self, category_name: str, dataset_config: DatasetConfig) -> Dict[str, Any]:
        dataset_name = dataset_config.dataset
        params = {
            **dataset_config.params,
            "size": dataset_config.size,
            "seed": dataset_config.seed,
        }
        dataset = reasoning_gym.create_dataset(dataset_name, **params)
        entries = list(dataset)

        results = []
        batch_steps = math.ceil(len(entries) / self.batch_size) if entries else 0
        progress = tqdm(range(batch_steps), desc=f"Processing {dataset_name}")
        for batch_idx in progress:
            start = batch_idx * self.batch_size
            end = min(start + self.batch_size, len(entries))
            batch_entries = entries[start:end]

            prompts, mapping = self._build_batch_prompts(batch_entries)
            completions_by_entry: List[List[Dict[str, Any]]] = [[] for _ in batch_entries]

            try:
                responses = self._generate_batch(prompts)
                for response, (entry_idx, _) in zip(responses, mapping):
                    entry = batch_entries[entry_idx]
                    completions_by_entry[entry_idx].append(self._score_response(dataset, entry, response))
            except Exception as e:
                for entry_idx in range(len(batch_entries)):
                    completions_by_entry[entry_idx].append(
                        {
                            "model_answer": None,
                            "full_model_response": "",
                            "score": 0.0,
                            "error": str(e),
                        }
                    )

            for entry, completions in zip(batch_entries, completions_by_entry):
                scores = [c["score"] for c in completions]
                mean_score = sum(scores) / len(scores)
                best_score = max(scores) if scores else 0.0
                results.append(
                    {
                        "question": entry["question"],
                        "expected_answer": str(entry["answer"]),
                        "best_score": best_score,
                        "mean_score": mean_score,
                        "completions": completions,
                    }
                )

        scores = [r["mean_score"] for r in results]
        total_mean_score = sum(scores)
        avg_score = total_mean_score / len(results) if results else 0.0
        variance = (
            sum((s - avg_score) ** 2 for s in scores) / len(scores)
            if scores
            else 0.0
        )
        std_dev = math.sqrt(variance)
        std_error = std_dev / math.sqrt(len(scores)) if scores else 0.0

        def pass_at_k(n: int, c: int, k: int) -> float:
            if n < k or k == 0:
                return 0.0
            numer = math.comb(n - c, k)
            denom = math.comb(n, k)
            return 1.0 - (numer / denom if denom else 0.0)

        k_val = self.config.eval_repeats if self.config.eval_repeats > 0 else 1
        pass_at_k_results: Dict[int, float] = {}
        per_item = []
        for r in results:
            n = len(r.get("completions", []))
            c = sum(1 for comp in r.get("completions", []) if comp.get("score", 0) >= 1)
            per_item.append(pass_at_k(n, c, min(k_val, n)))
        pass_at_k_results[k_val] = sum(per_item) / len(per_item) if per_item else 0.0

        return {
            "name": dataset_name,
            "category": category_name,
            "average_score": avg_score,
            "std_dev": std_dev,
            "std_error": std_error,
            "pass_at_k": pass_at_k_results,
            "total_examples": len(results),
            "config": params,
            "results": results,
        }

    def evaluate_all(self) -> Dict[str, Any]:
        cat_results = []
        for cat in self.config.categories:
            datasets = []
            for ds_cfg in cat.datasets:
                datasets.append(self.evaluate_dataset(cat.category, ds_cfg))
            cat_results.append({"name": cat.category, "datasets": datasets})

        return {
            "metadata": {
                "timestamp": self.start_time.isoformat(),
                "model": self.config.model_path,
                "device": self.device,
                "duration_seconds": (datetime.now() - self.start_time).total_seconds(),
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
                "dtype": self.config.dtype,
                "top_p": self.config.top_p,
                "eval_repeats": self.config.eval_repeats,
                "base_model_mode": self.config.base_model_mode,
                "batch_size": self.batch_size,
            },
            "categories": cat_results,
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--category")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--base-model-mode", action="store_true")

    args = parser.parse_args()

    config = EvalConfig.from_yaml(args.config)

    if args.output_dir:
        config.output_dir = args.output_dir
    if args.category:
        config.categories = [c for c in config.categories if c.category == args.category]
        if not config.categories:
            print(f"Category '{args.category}' not found.")
            return 1
    if args.base_model_mode:
        config.base_model_mode = True

    evaluator = LocalModelEvaluatorBatched(
        model_path=config.model_path,
        config=config,
        device=args.device,
        batch_size=args.batch_size,
        verbose=args.verbose,
    )

    results = evaluator.evaluate_all()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(config.output_dir) / f"local_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to: {out_dir / 'results.json'}")

    for cat in results.get("categories", []):
        for ds in cat.get("datasets", []):
            name = ds.get("name")
            avg = ds.get("average_score", 0.0)
            se = ds.get("std_error", 0.0)
            std_dev = ds.get("std_dev", 0.0)
            pass_k = ds.get("pass_at_k", {})
            pass_k_str = ", ".join([f"pass@{k}={pass_k.get(k, 0.0):.3f}" for k in sorted(pass_k.keys())])
            print(f"[{name}] avg={avg:.3f} ± {se:.3f} (std={std_dev:.3f}); {pass_k_str}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

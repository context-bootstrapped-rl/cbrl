from __future__ import annotations

from typing import Literal, Optional

import random
from collections import defaultdict

import numpy as np
import verl.utils.torch_functional as verl_F
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer
from verl.utils.model import compute_position_id_with_mask

from reasoning_gym.coaching.experiment import Experiment
from reasoning_gym.dataset import ProceduralDataset


class ReasoningGymDataset(Dataset):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        procedural_dataset: Optional[ProceduralDataset] = None,
        experiment: Optional[Experiment] = None,
        developer_prompt: Optional[str] = None,
        developer_role: str = "system",
        max_prompt_length: int = 2048,
        truncation: str = "error",  ##  ['left', 'right', 'error']
        injection_examples: Optional[list[dict]] = None,
        injection_num_examples: int = 0,
        injection_start_probability: float = 0.0,
        injection_end_probability: float = 0.0,
        injection_seed: Optional[int] = None,
        base_model_mode: bool = False,
    ):
        assert procedural_dataset or experiment, "One of `procedural_dataset` or `experiment` must be provided"
        assert (
            procedural_dataset is None or experiment is None
        ), "Only one of `procedural_dataset` or `experiment` may be provided"

        self.tokenizer = tokenizer
        self.data = procedural_dataset or experiment.composite
        self.experiment = experiment
        self.developer_prompt = developer_prompt
        self.developer_role = developer_role
        self.max_prompt_length = max_prompt_length
        self.truncation = truncation
        self.base_model_mode = base_model_mode

        self._injection_examples = injection_examples or []
        self._injection_num_examples = injection_num_examples
        self._injection_start_prob = injection_start_probability
        self._injection_end_prob = injection_end_probability
        self._injection_current_prob = injection_start_probability
        self._injection_total_steps: Optional[int] = None
        self._injection_rng = random.Random(injection_seed)
        self._injection_progress_scale = 1.0
        self._injection_examples_by_type = defaultdict(list)

    @property
    def _injection_enabled(self) -> bool:
        return bool(self._injection_examples) and self._injection_num_examples > 0

    def configure_example_injection(
        self,
        *,
        examples: list[dict],
        num_examples: int,
        start_probability: float,
        end_probability: float,
        seed: Optional[int] = None,
        progress_scale: Optional[float] = None,
    ) -> None:
        if not examples:
            raise ValueError("`examples` must be non-empty when configuring injection")
        if num_examples <= 0:
            raise ValueError("`num_examples` must be positive when configuring injection")
        self._injection_examples = examples
        self._injection_num_examples = num_examples
        self._injection_start_prob = start_probability
        self._injection_end_prob = end_probability
        self._injection_current_prob = start_probability
        if seed is not None:
            self._injection_rng = random.Random(seed)
        self._injection_progress_scale = progress_scale or 1.0
        self._build_injection_example_index()
        print(
            f"[ReasoningGymDataset] Configured example injection with {len(examples)} examples, "
            f"k={num_examples}, start_p={start_probability}, end_p={end_probability}, "
            f"scale={self._injection_progress_scale}"
        )

    def set_injection_total_steps(self, total_steps: int) -> None:
        if total_steps is None or total_steps <= 0:
            return
        self._injection_total_steps = total_steps
        print(f"[ReasoningGymDataset] Injection total steps set to {total_steps}")

    def update_injection_progress(self, current_step: int, total_steps: Optional[int] = None) -> None:
        if not self._injection_enabled:
            return
        effective_total = total_steps or self._injection_total_steps
        if effective_total is None or effective_total <= 1:
            self._injection_current_prob = self._injection_end_prob
            return
        progress = max(current_step - 1, 0) / max(effective_total - 1, 1)
        progress *= self._injection_progress_scale
        progress = min(max(progress, 0.0), 1.0)
        self._injection_current_prob = self._injection_start_prob + (
            (self._injection_end_prob - self._injection_start_prob) * progress
        )
        print(
            f"[ReasoningGymDataset] Step {current_step}/{effective_total or '?'} -> injection p={self._injection_current_prob:.4f}"
        )

    def _should_inject_examples(self) -> bool:
        if not self._injection_enabled:
            return False
        sample = self._injection_rng.random()
        return sample < self._injection_current_prob

    def _build_injection_example_index(self) -> None:
        self._injection_examples_by_type = defaultdict(list)
        for example in self._injection_examples:
            key = example.get("problem_type")
            self._injection_examples_by_type[key].append(example)

    def _determine_problem_type(self, row_dict: dict) -> Optional[str]:
        return None

    def _sample_injection_turns(self, problem_type: Optional[str]) -> list[dict]:
        if not self._injection_enabled:
            return []
        if problem_type is not None:
            population = self._injection_examples_by_type.get(problem_type, [])
            if not population:
                return []
        else:
            population = self._injection_examples

        count = min(self._injection_num_examples, len(population))
        if count == 0:
            return []
        selected = self._injection_rng.sample(population, count)
        turns: list[dict] = []
        for entry in selected:
            question = entry.get("question", "")
            reasoning = entry.get("reasoning", "")
            answer = entry.get("answer", "")
            turns.append({"role": "user", "content": question})
            assistant_response = f"<think>{reasoning}</think>\n<answer>{answer}</answer>"
            turns.append({"role": "assistant", "content": assistant_response})
        print(f"[ReasoningGymDataset] Injecting {count} exemplar pairs into prompt")
        return turns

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

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index):
        row_dict = self.data[index].copy()
        q = row_dict["question"]

        chat = []
        if self.developer_prompt is not None:
            chat.append({"role": self.developer_role, "content": self.developer_prompt})
        problem_type = self._determine_problem_type(row_dict)
        should_inject = self._should_inject_examples()
        sampled_turns = []
        if should_inject:
            sampled_turns = self._sample_injection_turns(problem_type)
            if sampled_turns:
                chat.extend(sampled_turns)
            else:
                should_inject = False

        chat.append({"role": "user", "content": q})

        if should_inject and sampled_turns:
            print("[ReasoningGymDataset] Prompt with exemplars:")
            for idx, turn in enumerate(sampled_turns):
                role = turn.get("role", "?")
                content = turn.get("content", "")
                preview = content.split("Example", 1)[0].strip()
                preview = preview if preview else content[:80]
                print(f"  exemplar[{idx}] role={role}: {preview} ...")
            print("[ReasoningGymDataset] End prompt with exemplars")

        if self.base_model_mode:
            prompt = self._build_base_prompt(chat)
        else:
            prompt = self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)

        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(
            prompt=prompt,
            tokenizer=self.tokenizer,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["data_source"] = "reasoning_gym"
        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]
        row_dict["raw_prompt_ids"] = self.tokenizer.encode(prompt, add_special_tokens=False)
        row_dict["raw_prompt"] = chat
        row_dict["prompt_had_injection"] = should_inject
        row_dict["index"] = index
        return row_dict

    def update_experiment_difficulty(self, dataset_name: str, method: Literal["increment", "decrement"]):
        """Update the difficulty of the underlying dataset."""
        if self.experiment is None:
            raise ValueError("Cannot update difficulty: dataset is not a CurriculumExperiment")
        if method not in ["increment", "decrement"]:
            raise ValueError("Invalid method: must be 'increment' or 'decrement'")
        self.experiment.score_board.clear(dataset_name)
        self.experiment.update_difficulty(dataset_name, method)
        self.data = self.experiment.composite
        return True

    def aggregate(self, last_n: Optional[int] = None):
        """Aggregate scores from the underlying experiment"""
        if self.experiment is None:
            raise ValueError("Cannot aggregate scores: dataset is not a CurriculumExperiment")

        results = self.experiment.score_board.aggregate(last_n=last_n)
        output_results = {}

        for key, value in results.items():
            output_results[key] = {}
            scores = value.scores
            first_key = list(scores.keys())[0]
            output_results[key]["results"] = np.mean(scores[first_key])
            output_results[key]["total_samples"] = value.total_scores
        return output_results


def make_dataset(
    tokenizer,
    data_source: Experiment | ProceduralDataset,
    developer_prompt: str,
    max_prompt_length: int = 2048,
    base_model_mode: bool = False,
) -> ReasoningGymDataset:
    """
    Create ReasoningGymDataset object using either a ProceduralDataset or Experiment as the underlying data source.
    """
    if isinstance(data_source, Experiment):
        return ReasoningGymDataset(
            tokenizer=tokenizer,
            experiment=data_source,
            developer_prompt=developer_prompt,
            developer_role="system",
            max_prompt_length=max_prompt_length,
            truncation="error",
            base_model_mode=base_model_mode,
        )
    else:
        return ReasoningGymDataset(
            tokenizer=tokenizer,
            procedural_dataset=data_source,
            developer_prompt=developer_prompt,
            developer_role="system",
            max_prompt_length=max_prompt_length,
            truncation="error",
            base_model_mode=base_model_mode,
        )

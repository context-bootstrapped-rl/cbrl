# ÷from __future__ import annotations
# print(
    # "hello"
# CUDA_VISIBLE_DEVICES=0,1  python -m vllm.entrypoints.openai.api_server \
#     --model Qwen/QwQ-32B \
#     --served-model-name qwq-32b \
#     --host 0.0.0.0 \
#     --port 8000 \
#     --dtype bfloat16 \
#     --tensor-parallel-size 2 \
#     --max-model-len 8192 \
#     --gpu-memory-utilization 0.5
import argparse
import json
import re
import os
from pathlib import Path

import reasoning_gym
from openai import OpenAI
from reasoning_gym.utils import SYSTEM_PROMPTS, extract_answer
print("I am running")

TARGETS = [
    {"dataset": "arc_1d", "category": "arc", "max_tokens": 4096},
    {"dataset": "word_sorting", "category": "algorithmic", "max_tokens": 4096},
    {"dataset": "spell_backward", "category": "algorithmic", "max_tokens": 4096},
    {"dataset": "manipulate_matrix", "category": "algorithmic", "max_tokens": 4096},
    {"dataset": "puzzle24", "category": "games", "max_tokens": 4096},
]


DEVELOPER_PROMPT = SYSTEM_PROMPTS["DeepSeekZero"]
print("here")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate reasoning traces with Qwen and keep successful samples.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://localhost:8000/v1",
        help="OpenAI-compatible endpoint for the hosted vLLM server.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default="EMPTY",
        help="API key passed to the OpenAI client.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="qwq-32b",
        help="Model identifier served by the vLLM endpoint.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory where JSONL outputs will be written.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=1000,
        help="Number of samples to draw from each dataset.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=127,
        help="Seed applied when generating dataset samples.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature for completions.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Top-p nucleus sampling value.",
    )
    return parser.parse_args()


def extract_tag(text: str, tag: str) -> str | None:
    pattern = rf"<{tag}>(.*?)</{tag}>"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def main() -> None:
    args = parse_args()
    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for target in TARGETS:
        dataset = reasoning_gym.create_dataset(target["dataset"], size=args.size, seed=args.seed)
        output_path = args.output_dir / f"{target['dataset']}.jsonl"

        with output_path.open("w", encoding="utf-8") as sink:
            for index in range(len(dataset)):
                entry = dataset[index]
                question = entry["question"]

                messages = [
                    {"role": "system", "content": DEVELOPER_PROMPT},
                    {"role": "user", "content": question},
                ]

                completion = client.chat.completions.create(
                    model=args.model,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=target["max_tokens"],
                    messages=messages,
                )
                message_content = completion.choices[0].message.content
                if isinstance(message_content, list):
                    content = "\n".join(
                        part.get("text", "")
                        for part in message_content
                        if part.get("type") == "text"
                    )
                else:
                    content = message_content or ""
                print(f"[{target['dataset']}] raw model response for sample {index}:\n{content}\n")

                parsed_answer = extract_answer(content, tag_name="answer") or ""
                score = dataset.score_answer(parsed_answer, entry=entry)

                if score != 1.0:
                    continue

                print(
                    f"[{target['dataset']}] saving success (index={index} score={score}): "
                    f"{parsed_answer}"
                )
                record = {
                    "dataset": target["dataset"],
                    "category": target["category"],
                    "index": index,
                    "seed": args.seed,
                    "question": entry.get("question"),
                    "answer": entry.get("answer"),
                    "metadata": entry.get("metadata"),
                    "model_response": content,
                    "reasoning": extract_tag(content, "think"),
                    "final_answer": parsed_answer,
                    "score": score,
                }
                sink.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                sink.flush()
                os.fsync(sink.fileno())


if __name__ == "__main__":
    main()


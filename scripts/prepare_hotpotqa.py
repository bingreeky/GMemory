#!/usr/bin/env python3
"""Prepare HotpotQA validation data in G-Memory JSONL format."""

import argparse
import json
import os
import random
from typing import Iterable


def load_local_records(input_path: str) -> list[dict]:
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        return []
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON array in {input_path}")
        return data
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def convert_hotpotqa_records(
    records: Iterable[dict],
    num_samples: int = 100,
    shuffle: bool = False,
    seed: int = 42,
) -> list[dict]:
    normalized: list[dict] = []
    for row in records:
        question = row.get("question") if row.get("question") is not None else row.get("task")
        answer = row.get("answer")
        if question is None or answer is None:
            continue
        normalized.append({"question": str(question).strip(), "answer": str(answer).strip()})

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(normalized)

    if num_samples is not None and num_samples > 0:
        return normalized[:num_samples]
    return normalized


def write_hotpotqa_jsonl(records: list[dict], output_path: str) -> None:
    parent = os.path.dirname(os.path.abspath(output_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare HotpotQA distractor validation questions for G-Memory."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/hotpotqa/hotpotqa_dev.jsonl",
        help="Destination JSONL path.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="Number of validation examples to export (default: 100).",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default=None,
        help="Optional local HotpotQA JSON or JSONL file (avoids downloading from HuggingFace).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="validation",
        help="HuggingFace dataset split (default: validation).",
    )
    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Shuffle records deterministically before slicing.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used when --shuffle is enabled.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.input_file:
        raw_records = load_local_records(args.input_file)
    else:
        from datasets import load_dataset

        dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split=args.split)
        raw_records = list(dataset)

    formatted = convert_hotpotqa_records(
        raw_records,
        num_samples=args.num_samples,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    write_hotpotqa_jsonl(formatted, args.output)
    print(f"Wrote {len(formatted)} HotpotQA examples to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# HotpotQA Dataset

G-Memory evaluates HotpotQA using 100 validation questions from the official `hotpotqa/hotpot_qa` (`distractor` split) formatted as JSONL at:

```text
data/hotpotqa/hotpotqa_dev.jsonl
```

## Schema

Each line is a JSON object with `question` and `answer` fields:

```json
{"question": "Were Scott Derrickson and Ed Wood of the same nationality?", "answer": "yes"}
```

## How to Prepare

Download and format 100 official validation questions via HuggingFace `datasets`:

```bash
python scripts/prepare_hotpotqa.py --output data/hotpotqa/hotpotqa_dev.jsonl --num_samples 100
```

Or convert an already-downloaded local HotpotQA JSON / JSONL file offline:

```bash
python scripts/prepare_hotpotqa.py --input_file /path/to/hotpot_dev_distractor_v1.json --output data/hotpotqa/hotpotqa_dev.jsonl --num_samples 100
```

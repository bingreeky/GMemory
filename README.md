# G-Memory: Tracing Hierarchical Memory for Multi-Agent Systems


## 👋 Introduction
This repo is the official implementation of [***G-Memory: Tracing Hierarchical Memory for Multi-Agent Systems***](https://arxiv.org/abs/2506.07398).

Our method, G-Memory, empowers multi-agent systems with a hierarchical memory architecture that continuously evolves through interaction. Inspired by organizational memory theory, G-Memory captures generalizable insights and agent-specific collaboration trajectories across tasks using a structured graph-based design. When a new task arrives, it retrieves relevant past experiences and distilled knowledge to inform agent behavior and coordination. As agents complete tasks, G-Memory updates its memory hierarchy with new interactions, enabling teams to adapt and improve over time.

![alt text](assets/method.png)

## 🌎 Setup
```
conda create -n GMemory python=3.12
conda activate GMemory
pip install -r requirements.txt
```

## 🚀 Quick Start

### 🌳 Environments
Please download the ALFWorld, PDDL, FEVER, SciWorld, HotpotQA datasets and place them in the data folder.
- 🏠 [ALFWorld](https://github.com/alfworld/alfworld)
- 🐹 [PDDL](https://github.com/hkust-nlp/AgentBoard)
- 🌡️ [FEVER](https://github.com/awslabs/fever)
- 🔬 [ScienceWorld](https://github.com/allenai/ScienceWorld)
- 🔥 [HotpotQA](https://hotpotqa.github.io/) (`python scripts/prepare_hotpotqa.py`)

The file structure should be organized as follows:
```
data
└── alfworld
    └── alfworld_tasks_suffix.json
└── pddl
    └── test.json
└── fever
    └── fever_dev.jsonl
└── sciworld
    └── test.jsonl
└── hotpotqa
    └── hotpotqa_dev.jsonl
```

### 🔑 Add API keys in template.env and change its name to .env
```
OPENAI_API_BASE = "" # the BASE_URL of OpenAI LLM backend
OPENAI_API_KEY = ""  # for OpenAI LLM backend
```

### 🔎 Choices Overview
- Available memories: ***Empty, ChatDev, MetaGPT, Voyager, Generative, MemoryBank, G-Memory***
- Available MAS: ***AutoGen, DyLAN, MacNet***

### ▶️ How to Run
- Option 1: Run with Shell Script. Simply execute the following script:
    ```bash
    ./run_mas.sh
    ```
- Option 2: Run with Python Command (one-click commands per benchmark):
    ```bash
    # ALFWorld (success rate)
    python tasks/run.py --task alfworld --reasoning io --mas_memory g-memory --max_trials 30 --mas_type autogen --successful_topk 2 --failed_topk 0 --insights_topk 5 --model <your model here>

    # PDDL (progress rate, domain-scoped retrieval)
    python tasks/run.py --task pddl --reasoning io --mas_memory g-memory --max_trials 30 --mas_type autogen --successful_topk 1 --failed_topk 0 --insights_topk 5 --model <your model here>

    # FEVER (accuracy)
    python tasks/run.py --task fever --reasoning io --mas_memory g-memory --max_trials 15 --mas_type autogen --successful_topk 2 --failed_topk 0 --insights_topk 5 --model <your model here>

    # ScienceWorld (progress rate)
    python tasks/run.py --task sciworld --reasoning io --mas_memory g-memory --max_trials 30 --mas_type autogen --successful_topk 2 --failed_topk 0 --insights_topk 5 --model <your model here>

    # HotpotQA (exact match; prepare dataset first)
    python scripts/prepare_hotpotqa.py
    python tasks/run.py --task hotpotqa --reasoning io --mas_memory g-memory --max_trials 15 --mas_type autogen --successful_topk 1 --failed_topk 0 --insights_topk 3 --model <your model here>
    ```

## ❓ FAQ & Reproduction Notes

Based on helpful discussions and feedback from the community in GitHub Issues (thank you all for the valuable input!), we summarize several common reproduction pitfalls and configuration tips below to help you get started smoothly. Under these recommended settings, we have not observed any significant mismatch from the scores reported in the paper.

- **Q1: Which metric is reported for each benchmark?**
  - **ALFWorld, FEVER, and HotpotQA** report task success rate / exact match (`ave done`), whereas **PDDL and ScienceWorld** follow the AgentBoard evaluation protocol and report subgoal progress rate (`ave reward`).
- **Q2: How do I serve local open-source models (e.g., `Qwen2.5-14B-Instruct`) with vLLM?**
  - Start an OpenAI-compatible vLLM server in `bfloat16` while keeping the model's default `generation_config` (avoid `--generation-config vllm`, which drops Qwen's default repetition penalty), and point `OPENAI_API_BASE` to the local server:
    ```bash
    vllm serve Qwen/Qwen2.5-14B-Instruct --served-model-name Qwen2.5-14B-Instruct --dtype bfloat16 --max-model-len 16384 --port 8000
    export OPENAI_API_BASE=http://127.0.0.1:8000/v1 OPENAI_API_KEY=EMPTY
    ```
- **Q3: How should memory directories be managed across runs?**
  - Use a fresh `--working_dir` (or clear `.db`) before starting a new independent evaluation so memory graphs are not shared across separate experiments.
- **Q4: Where do the default few-shot settings live?**
  - Per-benchmark `few_shots_num` defaults (`alfworld: 2`, `sciworld: 1`) are configured in `tasks/configs.yaml`.

## 🫡 Citation
If you find this repository helpful, a citation to our paper would be greatly appreciated:
```
@article{zhang2025g-memory,
  title={G-Memory: Tracing Hierarchical Memory for Multi-Agent Systems},
  author={Zhang, Guibin and Fu, Muxin and Wan, Guancheng and Yu, Miao and Wang, Kun and Yan, Shuicheng},
  journal={arXiv preprint arXiv:2506.07398},
  year={2025}
}
```

## 🙏 Acknowledgement
- We sincerely thank [ExpeL](https://github.com/LeapLabTHU/ExpeL) for providing their prompt designs.
- We also extend our heartfelt thanks to [AgentSquare](https://github.com/tsinghua-fib-lab/AgentSquare) for their dataset environments and baseline implementations.

import json
import os
import jsonlines

from .base_env import BaseEnv, BaseRecorder
from .fever_env import FeverEnv, FeverRecorder
from .hotpotqa_env import HotpotQAEnv, HotpotQARecorder

try:
    from .alfworld_env import AlfworldEnv, AlfworldRecorder, get_env_name_from_gamefile, prefixes
except ImportError:
    AlfworldEnv = AlfworldRecorder = get_env_name_from_gamefile = prefixes = None

try:
    from .sciworld_env import SciworldEnv, SciworldRecorder, build_simplification_str
except ImportError:
    SciworldEnv = SciworldRecorder = build_simplification_str = None

try:
    from .pddl_env.pddl_env import PDDLEnv, PDDLRecorder, get_all_environment_configs
except ImportError:
    PDDLEnv = PDDLRecorder = get_all_environment_configs = None

TASKS_PATH = {
    'alfworld': 'data/alfworld/alfworld_tasks_suffix.json',
    'fever': 'data/fever/fever_dev.jsonl',
    'hotpotqa': 'data/hotpotqa/hotpotqa_dev.jsonl',
    'pddl': 'data/pddl/test.jsonl',
    'sciworld': 'data/sciworld/test.jsonl',
}

alfworld_tasks: list[dict] = []
if AlfworldEnv is not None and os.path.exists(TASKS_PATH['alfworld']):
    alfworld_tasks = [
        {
            'task': f'{row["goal"]}',
            'env_kwargs': {
                'config': 'alfworld',
                "gamefile": row["gamefile"],
            },
            'task_type': prefixes[get_env_name_from_gamefile(row["gamefile"])],
            'env_name': get_env_name_from_gamefile(row["gamefile"])
        } for row in json.load(open(TASKS_PATH['alfworld'], "r"))
    ]

sciworld_tasks: list = []
if SciworldEnv is not None and os.path.exists(TASKS_PATH['sciworld']):
    with open(TASKS_PATH['sciworld'], 'r+', encoding='utf-8') as f:
        for item in jsonlines.Reader(f):
            task_name = item["additional_info"]["env_name"]
            var = item["additional_info"]["var"]
            sciworld_tasks.append({
                "id": item['id'],
                "task_name": task_name,
                "var": var,
                "modified_goal": item["goal"],
                "subgoals": item['subgoals'],
                "difficulty": item["difficulty"],
                "simplification_str": build_simplification_str()
            })

fever_tasks: list[dict] = []
if os.path.exists(TASKS_PATH['fever']):
    with open(TASKS_PATH['fever'], 'r') as f:
        fever_tasks = [
            {
                'task': row['claim'],
                'answer': row['label'],
                'env_name': 'fever',
            }
            for row in (json.loads(line) for line in f)
        ][:100]


def load_hotpotqa_tasks(path: str = TASKS_PATH['hotpotqa'], limit: int = 100) -> list[dict]:
    if not os.path.exists(path):
        return []
    tasks: list[dict] = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            question = row.get('question') if row.get('question') is not None else row.get('task')
            if question is None or row.get('answer') is None:
                continue
            tasks.append({
                'task': question,
                'answer': row['answer'],
                'env_name': 'hotpotqa',
            })
            if limit is not None and len(tasks) >= limit:
                break
    return tasks


hotpotqa_tasks: list[dict] = load_hotpotqa_tasks(TASKS_PATH['hotpotqa'])

TASK_NAMES = ["barman", "blockworld", "gripper", "tyreworld"]
pddl_tasks: list[dict] = (
    get_all_environment_configs(TASK_NAMES, TASKS_PATH['pddl'])
    if PDDLEnv is not None and os.path.exists(TASKS_PATH['pddl'])
    else []
)

TASK_DATA = {
    'alfworld': alfworld_tasks,
    'sciworld': sciworld_tasks,
    'fever': fever_tasks,
    'hotpotqa': hotpotqa_tasks,
    'pddl': pddl_tasks
}

ENVS = {
    'alfworld': AlfworldEnv,
    'sciworld': SciworldEnv,
    'fever': FeverEnv,
    'hotpotqa': HotpotQAEnv,
    'pddl': PDDLEnv
}

RECORDERS = {
    'alfworld': AlfworldRecorder,
    'sciworld': SciworldRecorder,
    'fever': FeverRecorder,
    'hotpotqa': HotpotQARecorder,
    'pddl': PDDLRecorder
}


def get_env(task: str, env_config: dict, max_trials: int) -> BaseEnv:
    if ENVS.get(task) is None:
        raise ValueError(f'Unsupported or unavailable task type: {task}')
    return ENVS.get(task)(env_config, max_trials)


def get_recorder(task: str, working_dir: str, namespace: str) -> BaseRecorder:
    if RECORDERS.get(task) is None:
        raise ValueError(f'Unsupported or unavailable task type: {task}')
    return RECORDERS.get(task)(working_dir=working_dir, namespace=namespace)


def get_task(task: str) -> list[dict]:
    if task not in TASK_DATA:
        raise ValueError(f'Unsupported task type: {task}')

    if task == 'hotpotqa' and not TASK_DATA['hotpotqa']:
        loaded = load_hotpotqa_tasks(TASKS_PATH['hotpotqa'])
        if not loaded:
            raise FileNotFoundError(
                f"HotpotQA dataset not found at '{TASKS_PATH['hotpotqa']}'. "
                "Generate it with: python scripts/prepare_hotpotqa.py"
            )
        TASK_DATA['hotpotqa'] = loaded

    return TASK_DATA.get(task)

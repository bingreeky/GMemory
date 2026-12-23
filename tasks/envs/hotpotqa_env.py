from typing import Any, Literal, Optional
import re
from dataclasses import dataclass

from .base_env import BaseEnv, BaseRecorder
from .utils import LangChainWiki, match_exactly, f1_score


class HotpotQAEnv(BaseEnv):
    """Multi-turn Wikipedia ReAct environment for HotpotQA multi-hop QA."""

    def __init__(
        self,
        env_config: dict[str, Any],
        max_trials: int = 15,
        explorer: Optional[LangChainWiki] = None,
    ) -> None:
        self.env_config = env_config or {}
        self.explorer = explorer if explorer is not None else LangChainWiki()
        self.max_trials: int = max_trials
        self.config: dict[str, Any] = {}
        self.reset()

    def set_env(self, configs: dict) -> tuple[str, str]:
        if configs.get('answer') is None:
            raise ValueError('Please provide the answer for the question.')
        question = configs.get('task') if configs.get('task') is not None else configs.get('question')
        if question is None:
            raise ValueError('The configs dict should have the `task` (or `question`) attribute.')

        self.config = dict(configs)
        self.config['task'] = question
        self.reset()
        self.current_task = question

        task: str = f'Question: {question}'
        return task, task

    def reset(self) -> None:
        self.current_task: Optional[str] = None
        self.reward: float = 0.0
        self.em: bool = False
        self.f1: float = 0.0
        self.done: bool = False
        self.summary: str = ""
        if hasattr(self.explorer, 'document'):
            self.explorer.document = None
        if hasattr(self.explorer, 'lookup_str'):
            self.explorer.lookup_str = ""
        if hasattr(self.explorer, 'lookup_index'):
            self.explorer.lookup_index = 0

    def step(self, action: str) -> tuple[str, float, bool]:
        action = self.process_action(action)

        if self._parse_action_type(action) == 'thought':
            return 'OK.', 0, False

        action_type, argument = self._parse_action(action)

        if action_type == 'Finish':
            answer = self.config.get('answer', '')
            self.em = self.success_fn(argument)
            self.f1 = f1_score(argument, answer)
            if self.em:
                observation = 'Answer is CORRECT'
                self.reward = 1.0
                self.done = True
                return observation, 1.0, True
            else:
                observation = 'Answer is INCORRECT'
                self.reward = self.f1
                self.done = False
                return observation, self.f1, True

        elif action_type == 'Search':
            try:
                observation = self.explorer.search(argument).strip('\n').strip()
                self.summary = observation
            except Exception as e:
                print(e)
                observation = 'Cannot find corresponding pages.'

        elif action_type == 'Lookup':
            try:
                observation = self.explorer.lookup(argument).strip('\n').strip()
            except ValueError:
                observation = (
                    'The last page Searched was not found, so you cannot Lookup a keyword in it. '
                    'Please try one of the similar pages given.'
                )
        else:
            observation = 'Invalid Action. Valid Actions are Lookup[<topic>] Search[<topic>] and Finish[<answer>].'

        if 'Invalid Action' in observation:
            processed_reward = -1
        else:
            processed_reward = 0
        return observation, processed_reward, False

    @staticmethod
    def _parse_action_type(action: str) -> Literal['action', 'thought']:
        lowered = action.lower().strip()
        if lowered.startswith('thought') or lowered.startswith('think:'):
            return 'thought'
        return 'action'

    @staticmethod
    def process_action(action: str) -> str:
        action = action.strip().replace('<', '').split('\n')[0]
        action = action.replace('>', '').replace('OK.', '').replace('OK', '').strip()

        if HotpotQAEnv._parse_action_type(action) == 'thought':
            return action
        action = re.sub(r'^(?:action(?:\s*\d+)?)\s*:\s*', '', action, flags=re.IGNORECASE).strip()
        return action

    @staticmethod
    def _parse_action(string: str) -> tuple[Optional[str], Optional[str]]:
        pattern = r'^(\w+)\[(.+)\]$'
        match = re.match(pattern, string.strip())
        if match:
            action_type = match.group(1)
            argument = match.group(2).strip()
            return action_type, argument
        return None, None

    def success_fn(self, agent_ans: str) -> bool:
        return match_exactly(agent_ans, self.config.get('answer', ''))

    def feedback(self) -> tuple[float, bool, str]:
        done = bool(self.em)
        feedback_msg: str = 'You successfully finished this task.' if done else 'You failed the task.'
        return self.reward, done, feedback_msg


@dataclass
class HotpotQARecorder(BaseRecorder):
    def __post_init__(self):
        super().__post_init__()
        self.task = 'hotpotqa'
        self.counts = 0
        self.dones = 0
        self.rewards = 0.0

    def task_begin(self, task_id: int, task_config: dict):
        super().task_begin(task_id, task_config)

        message: str = f'---------- Task: {task_id} ----------'
        self.log(message)

    def task_end(self, reward: float, done: bool):
        self.rewards += reward
        self.dones += int(bool(done))
        self.counts += 1

        message = (
            f'reward: {reward}, ave reward: {self.rewards / self.counts}.\n'
            f'done: {done}, ave done: {self.dones / self.counts}'
        )
        self.log(message)

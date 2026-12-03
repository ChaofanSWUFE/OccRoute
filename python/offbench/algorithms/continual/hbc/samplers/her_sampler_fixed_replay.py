import random as rd

from typing import Dict, List, Optional, Union

import torch
from omegaconf import DictConfig

from .her_sampler_replay import HBC_HER_Replay_Sampler
from offbench.core.data import EpisodesDB


class HBC_HER_FixedReplay_Sampler(HBC_HER_Replay_Sampler):

    """
    固定容量 replay 版本的 HBC HER sampler。

    设计目标：
    1. 当前任务数据保持全量，避免把主任务训练也人为截断。
    2. 历史任务只保留固定数量 episode，近似小 memory CORL 设定。
    3. 其余训练/采样逻辑完全复用已有 replay sampler，尽量缩小改动面。
    """

    def __init__(
        self,
        episodes_dbs: List[EpisodesDB],
        waysteps: int,
        her_strategy: str = "uniform",
        her_strategy_params: Union[Dict[str, float], DictConfig] = {},
        percentage_episodes: float = 1.0,
        replay_episodes_per_task: int = 128,
        batch_size: int = 1,
        context_size: int = 0,
        padding_size_begin: int = 0,
        padding_size_end: int = 0,
        padding_value_begin: float = 0,
        padding_value_end: float = 0,
        reward_scale_w: float = 1.0,
        reward_scale_b: float = 0.0,
        seed: Optional[int] = None,
        device: Union[str, torch.device] = "cpu",
    ) -> None:

        if replay_episodes_per_task <= 0:
            raise ValueError("replay_episodes_per_task must be strictly positive.")

        self._replay_episodes_per_task = int(replay_episodes_per_task)
        self._current_task_percentage = float(percentage_episodes)

        super().__init__(
            episodes_dbs=episodes_dbs,
            waysteps=waysteps,
            her_strategy=her_strategy,
            her_strategy_params=her_strategy_params,
            percentage_episodes=percentage_episodes,
            batch_size=batch_size,
            context_size=context_size,
            padding_size_begin=padding_size_begin,
            padding_size_end=padding_size_end,
            padding_value_begin=padding_value_begin,
            padding_value_end=padding_value_end,
            reward_scale_w=reward_scale_w,
            reward_scale_b=reward_scale_b,
            seed=seed,
            device=device,
        )

        # 基类会把所有 episode 全量采样进来；这里重写为“当前任务全量/按比例 + 历史任务固定容量”。
        self._episodes_ids = []
        self._episodes_lengths = []
        self._n_episodes = []

        current_task_idx = len(self._episodes_dbs) - 1
        for task_idx, episodes_db in enumerate(self._episodes_dbs):
            episode_ids = list(episodes_db.get_ids())
            if task_idx == current_task_idx:
                n_episodes = int(len(episode_ids) * self._current_task_percentage)
                n_episodes = max(1, min(len(episode_ids), n_episodes))
            else:
                n_episodes = min(len(episode_ids), self._replay_episodes_per_task)

            sampled_ids = (
                episode_ids if n_episodes == len(episode_ids) else rd.sample(episode_ids, n_episodes)
            )

            self._n_episodes.append(n_episodes)
            self._episodes_ids.append(sampled_ids)
            self._episodes_lengths.append(
                {episode_id: len(episodes_db[episode_id]) for episode_id in sampled_ids}
            )

    def __repr__(self) -> str:
        repr = super().__repr__()
        repr += "\n\t* replay_episodes_per_task : {}".format(
            self._replay_episodes_per_task
        )
        repr += "\n\t* current_task_percentage : {}".format(
            self._current_task_percentage
        )
        return repr

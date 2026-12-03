import hashlib
import json
import time
import torch

from pathlib import Path

from .utils import save_agent, launch_eval_agent
from offbench.core.agent import Agent, AgentsDB
from offbench.core.data import EpisodesDB, Sampler
from offbench.core.algorithm import ContinualLearningAlgorithm
from offbench.core.logger import Logger
from offbench.utils.imports import get_class, get_arguments, instantiate_class
from omegaconf import DictConfig, ListConfig
from tqdm import tqdm
from typing import Any, Dict, List, Optional


# (Base) Hierarchical Behavior Cloning Algorithm


class HBC_Algorithm(ContinualLearningAlgorithm):
    @staticmethod
    def _selected_episode_ids(
        algo_cfg: DictConfig,
        task_idx: int,
        tasks_cfg: ListConfig,
    ) -> Optional[List[str]]:
        manifest_value = getattr(algo_cfg, "episode_selection_manifest", None)
        if manifest_value is None:
            return None
        manifest_path = Path(str(manifest_value))
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Episode selection manifest not found: {manifest_path}")
        selection_stream = str(
            getattr(algo_cfg, "episode_selection_stream", "")
        )
        if not selection_stream:
            raise ValueError("episode_selection_stream is required with episode_selection_manifest")
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            seed_payload = payload["streams"][selection_stream]["seeds"][str(algo_cfg.train_seed)]
            task_payload = seed_payload["tasks"][task_idx]
        except (KeyError, IndexError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Invalid episode selection manifest for {selection_stream} seed={algo_cfg.train_seed} task={task_idx}"
            ) from error
        task_env = str(tasks_cfg[task_idx].episodes_db_cfg.env)
        if int(task_payload["task_idx"]) != task_idx or str(task_payload["env"]) != task_env:
            raise ValueError("Episode selection manifest does not match the requested task stream")
        episode_ids = [str(episode_id) for episode_id in task_payload["episode_ids"]]
        expected_hash = str(task_payload["episode_ids_sha256"])
        actual_hash = hashlib.sha256(",".join(episode_ids).encode("utf-8")).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError("Episode selection manifest task hash does not match its IDs")
        return episode_ids

    def run(
        algo_cfg: DictConfig,
        task_idx: int,
        tasks_cfg: ListConfig,
        agent_cfg: DictConfig,
        previous_agents_db: AgentsDB,
        current_agents_db: AgentsDB,
        logger: Logger,
        verbose: bool,
    ) -> Agent:
        print()
        print("#######################################")
        print("# HBC (Hierarchical Behavior Cloning) #")
        print("#######################################")
        print()

        s = "Task : {} / {}".format(task_idx + 1, len(tasks_cfg))
        print(s)
        print("#" * len(s))

        ############
        # DEFAULTS #
        ############
        disable_tqdm: bool = not verbose
        logging_frequency: int = int(algo_cfg.logging_frequency)
        log_infos: bool = algo_cfg.log_infos
        task_cfg: DictConfig = tasks_cfg[task_idx]
        task_names: List[str] = [str(task_cfg.task_name) for task_cfg in tasks_cfg]
        train_seed: int = int(algo_cfg.train_seed)
        train_device: str = str(algo_cfg.train_device)
        run_directory: Optional[Path] = (
            None
            if ("run_directory" not in algo_cfg or algo_cfg.run_directory is None)
            else Path(str(algo_cfg.run_directory))
        )
        print("\n- TQDM Verbose is : {}".format(verbose))
        print("\n- Tasks are :")
        for task_name in task_names:
            print("  - {}".format(task_name))
        print("\n- Training for task : {}".format(task_names[task_idx]))

        train_reset_args: Dict[str, Any] = (
            {} if algo_cfg.train_reset_args is None else dict(algo_cfg.train_reset_args)
        )
        train_mode_args: Dict[str, Any] = (
            {} if algo_cfg.train_mode_args is None else dict(algo_cfg.train_mode_args)
        )
        train_mode_args["task_idx"] = task_idx
        train_save_every: int = algo_cfg.train_save_every
        train_gradient_steps: int = algo_cfg.train_gradient_steps

        #####################################
        # Creation of the agent to train... #
        #####################################
        if task_idx == 0:
            agent: Agent = instantiate_class(agent_cfg).to(train_device)
        else:
            agent: Agent = previous_agents_db.get_last_stage(
                agent_id=agent_cfg.agent_id
            ).to(train_device)
        agent.reset(algo_cfg.train_seed, **train_reset_args)
        agent.set_train_mode(**train_mode_args)
        print("\n- Agent ID is : {}\n".format(agent_cfg.agent_id))

        ####################
        # Episodes Dataset #
        ####################
        episodes_db: EpisodesDB = instantiate_class(task_cfg.episodes_db_cfg)
        sampler_class, sampler_args = (
            get_class(algo_cfg.sampler_cfg),
            get_arguments(algo_cfg.sampler_cfg),
        )
        sampler_args["episodes_db"] = episodes_db
        selected_episode_ids = HBC_Algorithm._selected_episode_ids(
            algo_cfg, task_idx, tasks_cfg
        )
        if selected_episode_ids is not None:
            sampler_args["episode_ids"] = selected_episode_ids
        sampler: Sampler = sampler_class(**sampler_args)
        sampler.initialize(verbose=verbose, desc="Initializing sampler...")
        if selected_episode_ids is not None and run_directory is not None:
            selection_audit_path = run_directory / "episode_selection.json"
            existing = {}
            if selection_audit_path.is_file():
                existing = json.loads(selection_audit_path.read_text(encoding="utf-8"))
            source_path = Path(str(algo_cfg.episode_selection_manifest))
            existing[str(task_idx)] = {
                "env": str(task_cfg.episodes_db_cfg.env),
                "episode_ids": selected_episode_ids,
                "episode_ids_sha256": hashlib.sha256(
                    ",".join(selected_episode_ids).encode("utf-8")
                ).hexdigest(),
                "selection_manifest": str(source_path),
                "selection_manifest_sha256": hashlib.sha256(
                    source_path.read_bytes()
                ).hexdigest(),
            }
            selection_audit_path.write_text(
                json.dumps(existing, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        normalizer_values = sampler.normalizer_values()
        agent = agent.set_normalizers(normalizer_values)
        prepare_task_fn = getattr(agent._policy, "prepare_for_task", None)
        if prepare_task_fn is not None:
            prepare_task_fn(sampler)
        print(sampler)

        ##################
        # TRAINING SETUP #
        ##################
        print("\n- Training configuration :")
        print("\t* training seed is : {}".format(train_seed))
        print("\t* training device is : {}".format(train_device))
        print("\t* total number of gradient steps : {}".format(train_gradient_steps))
        print("\t* save agent every {} gradient steps".format(train_save_every))

        ########
        # EVAL #
        ########
        eval_agent: bool = algo_cfg.eval_agent
        eval_first: bool = algo_cfg.eval_first
        eval_seed = int(algo_cfg.eval_seed)
        eval_device = str(algo_cfg.eval_device)
        eval_every = int(algo_cfg.eval_every)
        eval_n_episodes = int(algo_cfg.eval_n_episodes)
        eval_max_episode_steps = int(algo_cfg.eval_max_episode_steps)
        eval_gamma = float(algo_cfg.eval_gamma)
        eval_reset_args = (
            {} if algo_cfg.eval_reset_args is None else dict(algo_cfg.eval_reset_args)
        )
        eval_mode_args = (
            {} if algo_cfg.eval_mode_args is None else dict(algo_cfg.eval_mode_args)
        )
        print("\n- Evaluation configuration :")
        print("\t* evalutate agent is: {}".format(eval_agent))
        print("\t* evaluation seed is : {}".format(eval_seed))
        print("\t* evaluation device is : {}".format(eval_device))
        print("\t* evaluate agent every {} gradient steps".format(eval_every))
        print("\t* evaluate for {} episodes".format(eval_n_episodes))
        print(
            "\t* evaluate with a maximum of {} steps per episode".format(
                eval_max_episode_steps
            )
        )
        print("\t* evaluate with a discount factor of {}\n".format(eval_gamma))

        ############
        # TRAINING #
        ############

        # we will average over the last loggin_frequency batches
        total_batch_duration: float = 0.0
        total_losses: Dict[str, float] = {}
        n_batches: int = 1

        with tqdm(
            range(train_gradient_steps),
            desc=">>>>> Training...",
            disable=disable_tqdm,
        ) as pbar_train:
            for gradient_step in pbar_train:
                # saving initial agent (before training)
                ########################################

                if gradient_step == 0:
                    eval_mode_args["task_idx"] = task_idx
                    save_agent(agent, current_agents_db, gradient_step, eval_mode_args)

                # evaluation of the initial agent
                #################################

                if (gradient_step == 0) and eval_agent and eval_first:
                    for eval_task_idx, task_name in enumerate(task_names):
                        eval_mode_args["task_idx"] = eval_task_idx
                        launch_eval_agent(
                            agent,
                            task_idx,
                            eval_task_idx,
                            len(tasks_cfg),
                            pbar_train,
                            gradient_step,
                            task_name,
                            algo_cfg,
                            logger,
                            verbose,
                            eval_seed,
                            eval_device,
                            eval_n_episodes,
                            eval_max_episode_steps,
                            eval_gamma,
                            eval_reset_args,
                            eval_mode_args,
                            train_reset_args,
                            train_mode_args,
                        )

                # we perform a training step
                ############################

                start_batch = time.time()

                with torch.no_grad():
                    batch = sampler.sample_batch()
                    mask = (~batch["is_padding"]).float()
                    mask_sum = mask.sum(-1, keepdim=True)
                    if torch.any(mask_sum == 0):
                        raise ValueError(
                            "All steps are masked for some samples in the batch"
                        )
                    mask = (mask / mask_sum).unsqueeze(-1)

                losses: Dict[str, torch.Tensor] = agent.update(
                    batch=batch,
                    mask=mask,
                    gradient_step=gradient_step,
                    log_infos=log_infos,
                )

                # logging
                #########

                total_batch_duration += time.time() - start_batch

                if gradient_step == 0:
                    total_losses = {k: 0.0 for k in losses.keys()}

                for k, v in losses.items():
                    total_losses[k] += v.item()

                if (
                    (gradient_step == 0)
                    or ((gradient_step + 1) % logging_frequency == 0)
                    or ((gradient_step + 1) == train_gradient_steps)
                ):
                    for k, v in total_losses.items():
                        logger.add_scalar(
                            f"TRAINING_T{task_idx + 1}/{k}",
                            v / n_batches,
                            gradient_step + 1,
                        )
                        total_losses[k] = 0.0
                    if log_infos:
                        logger.add_scalar(
                            f"TRAINING_T{task_idx + 1}/Z1(Infos)_batches_per_second",
                            n_batches / total_batch_duration,
                            gradient_step + 1,
                        )
                        total_batch_duration = 0.0
                    n_batches = logging_frequency

                # saving the agent
                ##################

                if ((gradient_step + 1) % train_save_every == 0) or (
                    (gradient_step + 1) == train_gradient_steps
                ):
                    if (gradient_step + 1) == train_gradient_steps:
                        complete_task = getattr(agent._policy, "complete_task", None)
                        if callable(complete_task):
                            complete_task()
                    eval_mode_args["task_idx"] = task_idx
                    save_agent(
                        agent, current_agents_db, gradient_step + 1, eval_mode_args
                    )

                # eventual evaluation of the agent
                ##################################

                if eval_agent and (
                    ((gradient_step + 1) % eval_every == 0)
                    or ((gradient_step + 1) == train_gradient_steps)
                ):
                    if (gradient_step + 1) == train_gradient_steps:
                        complete_task = getattr(agent._policy, "complete_task", None)
                        if callable(complete_task):
                            complete_task()
                    for eval_task_idx, task_name in enumerate(task_names):
                        eval_mode_args["task_idx"] = eval_task_idx
                        launch_eval_agent(
                            agent,
                            task_idx,
                            eval_task_idx,
                            len(tasks_cfg),
                            pbar_train,
                            gradient_step + 1,
                            task_name,
                            algo_cfg,
                            logger,
                            verbose,
                            eval_seed,
                            eval_device,
                            eval_n_episodes,
                            eval_max_episode_steps,
                            eval_gamma,
                            eval_reset_args,
                            eval_mode_args,
                            train_reset_args,
                            train_mode_args,
                        )

        # logging size of the agent (inference and total in MB)
        logger.add_scalar(f"SIZE/inference_size", agent.inference_size(), task_idx + 1)
        logger.add_scalar(f"SIZE/total_size", agent.size(), task_idx + 1)
        logger.add_scalar(
            f"HIGH_SIZE/inference_size",
            agent._policy.high_inference_size(),
            task_idx + 1,
        )
        logger.add_scalar(
            f"HIGH_SIZE/total_size", agent._policy.high_size(), task_idx + 1
        )
        logger.add_scalar(
            f"LOW_SIZE/inference_size", agent._policy.low_inference_size(), task_idx + 1
        )
        logger.add_scalar(
            f"LOW_SIZE/total_size", agent._policy.low_size(), task_idx + 1
        )

        return agent

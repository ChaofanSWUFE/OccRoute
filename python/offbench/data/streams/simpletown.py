from omegaconf import ListConfig

TASK_NAMES = {'simpletown_topological_1': ['simpletown-maze_0', 'simpletown-maze_3', 'simpletown-maze_0', 'simpletown-maze_2', 'simpletown-maze_4', 'simpletown-maze_0', 'simpletown-maze_7', 'simpletown-maze_2'], 'simpletown_balanced_25': ['simpletown-maze_0', 'simpletown-maze_3', 'simpletown-maze_2', 'simpletown-maze_4', 'simpletown-maze_7', 'simpletown-maze_0', 'simpletown-maze_3', 'simpletown-maze_2', 'simpletown-maze_4', 'simpletown-maze_7', 'simpletown-maze_0', 'simpletown-maze_3', 'simpletown-maze_2', 'simpletown-maze_4', 'simpletown-maze_7', 'simpletown-maze_0', 'simpletown-maze_3', 'simpletown-maze_2', 'simpletown-maze_4', 'simpletown-maze_7', 'simpletown-maze_0', 'simpletown-maze_3', 'simpletown-maze_2', 'simpletown-maze_4', 'simpletown-maze_7']}

SIMPLETOWN_STREAMS = {
    name: ListConfig([
        {"task_name": task, "episodes_db_cfg": {"classname": "offbench.data.episodes_db.GodotGoalEpisodesDB", "env": task}}
        for task in tasks
    ]) for name, tasks in TASK_NAMES.items()
}

from omegaconf import ListConfig

TASK_NAMES = {'amazeville_topological_1': ['amazeville-maze_2-high', 'amazeville-maze_4-high', 'amazeville-maze_4-high', 'amazeville-maze_2-high', 'amazeville-maze_4-high', 'amazeville-maze_3-high', 'amazeville-maze_4-high', 'amazeville-maze_1-high'], 'amazeville_topological_2': ['amazeville-maze_1-low', 'amazeville-maze_1-low', 'amazeville-maze_4-low', 'amazeville-maze_3-low', 'amazeville-maze_1-low', 'amazeville-maze_2-low', 'amazeville-maze_3-low', 'amazeville-maze_2-low']}

AMAZEVILLE_STREAMS = {
    name: ListConfig([
        {"task_name": task, "episodes_db_cfg": {"classname": "offbench.data.episodes_db.GodotGoalEpisodesDB", "env": task}}
        for task in tasks
    ]) for name, tasks in TASK_NAMES.items()
}

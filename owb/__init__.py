"""Open-World Bench: common pipeline plus native Wildlands APIs."""

from gymnasium.envs.registration import register, registry

from .core.config import EnvConfig, RenderConfig, SimConfig, WorldConfig
from .env import WildlandsEnv, SkylandsEnv


def register_envs():
    # Both Wildlands ids are the one Wildlands world (Small only shrinks the images).
    for name, entry in (("OpenWorldBench/Wildlands-v0", "owb.env.wildlands_reference:make_world"),
                        ("OpenWorldBench/Wildlands-Small-v0", "owb.env.wildlands_reference:make_world_small"),
                        # Both bridge-trial ids are the one Skylands world.
                        ("OpenWorldBench/Skylands-v0", "owb.env.skylands_world:make_world"),
                        ("OpenWorldBench/Skylands-Small-v0", "owb.env.skylands_world:make_world_small")):
        if name not in registry:
            register(id=name, entry_point=entry)


register_envs()

from .bench import BenchmarkConfig, available_environments, make_env
from .bench.tasks import make_task, task_specs

__all__ = ["WildlandsEnv", "SkylandsEnv", "EnvConfig", "WorldConfig", "SimConfig", "RenderConfig", "register_envs",
           "BenchmarkConfig", "available_environments", "make_env", "make_task", "task_specs"]

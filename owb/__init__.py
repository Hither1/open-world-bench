"""Open-World Bench: common pipeline plus native Redpine APIs."""

from gymnasium.envs.registration import register, registry

from .core.config import EnvConfig, RenderConfig, SimConfig, WorldConfig
from .env import RedpineEnv, RivetcliffEnv


def register_envs():
    # Both Redpine ids are the one Redpine world (Small only shrinks the images).
    for name, entry in (("OpenWorldBench/Redpine-v0", "owb.env.redpine_reference:make_world"),
                        ("OpenWorldBench/Redpine-Small-v0", "owb.env.redpine_reference:make_world_small"),
                        # Both bridge-trial ids are the one Rivetcliff world.
                        ("OpenWorldBench/Rivetcliff-v0", "owb.env.rivetcliff_world:make_world"),
                        ("OpenWorldBench/Rivetcliff-Small-v0", "owb.env.rivetcliff_world:make_world_small")):
        if name not in registry:
            register(id=name, entry_point=entry)


register_envs()

from .bench import BenchmarkConfig, available_environments, make_env
from .bench.tasks import make_task, task_specs

__all__ = ["RedpineEnv", "RivetcliffEnv", "EnvConfig", "WorldConfig", "SimConfig", "RenderConfig", "register_envs",
           "BenchmarkConfig", "available_environments", "make_env", "make_task", "task_specs"]

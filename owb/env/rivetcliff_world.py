"""The Aster bridge trial (rivetcliff/bridge-v1) in the one Rivetcliff world.

The same world as the full-scale Tasks A and B (see
:mod:`owb.env.rivetcliff_campaign`): the trial's islands, gap, beacon and
workshop stand on its sky layer at a fixed place. This environment keeps the
construction mechanics and action/observation spaces of :class:`RivetcliffEnv`;
only the world is shared. The run seed places creatures and drives weather.
"""
from __future__ import annotations

from copy import deepcopy

from ..core.rng import RIVETCLIFF_SEED_TAG
from ..core.config import EnvConfig, RenderConfig, WorldConfig
from ..world.fauna import populate
from ..world.worldgen import Landmark, WorldGenResult
from .rivetcliff import RivetcliffEnv, default_config


def shared_world():
    """The authored one-world state, building it in this process if needed."""
    from . import rivetcliff_campaign as C
    if C.WORLD_SEED not in C._STATIC:
        env = C.RivetcliffCampaignEnv('b', C.WORLD_SEED)
        try:
            env.reset(seed=C.WORLD_SEED)
        finally:
            env.close()
    return C._STATIC[C.WORLD_SEED]


def _world_cfg():
    from .rivetcliff_campaign import WORLD_SCALE
    return WorldConfig(size_x=int(640 * WORLD_SCALE), size_y=144, size_z=int(704 * WORLD_SCALE))


class RivetcliffWorldEnv(RivetcliffEnv):
    """Gym ids OpenWorldBench/Rivetcliff-v0 and -Small-v0, and rivetcliff/bridge-v1."""

    def __init__(self, cfg: EnvConfig | None = None, render_mode="rgb_array", **overrides):
        from .rivetcliff_campaign import WORLD_SEED
        cfg = deepcopy(cfg) if cfg is not None else default_config()
        allowed = (WorldConfig(), default_config().world_cfg, default_config(True).world_cfg, _world_cfg())
        if cfg.world_cfg not in allowed:
            raise ValueError("the Rivetcliff world is fixed; world_cfg cannot be changed")
        cfg.world_cfg = _world_cfg()
        self.world_seed = WORLD_SEED
        super().__init__(cfg, render_mode, **overrides)

    def _generate_world(self):
        static = shared_world()
        w = deepcopy(static["world"])
        trial = w.meta["bridge_trial"]
        w.meta.update(deepcopy(trial["meta"]))
        organic = static["organic"]
        spawns = populate(w, organic["course"], (RIVETCLIFF_SEED_TAG + "-world", self._seed), sea_level=40,
                          heights=organic["heights"], monster_clearance=60.0, scale=4.0,
                          wildlife_band=(8.0, 40.0), wildlife_scale=10)
        landmarks = [Landmark(m.kind, m.name, m.pos, m.radius) for m in trial["landmarks"]]
        return WorldGenResult(w, tuple(trial["spawn"]), landmarks=landmarks, npc_spawns=spawns)


def make_world(**kwargs):
    return RivetcliffWorldEnv(**kwargs)


def make_world_small(**kwargs):
    """The same world with small images for CPU rollouts."""
    cfg = kwargs.pop("cfg", None)
    if cfg is None:
        cfg = default_config(True)
        cfg.render_cfg = RenderConfig(width=96, height=72, max_dist=96)
    return RivetcliffWorldEnv(cfg=cfg, **kwargs)

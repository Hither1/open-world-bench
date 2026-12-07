"""open-world-bench Teyvat: one anime-styled 3D island and its branching long-horizon tasks."""
from __future__ import annotations

__version__ = "0.1.0"

from .camera import CameraConfig, CameraState, OrbitCamera
from .character import CharacterConfig, CharacterController, CharacterState, Command, MoveState
from .env import EnvConfig, OpenWorldEnv, RewardConfig
from .events import Event
from .elements import Element, ElementalStatus, Reaction
from .party import Party, PartyConfig, ROSTER
from .quests import QuestEngine, QuestGraph
from .render import RenderSettings, make_renderer
from .terrain import Terrain, TerrainConfig
from .world import Entity, EntityKind, World, WorldConfig

__all__ = [
    "CameraConfig", "CameraState", "OrbitCamera",
    "CharacterConfig", "CharacterController", "CharacterState", "Command", "MoveState",
    "EnvConfig", "OpenWorldEnv", "RewardConfig", "Event",
    "QuestEngine", "QuestGraph",
    "RenderSettings", "make_renderer", "Terrain", "TerrainConfig",
    "Entity", "EntityKind", "World", "WorldConfig", "register_envs",
    "Element", "ElementalStatus", "Reaction", "Party", "PartyConfig", "ROSTER",
]


def register_envs() -> None:
    """Register the gymnasium ids OpenWorldBench/Teyvat-{Summit,Cleansing,Desert}-v1."""
    from gymnasium.envs.registration import register, registry

    for task in ("summit", "cleansing", "desert"):
        campaign_id = f"OpenWorldBench/Teyvat-{task.title()}-v1"
        if campaign_id not in registry:
            register(id=campaign_id, entry_point="open_world_bench.campaign_env:TeyvatCampaignEnv",
                     kwargs={"task": task}, max_episode_steps=None)


def _unused() -> None:  # pragma: no cover
    pass


try:  # registering on import keeps `gym.make` working without ceremony
    register_envs()
except Exception:  # pragma: no cover - gymnasium missing or already registered
    pass

"""Native-action, goal-first campaigns on one shared, fixed Teyvat island."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass, replace
import hashlib
import json
import string

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .architecture import Architecture
from .camera import CameraConfig, OrbitCamera
from .campaign_tasks import Campaign, GOALS, SUITE_VERSION
from .campaign_world import WORLD_SEED, shared_world, terrain_config
from .character import CharacterController
from .elements import Element
from .env import EnvConfig, OpenWorldEnv, RewardConfig
from .events import Event
from .party import Party
from .quests import Quest, QuestGraph, QuestEngine, Stage, Objective, ObjKind
from .render import RenderSettings
from .world import World, WorldConfig, CombatSystem


def plain(value):
    if is_dataclass(value): return plain(asdict(value))
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {k:plain(v) for k,v in value.items()}
    if isinstance(value, (tuple, list)): return [plain(v) for v in value]
    return value


class GateCollisions:
    """Visible seal boxes share exactly the same dimensions with collision.

    ``static`` seals belong to the other regions of the shared island. They stay
    closed in this task's world state and are not part of ``active()``."""
    def __init__(self, base, campaign, static=()):
        self.base, self.campaign = base, campaign
        self.static = list(static)
        self.buildings = base.buildings
        self._key = None
        self._closed = Architecture()

    def active(self):
        """This task's seals that are still closed."""
        result = []
        for gate in self.campaign.gates:
            requires = gate['opens']
            requires = (requires,) if isinstance(requires, str) else requires
            if not set(requires) <= self.campaign.facts:
                result.append(gate)
        return result

    def closed(self):
        """Every closed seal on the island: drawn and collided with."""
        return self.active()+self.static

    def obstacles(self):
        active = self.closed()
        key = tuple(g['id'] for g in active)
        if key != self._key:
            boxes = Architecture()
            boxes.centers = np.array([np.asarray(g['position'])+(0,g['size'][1]/2,0) for g in active]).reshape(-1,3)
            boxes.halves = np.array([np.asarray(g['size'])/2 for g in active]).reshape(-1,3)
            boxes.rotations = np.repeat(np.eye(3)[None], len(active), axis=0)
            boxes.radii = np.linalg.norm(boxes.halves[:,[0,2]], axis=1)
            self._closed, self._key = boxes, key
        return self._closed

    def resolve(self, state, radius, height):
        self.base.resolve(state, radius, height)
        self.obstacles().resolve(state, radius, height)

    def blocked(self, points, margin=.35):
        return self.base.blocked(points, margin) | self.obstacles().blocked(points, margin)


class CampaignCombat(CombatSystem):
    def attack(self, char):
        events = super().attack(char)
        if any(e.type=='swing' for e in events):
            self.world.campaign.strike_ice(char)
        return events+self.world.drain_campaign_events()

    def cast(self, char, controller, *, burst=False):
        events = super().cast(char, controller, burst=burst)
        for event in events:
            if event.type in ('skill','burst'):
                self.world.campaign.apply_element(char, Element[event.get('element').upper()])
        return events+self.world.drain_campaign_events()

    def _damage(self, enemy, damage, element):
        return self.world.campaign.damage_guard(enemy, damage, element)


class CampaignWorld(World):
    def drain_campaign_events(self):
        events = self.campaign.events[:]
        self.campaign.events.clear()
        return events

    def interact(self, char):
        self.campaign.interact(char)
        return self.drain_campaign_events()

    def update(self, char, dt, char_cfg):
        events = super().update(char, dt, char_cfg)
        self.campaign.tick(char, dt)
        return events+self.drain_campaign_events()

    def _update_enemy(self, entity, char, dt):
        site = self.campaign.sites[self.campaign.roles[entity.id][0]]
        # Anchored guardians defend their arena. Native attacks, cooldowns, range,
        # elements and damage still apply; no target selection action is added.
        if self.campaign.available(site) and site.solved and np.linalg.norm(entity.pos-char.pos)<2.5:
            return super()._update_enemy(entity, char, dt)
        entity.attack_cd = max(0.0, entity.attack_cd-dt)
        return []


class TeyvatCampaignEnv(OpenWorldEnv):
    """Three original campaign tiers; the policy gets one final goal and local cues."""
    def __init__(self, task='summit', seed=7, *, render_enabled=True, width=384, height=216,
                 geography_scale=2.0, max_steps=40000, presentation=False):
        if task not in GOALS: raise ValueError(f'task must be one of {tuple(GOALS)}')
        if not np.isfinite(geography_scale) or geography_scale<.5: raise ValueError('geography_scale must be at least 0.5')
        self.task, self.render_enabled, self.geography_scale = task, render_enabled, float(geography_scale)
        scale = self.geography_scale
        cfg = EnvConfig(seed=seed, text_obs=True, backend='soft', action_repeat=6, max_episode_steps=max_steps,
            world=WorldConfig(seed=WORLD_SEED,terrain=terrain_config(scale),
                              prop_density=.65,respawn_on_death=False,day_length=100000,start_time_of_day=.4),
            camera=CameraConfig(distance=7,far=400),
            render=(RenderSettings(width=width,height=height,march_steps=144,refine_steps=8,shadow_steps=6,
                                   supersample=2,prop_draw_distance=280,max_view_distance=400) if presentation else
                    RenderSettings(width=width,height=height,march_steps=64,refine_steps=4,shadow_steps=0,
                                   prop_draw_distance=180,max_view_distance=400)),
            reward=RewardConfig(objective=0,quest=0,shaping=0,time_penalty=0,damage_penalty=0,
                                death_penalty=0,discovery=0,finish_bonus=1))
        super().__init__(cfg)
        self.observation_space['local_text'] = spaces.Text(max_length=900,charset=string.printable)

    def _build(self, seed):
        self.rng = np.random.default_rng(seed)
        # One island for every task and seed; only fixtures and the camp differ.
        self.island = island = shared_world(self.geography_scale)
        terrain = island.terrain
        self.party = Party(self.cfg.party)
        # The world config seed names the island's visual identity; the
        # simulation stream still follows the episode seed.
        self.world = CampaignWorld(replace(self.cfg.world,seed=WORLD_SEED,terrain=terrain.cfg),
                                   terrain=terrain,props=island.props,party=self.party)
        self.world.rng = np.random.default_rng(seed*104729+7)
        self.campaign = Campaign(self.world,self.task,seed,self.geography_scale)
        self.world.campaign = self.campaign
        self.world.architecture = GateCollisions(island.architecture,self.campaign,island.closed_gates(self.task))
        self.world.combat = CampaignCombat(self.world,self.party)
        # Only the terminal receipt reaches the old quest engine. There is no
        # active intermediate objective, stage index, or global target vector.
        objective = Objective('campaign_goal',ObjKind.ACTIVATE,GOALS[self.task],targets=('campaign_final',),reward=0)
        self.graph = QuestGraph([Quest('campaign',GOALS[self.task],GOALS[self.task],[Stage([objective])],reward=0)])
        self.quests = QuestEngine(self.graph)
        self.controller = CharacterController(terrain,self.world.props,replace(self.cfg.character))
        self.camera_rig = OrbitCamera(terrain,self.world.props,self.cfg.camera)
        self.controller.architecture = self.camera_rig.architecture = self.world.architecture
        self.char = self.controller.spawn(*self.campaign.spawn_xz)
        self.cam = self.camera_rig.reset(self.char)
        self.steps = 0; self._prev_dist = None; self._used_entities = set()
        self._episode_reward = 0.; self._last_events = []; self._last_frame = None
        self._campaign_done = False

    @property
    def instruction(self):
        return GOALS[self.task]

    def _task_vector(self):
        return np.zeros(15,np.float32)

    def local_text(self):
        c = self.campaign
        inventory = ', '.join(f'{k}={v}' for k,v in sorted(c.inventory.items()) if v) or 'empty'
        parts = [f'Pack: {inventory}.']
        if self.task=='summit':
            parts.append(f'Cold: {c.cold:.0f}/100. Quartz coating: {max(0,c.charge_until-self.world.elapsed):.0f}s.')
        if self.task=='desert': parts.append(f'Slate energy: {c.slate_energy}/6.')
        if self.world.elapsed-c.feedback_time<5:
            parts.append(c.feedback)
        forward = self.cam.pivot-self.cam.eye
        forward /= max(np.linalg.norm(forward),1e-8)
        visible = []
        for e in self.world.entities.values():
            if not e.alive: continue
            delta = e.pos+(0,1,0)-self.cam.eye
            distance = np.linalg.norm(e.pos-self.char.pos)
            if distance>24 or delta@forward/max(np.linalg.norm(delta),1e-8)<.70: continue
            samples = self.cam.eye+np.linspace(.08,.92,12)[:,None]*delta
            if np.any(samples[:,1]<self.world.terrain.height_at(samples[:,0],samples[:,2])): continue
            if self.world.architecture.blocked(samples,margin=0).any(): continue
            visible.append((distance,e.label+(' [active]' if e.used else '')))
        if visible:
            parts.append('Visible: '+'; '.join(f'{label} ({d:.0f}m)' for d,label in sorted(visible)[:5])+'.')
        return ' '.join(parts)[:900]

    def _observe(self):
        if self.render_enabled:
            out = super()._observe()
        else:
            # Without 3-D rendering the screen is blank, but the map UI still works.
            blank = np.zeros((self.cfg.render.height,self.cfg.render.width,3),np.uint8)
            out = dict(rgb=self._screen(blank),
                       proprio=self._proprio(),party=self.party.as_vector(),task=self._task_vector())
        out.update(instruction=self.instruction,local_text=self.local_text())
        return out

    def _info(self, events=None):
        c = self.campaign
        return dict(instruction=self.instruction,success='final' in c.facts,
                    quest_completion=len(c.facts)/len(c.milestones),quests_done=int('final' in c.facts),
                    objectives_done=len(c.facts),inventory=dict(c.inventory),episode_reward=self._episode_reward,
                    events=[e.type for e in (events or [])],
                    event_details=[dict(type=e.type,**plain(e.payload)) for e in (events or [])],
                    seed=self._episode_seed,suite_version=SUITE_VERSION,**self._map_info())

    def step(self, action):
        if self._campaign_done: raise gym.error.ResetNeeded('reset after campaign termination or truncation')
        result = super().step(action)
        self._campaign_done = result[2] or result[3]
        return result

    def state_digest(self):
        state = dict(campaign=self.campaign.state(),character=vars(self.char),camera=vars(self.cam),
                     world_rng=self.world.rng.bit_generator.state,episode_rng=self.rng.bit_generator.state,
                     campaign_rng=self.campaign.rng.bit_generator.state,
                     attack_cooldown=self.world._player_attack_cd,
                     party=vars(self.party),time=self.world.elapsed,time_of_day=self.world.time_of_day,
                     steps=self.steps,quest=self.quests.snapshot(),episode_reward=self._episode_reward,
                     terminal=self._campaign_done,entities=self.world.entities)
        return hashlib.sha256(json.dumps(plain(state),sort_keys=True,allow_nan=False).encode()).hexdigest()

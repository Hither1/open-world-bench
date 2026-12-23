"""Goal-first campaign contracts. Fixture placement below is only for unit tests;
feasibility traces use the native-action controller without state writes.
"""
from copy import deepcopy

import gymnasium as gym
import numpy as np
import pytest

from open_world_bench.campaign_env import TeyvatCampaignEnv
from open_world_bench.campaign_policy import CampaignReferencePolicy
from open_world_bench.campaign_tasks import GOALS, ELEMENTS
from open_world_bench.elements import Element


def make(task):
    return TeyvatCampaignEnv(task,seed=7,render_enabled=False,geography_scale=.5,width=16,height=12)


def stand(env, eid):
    env.char.pos = env.world.get(eid).pos.copy()+np.array((0,0,1.2),np.float32)
    env.char.vel[:] = 0
    env.char.yaw = 0


def use(env, eid):
    stand(env,eid)
    env.campaign.interact(env.char)


def solve(env, site):
    for value in env.campaign.sequence(site):
        element = Element(value)
        stand(env,site.entities[element.name.lower()])
        env.campaign.apply_element(env.char,element)


def transmit(env, sid):
    site = env.campaign.sites[sid]
    use(env, site.entities['mural'])
    solve(env, site)
    use(env, site.entities['altar'])
    assert site.finished


@pytest.mark.parametrize('task,count',[('summit',9),('cleansing',17),('desert',24)])
def test_goal_only_contract_idle_failure_and_determinism(task,count):
    with make(task) as env:
        obs,info = env.reset(seed=7)
        assert env.observation_space.contains(obs)
        assert obs['instruction']==GOALS[task]
        assert len(env.campaign.milestones)==count
        assert not np.any(obs['task']) and env.objective_target() is None
        assert not {'sites','sequence','facts','position','target'} & info.keys()
        initial = env.state_digest()
        before_rng = deepcopy(env.campaign.rng.bit_generator.state)
        policy = CampaignReferencePolicy(env)
        policy(obs)
        assert env.state_digest()==initial  # Oracle itself may not mutate the simulator.
        assert env.campaign.rng.bit_generator.state==before_rng
        for _ in range(5):
            obs,reward,done,truncated,info=env.step(policy.neutral())
            assert reward==0 and not done and not truncated
            assert obs['instruction']==GOALS[task] and not obs['task'].any()
        assert not env.campaign.facts and not env.campaign.verify()['success']
        env.reset(seed=7)
        assert env.state_digest()==initial
        env.reset(seed=19)
        assert env.state_digest()!=initial


def test_mast_requires_local_log_correct_frequency_and_all_lines_for_link():
    with make('summit') as env:
        env.reset(seed=7)
        c = env.campaign
        use(env, 'base_0:sample')
        assert not c.facts
        use(env, 'meter:tool')
        mast = c.sites['mast_0']
        stand(env, mast.entities['aerial'])
        c.apply_element(env.char, Element(mast.relay_element))
        assert not mast.finished
        use(env, 'base_0:sample')
        stand(env, mast.entities['aerial'])
        c.apply_element(env.char, next(e for e in ELEMENTS if int(e) != mast.relay_element))
        assert not mast.finished
        c.apply_element(env.char, Element(mast.relay_element))
        assert mast.finished
        use(env, 'link:switch')
        use(env, 'final:radio')
        assert 'link' not in c.facts and 'final' not in c.facts


def test_cold_requires_warmth_and_does_not_award_progress():
    with make('summit') as env:
        env.reset(seed=7);c=env.campaign
        env.char.pos=env.world.ground_pos(120,120);c.cold=99.9
        hp=env.char.hp;c.tick(env.char,1)
        assert env.char.hp<hp and c.metrics['cold_damage']>0
        use(env,'camp:fire')
        assert c.cold==0 and not c.facts


@pytest.mark.parametrize('order', [('inlet', 'west'), ('jetty', 'east')])
def test_either_branch_can_go_first_but_both_are_required(order):
    with make('cleansing') as env:
        env.reset(seed=7)
        c = env.campaign
        use(env, 'meter:tool')
        use(env, order[1] + ':mural')
        assert not c.sites[order[1]].installed
        for sid in order:
            transmit(env, sid)
        use(env, 'forecast:mural')
        use(env, 'final:broadcast')
        assert not c.sites['forecast'].installed and 'final' not in c.facts


def test_channel_tuning_requires_local_casts_and_a_reading():
    with make('cleansing') as env:
        env.reset(seed=7)
        c = env.campaign
        use(env, 'meter:tool')
        site = c.sites['jetty']
        solve(env, site)
        assert site.progress == 0
        use(env, site.entities['mural'])
        c.apply_element(env.char, Element(site.sequence[0]))
        assert site.progress == 0
        solve(env, site)
        assert site.solved and not site.finished


def test_desert_guard_remains_shielded_until_circuit_is_solved():
    with make('desert') as env:
        env.reset(seed=7)
        c = env.campaign
        enemy = env.world.get(c.sites['temple_0'].entities['guard'])
        c.damage_guard(enemy, 1000, Element.NONE)
        assert enemy.alive and enemy.hp == enemy.max_hp


def test_desert_permission_and_charge_gates_and_recovery():
    with make('desert') as env:
        env.reset(seed=7);c=env.campaign;s=c.sites['temple_2']
        use(env,'slate:tool');use(env,'calibration:console');use(env,s.entities['archive'])
        assert c.inventory['clearance_rank']==1 and 'rank_two' not in c.facts
        assert 'temple_2_record' not in c.facts
        for sid in ('temple_2','temple_0','temple_1','temple_4','temple_3'):
            site=c.sites[sid]
            if c.slate_energy<1: use(env,'camp:recharge')
            use(env,site.entities['altar']);solve(env,site)
            c.damage_guard(env.world.get(site.entities['guard']),1000,Element.NONE)
            use(env,site.entities['altar'])
        use(env,'calibration:console')
        assert c.inventory['clearance_rank']==2
        c.slate_energy=1;use(env,s.entities['archive'])
        assert 'temple_2_record' not in c.facts and c.slate_energy==1
        use(env,'oasis:recharge')
        assert c.slate_energy == 1
        use(env,'camp:recharge')
        stand(env,s.entities['archive'])
        c.apply_element(env.char,Element(s.archive_element))
        use(env,s.entities['archive']);use(env,s.entities['archive'])
        assert c.slate_energy==4 and c.inventory['temple_2_record']==1
        assert 'final' not in c.facts


def test_final_door_never_overlaps_its_own_unlocking_receivers():
    with make('desert') as env:
        env.reset(seed=7)
        site=env.campaign.sites['zenith']
        for role in ('altar','mural','ember','tide','gale','guard'):
            point=env.world.get(site.entities[role]).pos+(0,1,0)
            assert not env.world.architecture.obstacles().blocked([point],margin=.6)[0]


def test_shared_adapter_and_gym_registration_have_no_oracle_goal():
    from owb import make_env
    with make_env('sparshoal',task='gale',variant='small',image_size=(16,12),max_steps=4) as env:
        obs,info=env.reset(seed=7)
        assert env.observation_space.contains(obs)
        assert GOALS['cleansing'] in obs['instruction'] and 'Pack:' in obs['instruction']
        assert not obs['goal'].any()
    with gym.make('OpenWorldBench/Teyvat-Desert-v1',render_enabled=False,geography_scale=.5,width=16,height=12) as env:
        obs,info=env.reset(seed=7)
        assert env.observation_space.contains(obs)
        assert not info['success']


def test_cycles_snapshot_has_actual_seals_and_does_not_change_simulation():
    from owb.render.scene_export import capture_scene
    with make('cleansing') as env:
        env.reset(seed=7);before=env.state_digest()
        scene=capture_scene(env,width=320,height=180)
        assert env.state_digest()==before
        assert scene.metadata['campaign']['task']=='cleansing'
        assert scene.metadata['campaign']['active_seals']
        for mesh in scene.meshes:
            assert np.isfinite(mesh['triangles']).all()


def test_terminal_reward_is_sparse_and_cannot_be_collected_twice():
    with make('cleansing') as env:
        env.reset(seed=7);c=env.campaign
        use(env,'meter:tool')
        for sid in ('jetty', 'east', 'inlet', 'west', 'forecast'):
            transmit(env, sid)
        _,reward,done,truncated,_=env.step(CampaignReferencePolicy.neutral())
        assert reward==0 and not done and not truncated
        use(env,'final:broadcast')
        _,reward,done,truncated,info=env.step(CampaignReferencePolicy.neutral())
        assert reward==1 and done and not truncated and info['success']
        assert c.verify()['success']
        with pytest.raises(gym.error.ResetNeeded): env.step(CampaignReferencePolicy.neutral())
        c.sites['east'].finished = False
        assert 'incomplete weather network' in c.verify()['failures']


def test_step_limit_is_unsuccessful_and_requires_reset():
    with TeyvatCampaignEnv('summit',render_enabled=False,geography_scale=.5,
                          width=16,height=12,max_steps=1) as env:
        env.reset(seed=7)
        _,reward,done,truncated,info=env.step(CampaignReferencePolicy.neutral())
        assert reward==0 and not done and truncated and not info['success']
        with pytest.raises(gym.error.ResetNeeded): env.step(CampaignReferencePolicy.neutral())


def test_state_digest_includes_continuous_cooldowns_and_elemental_status():
    with make('cleansing') as env:
        env.reset(seed=7);before=env.state_digest()
        env.party.members[0].skill_cd=.123
        assert env.state_digest()!=before
        env.party.members[0].skill_cd=0.0
        assert env.state_digest()==before
        enemy=env.world.get(env.campaign.sites['inlet'].entities['ember'])
        enemy.elemental.aura.charge+=.125
        assert env.state_digest()!=before


@pytest.mark.parametrize('scale',[.5,2.0])
def test_desert_final_arena_has_walkable_terrain_through_guard_and_archive(scale):
    with TeyvatCampaignEnv('desert',render_enabled=False,geography_scale=scale,
                          width=16,height=12) as env:
        env.reset(seed=7)
        site=env.campaign.sites['zenith']
        # The final puzzle, guardian approach and archive must not lie on the coast.
        for role in ('altar','ember','tide','gale','guard'):
            p=env.world.get(site.entities[role]).pos
            for dz in np.linspace(-3,3,13):
                assert env.world.terrain.slope_at(p[0],p[2]+dz)<np.radians(env.cfg.character.max_walk_slope_deg)
        p=env.world.get('final:atlas').pos
        assert p[1]>env.world.terrain.cfg.sea_level+2

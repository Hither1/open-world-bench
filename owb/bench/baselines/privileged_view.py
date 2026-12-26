"""Privileged-state observations for model upper-bound pilots.

This is a separate, explicitly labelled condition: it reads evaluator-side state
(true roles, world positions, mechanism state, hidden rule constants and the
events/failure reasons of the previous decision) for the current milestone. It
never supplies reference actions, plans, or scripted controller output; the model
still chooses every primitive action. Results under this condition measure
control and execution given full task knowledge, not discovery or memory.
"""
import numpy as np

from ...env.redpine_reference import Y as WILD_GROUND, plain

NOISE = {'land', 'jump', 'apple_fell', 'npc_denned', 'npc_emerged', 'magnetic_move', 'craft_moved',
         'horse_spooked', 'swing'}


def _r(v, n=2):
    return np.round(np.asarray(v, float), n).tolist()


def feedback(events, limit=15):
    """Events from the previous decision's primitive actions; motion spam is summarised."""
    kept, moves = [], 0
    for e in events:
        if e['type'] in ('magnetic_move', 'craft_moved'):
            moves += 1
        elif e['type'] not in NOISE:
            kept.append(plain(e))
    out = dict(events=kept[-limit:])
    if moves:
        last = next(e for e in reversed(events) if e['type'] in ('magnetic_move', 'craft_moved'))
        out['motion_steps'] = moves; out['last_motion'] = plain(last)
    return out


REDPINE_RULES = {
    'clue': 'inspect the milestone inspect control (and inspect_west on A06) within 3.2m and visible.',
    'balance': ('5 controls (bleed, brake, trim, pin, release) and alloy slabs (iron/copper/lead/tin/bronze, permutation '
                'of 90/140/190/240/290 kg; A02/A04 spawn 3-slab subsets with a 2-slab scale minimum and A04 states the '
                '5th-alloy relation). If state.seized, operate bleed first. On Mark I (state.mark == 1): brake, load '
                'slabs summing to target_mass +/- 1 kg inside support_zone (avoiding v2 corroding_material when '
                'state.wet), trim iff state.heavy (>320 kg), pin, release. On Mark II (state.mark == 2; A04 practice '
                'bench and A09): trim BEFORE brake, with swapped symbols. No sheet states that order: A04 is a '
                'harmless practice bench (click-or-trip feedback only) where it is worked out by trial; the A06 '
                'East addendum names the swapped crests afterwards. Delayed transfer sites defer validation until '
                'release with neutral feedback and deal 10-15 HP on trip. Keep valid 2 s; install parts after '
                'release.'),
    'thermal': ('5 controls (vent, purge, damper, heat, exposed_heat). On Mark I (state.mark == 1): vent, then purge '
                'iff state.soot == "fouled", then damper iff state.flue_mode == "damp" or weather is rain/storm. On '
                'Mark II (state.mark == 2; A05 practice shaft and A10): operate damper BEFORE purge, with swapped '
                'symbols. No sheet states that order: A05 is a harmless practice shaft (click-or-reset feedback '
                'only) where it is worked out by trial; the A06 West addendum names the swapped crests afterwards. '
                'On A10 first cool the embedded Mark II pressurized cooling manifold at (108, 96) using basin_map + '
                'Mark II flow swap until temperature <= 45 C. Delayed transfer sites defer '
                'validation with strictly neutral feedback and deal 10-15 HP on fault. Glide to state.landing (A10 '
                'hearth extinguishes on landing). In Task A a lit hearth breathes (see plume): it surges for '
                'plume.surge_actions primitive actions every plume.period actions, starting plume.first_surge_delay '
                'actions after the heat action, and lifts a glider only if the canopy deploys inside the shaft column or over the hearth '
                'during the first plume.catch_actions actions of a surge. A jump with glide held deploys the canopy '
                'plume.deploy_lead actions later, so jump when plume.actions_to_next_surge == plume.deploy_lead. A '
                'canopy deployed later in a surge gets no lift; one deployed in a slack plume resets the shaft '
                '(-15 HP on A10). No sheet states the beat: A03 explains the principle on a fault, A05 is harmless '
                'practice, A10 is the penalized test. On B23, enter the 4-symbol master interlock before opening B22 inlet.'),
    'flow': ('if state.pressurized, operate equalize once with all outlets closed before routing; toggle outlets to match '
             'state.expected_mask; operate equalize again; then operate inlet. On A06, also inspect both East and West '
             'survey plaques. Delayed transfer sites defer fault checks until inlet and deal 10-15 HP on surge. Keep '
             'valid 5 s; install consumed parts if any.'),
    'cool': 'as flow; keep valid until temperature <= 45 C.',
    'prepare': 'as flow for storm-revised basin pair (pressurized: pre-equalize, set outlets, equalize) and leave inlet closed.',
    'calibrate': ('inspect intake plaque, install both repair parts, complete WM-WA11 (remap + gust shift on deck dial; '
                  'rotates on wrong entry), enter the 4-symbol interlock (Mark I role + Mark II swapped role + 2 '
                  'retrospective sector-filtered summed telemetry crest ranks across all 35 channels of A01-A06 West) '
                  'on ikey0..4, select mark and band for the superseded v3 intake_regime from A08 cache dispatch + A06 '
                  'East ledger + A01 rain contingency (+1 band mod 3 when raining), then engage and stay 5 s.'),
    'station': 'operate/interact with the required coupling in the satchel; complete WM-WB15 (remap + pitch shift) and run 5 s.',
    'exchange': ('interact with the real locker/cache (avoid decoy caches at other courtyards) while carrying required '
                 'inputs. On A07, unlock WM-WA07 by reversing the 6-digit board code, applying the cipher plate A swap, '
                 'then adding the alternating cipher plate B shifts (mod 10; wrong entry rotates the code). On A08, '
                 'enter the 4-symbol cache lock from A06 West on ckey0..4 before opening the real cache: the three '
                 'Mark I family roles, then the crest answering its sector-filtered summed telemetry rank query over '
                 'all 7 station sheets. A wrong cache or a wrong lock entry seals every ranger cache for 60 s.'),
    'report': 'after verifying the drained road (south then north), interact with the active (superseded v3 in A; B01 refuge in B) beacon.',
    'cook': 'cook dishes giving cold_resist and heat_resist with the site campfire (site_x-2, ground, site_z+2) lit.',
}


def redpine(env, events):
    m = env.current
    if m is None:
        return dict(objective=None, feedback=feedback(events))
    x, z = m.site; s = m.state
    controls = []
    for role, tid in m.targets.items():
        obj = env.targets[tid]; pos = obj['pos']
        if role.startswith('weight'):
            pos = env.bodies.get(s['bodies'][int(role[6:])]).pos
        controls.append(dict(id=tid, role=role, symbol=obj['symbol'], pos=_r(pos),
                             reachable=bool(env._reachable(pos, 4 if role.startswith('weight') else 3.2))))
    clue_text = env.clue(m)
    if m.id == 'A06':
        clue_text = clue_text + ' | ' + env.clue(m, role='inspect_west')
    out = dict(objective=dict(id=m.id, title=m.title, kind=m.kind, site=[x, WILD_GROUND, z],
                              prerequisites=list(m.prereqs), prerequisites_met=bool(env.eligible(m)),
                              consumes=list(m.consumes), gives=list(m.gives)),
               clue=clue_text, state=plain({k: v for k, v in s.items() if k != 'bodies'}),
               controls=controls, rule=REDPINE_RULES.get(m.kind, ''), satchel=dict(env.satchel),
               holding_body=env.held is not None, feedback=feedback(events))
    if m.kind == 'thermal' and getattr(env, 'plume_beat', None):
        from ...env.redpine_reference import PLUME_CATCH_TICKS, PLUME_SURGE_TICKS
        period, delay = env.plume_beat
        out['plume'] = dict(period=period, first_surge_delay=delay, surge_actions=PLUME_SURGE_TICKS,
                            catch_actions=PLUME_CATCH_TICKS, deploy_lead=2, lit=bool(s['heat']))
        if s['heat']:
            ticks = env._plume_ticks(m)
            out['plume']['actions_to_next_surge'] = int(-ticks if ticks < 0 else (-ticks) % period)
    if m.kind == 'balance':
        out['support_zone'] = dict(x=[x+2.4, x+4.7], z=[z+.5, z+4.7], ground_y=WILD_GROUND,
                                   required_load_kg=s['target_mass'])
        out['bodies'] = []
        for bid in s['bodies']:
            b = env.bodies.get(bid)
            out['bodies'].append(dict(body=bid, pos=_r(b.pos), mass=float(b.data.get('mass', b.spec.mass)),
                                      material=b.data.get('material'), held=bool(b.held),
                                      resting=bool(b.resting), half_extent=_r(b.half)))
    return out


RIVETCLIFF_RULES = {
    'clue': 'inspect the milestone control.',
    'raft': ('pick each loose part of this craft and mount(target=raft, option=slot): slots 0 and 1 take pontoons, '
             'slot 2 the fan (orientation turn must be 0), slot 3 the cell. Supported when pontoon capacity >= 160 kg + '
             'cargo mass, fan turn 0 and charge > 0. The first workshop cell arrives nearly flat: charge the craft by '
             'attack-striking its mounted fan within 3.4m of the craft; a strike 0.5-1.5 s after the previous strike adds '
             '45, later adds 12 (from rest), sooner jams (-10). Each metre driven costs 0.25 charge. load(target=raft) '
             'with the cargo within 6m. Stand on the deck, drive(target=raft) with build_move sign on ONE horizontal '
             'axis (east or south), then repeat none; the craft moves 1m per action over water only, following '
             'route waypoints. Stop exactly on destination (within 0.1m) and unload(target=raft). Done when cargo is '
             'unloaded at the destination.'),
    'ascend': ('stand at state.launch under the gallery and ascend (empty hands, 20 stamina) to land within 2m of '
               'state.upper, then use the control there.'),
    'stage': ('assemble and load a return craft as for raft, drive it at least 8m and back to its exact origin, then '
              'use(target=raft) to moor it.'),
    'dock': 'use the control with authorization and lamp in the satchel.',
    'extract': 'after the vault is open and the cradle is in the satchel, use the control to free the core.',
    'freight': 'haul the core within 6m of the freight deck, then use(target=freight) to load and raise it.',
    'hoist': 'bring the core onto the hoist deck (use freight target), then use the control on the gallery to raise it.',
    'calibrate': 'with the core at the observatory, use the control with option = calibration from the A07 clue.',
    'return': 'load the core onto the staged return craft, drive to its destination and unload.',
}


def rivetcliff_owners(env, m):
    """The milestone's craft (if any) and the target owners that belong to it."""
    s = m.state; rid = s.get('raft') if isinstance(s.get('raft'), str) else (m.id if m.id in env.rafts else None)
    return rid, {m.id, f'{m.id}_ballast'} | ({rid, f'{rid}_ballast'} if rid else set())


def rivetcliff(env, events):
    m = env.current
    if m is None:
        return dict(objective=None, feedback=feedback(events))
    s = m.state; rid, owners = rivetcliff_owners(env, m)
    targets = []
    for tid, obj in sorted(env.targets.items()):
        near = np.linalg.norm(obj['pos']-env.agent.pos) < 40
        if obj['owner'] not in owners and not near:
            continue
        entry = dict(id=tid, role=obj['role'], owner=obj['owner'], pos=_r(obj['pos']),
                     reachable_4_5m=bool(env._reachable(obj['pos'], 4.5)), reachable_6m=bool(env._reachable(obj['pos'], 6)))
        if obj['role'] == 'part':
            p = env.parts[obj['part']]
            entry.update(kind=p['kind'], capacity=p['capacity'], mounted=p['mounted'], turn=p['turn'],
                         held=env.held_part == obj['part'])
        if obj['role'] == 'cargo' and obj['owner'] in env.cargo:
            c = env.cargo[obj['owner']]; entry.update(mass=c['mass'], parent=c['parent'], anchored=c['anchored'], pos=_r(c['pos']))
        targets.append(entry)
    out = dict(objective=dict(id=m.id, title=m.title, kind=m.kind, layer=m.layer, pos=_r(m.pos)),
               clue=env.clue(m), state=plain(s), targets=targets, rule=RIVETCLIFF_RULES.get(m.kind, ''),
               satchel=dict(env.satchel), held_part=(env.parts[env.held_part]['kind'] if env.held_part else None),
               towing=env.hauling, feedback=feedback(events))
    if rid and rid in env.rafts:
        r = env.rafts[rid]
        out['craft'] = dict(id=rid, target=r['target'], pos=_r(r['pos']), origin=_r(r.get('origin_pos', r['pos'])),
                            slots=[env.parts[p]['kind'] if p else None for p in r['parts']], charge=round(r['charge'], 2),
                            cargo=r['cargo'], cargo_id=r['cargo_id'], travel=r['travel'], moored=r['moored'],
                            supported=bool(env.craft_valid(r)), on_deck=bool(env.on_deck(r)),
                            driving=bool(r.get('driving')), destination=_r(r.get('destination', [])),
                            route=[_r(q) for q in r.get('route', [])],
                            seconds_since_fan_strike=(round(env.elapsed-r['spun'], 2) if 'spun' in r else None))
    return out

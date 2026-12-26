"""Executable Redpine Patrol reference courses, using native movement and physics.

This is a compact authored implementation of the 12/24 milestone designs.
The privileged controller is separate. No action can set progress or teleport.
Mechanisms are local, recoverable state machines with physical loads/landings.
"""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
from itertools import permutations
import json
import numpy as np
from gymnasium import spaces
from ..core.rng import REDPINE_SEED_TAG
from .redpine import RedpineEnv, COMMANDS as BASE_COMMANDS
from ..core.config import EnvConfig, WorldConfig, RenderConfig, SimConfig
from ..render.camera import chase_camera, creature_boxes, entity_boxes
from ..core import blocks as B
from ..core.working_memory import WorkingMemoryProbe, probe_rng, summaries as wm_summaries
from ..physics.collide import box_collides
from ..world.worldgen import generate, Landmark
from ..world.fauna import populate
from ..sim.riding import COMMANDS as RIDING_COMMANDS
from ..world.organic import (Road, blob, rounded_box, shape_course, top_solid, unit, carve_river,
                             settle_water, assert_water_contained, water_top)
from scipy import ndimage

# Riding commands are appended last: traces store integer command indices.
# Afternoon starts chosen so each course spends its first half in daylight
# and crosses dusk (monsters leave their dens) before it ends.
START_TIME = {'a': .66, 'b': .55}
COMMANDS = BASE_COMMANDS + ('inspect', 'operate', 'grip', 'drag', 'drop', 'install') + RIDING_COMMANDS
Y = 29.0


def plain(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, dict): return {str(k): plain(v) for k,v in x.items()}
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    if isinstance(x, set): return sorted(x)
    return x


# Player-facing interaction feedback: what a player would see or hear when a
# lever moves, a socket refuses or a magnet slips. It replaces evaluator reason
# codes with diegetic text and reveals no hidden constants; observation text
# never enters the state digest, so replay and digests are unaffected.
INTERACTIONS = ('inspect', 'operate', 'grip', 'drag', 'drop', 'install')
REFUSALS = {
    'target out of reach or occluded': 'out of reach or blocked from here',
    'unknown interaction target': 'there is no such object here',
    'mechanism prerequisites incomplete': "it won't move yet",
    'cannot grip target': "the magnet can't hold that",
    'not an installation socket': 'there is nothing to install into',
    'parts already installed': 'already installed',
    'support lock before installation': 'the socket is locked',
    'reach service deck first': "it can't be installed from here",
    'required repair parts missing': "you don't have the parts it needs",
    'required coupling missing': "you don't have the coupling it needs",
    'exchange input missing': "you don't have what the locker asks for",
    'plume above safe launch temperature': 'too hot to light safely',
    'isolate inlet before rerouting': "the valve won't turn while the inlet is open",
    'install both repair parts first': 'it needs its repair parts installed first',
    'locker empty': 'the locker is empty',
    'commission required': 'locked: it needs a commission',
    'verify the drained road first': 'not yet',
    'inspect this source instead': 'nothing to operate; it can be read',
    'no held magnetic body': 'the magnet holds nothing',
    'magnetic tether range': "the magnet's tether won't reach further",
    'body collision': 'the slab is blocked',
    'another body blocks movement': 'the slab is blocked',
    'dismount first': 'dismount first',
    'locker keypad locked': 'the locker is locked',
    'bays not released': 'the bay is locked; the yard office has not released it',
    'clue not yet available': 'no dispatch posted here yet',
    'nothing inscribed here': 'nothing inscribed here; inspect the site plaque',
    'interlock locked': 'the master interlock must be unlocked first',
    'rotor pitch not set': 'the intake rotor pitch dial must be set first',
    'workshop shut': 'the workshop is shut now its job is done; the controls are locked',
    'ranger caches sealed': 'the ranger caches are sealed for a minute after a wrong entry',
}
NO_EFFECT = ('not a counterweight control', 'not a shaft control', 'not a flow control')
TRAINING_SITES = frozenset({'A02', 'A03', 'A06', 'B02', 'B04', 'B06'})
# Task A, v10: Mark II practice benches. No sheet states the Mark II step order any more; the agent
# works it out here by trial, before the A06 addenda name the swapped crests. Feedback is
# outcome-only (a control clicks, or the mechanism trips and resets) and a fault does no harm.
PRACTICE_SITES = frozenset({'A04', 'A05'})
PRACTICE_NOTE = 'faults here do no harm; work out by trial how it differs from Mark I'
# Task A, v11: a lit hearth breathes. Its plume surges for PLUME_SURGE_TICKS primitive actions once
# every `period` actions, counted from the action that lit it, and lifts a glider only if the canopy
# opens inside the shaft during the first PLUME_CATCH_TICKS actions of a surge. A canopy opened later
# in a surge gets no lift; one opened in a slack plume smothers the hearth and resets the shaft. The
# beat (period, first-surge delay) is drawn once per seed and shared by every Task A shaft, so the
# timing practised at A03 and A05 is the timing tested at A10. No sheet states it.
PLUME_PERIODS = (26, 28, 30, 32, 34)
PLUME_FIRST_SURGE = (9, 18)          # the first surge starts this many actions after lighting (half-open)
PLUME_SURGE_TICKS = 8
PLUME_CATCH_TICKS = 2
DEFERRED_SITES = frozenset({'A09', 'A10', 'B13', 'B14', 'B16', 'B17', 'B18', 'B21', 'B22', 'B23'})
SYMBOLS = ('sun', 'wave', 'leaf', 'star', 'ring')
BALANCE_ROLES = ('brake', 'trim', 'pin', 'release', 'bleed')
THERMAL_ROLES = ('vent', 'purge', 'damper', 'heat', 'exposed_heat')
FLOW_ROLES = ('inlet', 'equalize', 'outlet0', 'outlet1', 'outlet2')
SLAB_MATERIALS = ('iron', 'copper', 'lead', 'tin', 'bronze')
SLAB_MASS_POOL = (90, 140, 190, 240, 290)
HEAVY_THRESHOLD = 320
REGIMES = ('glacial', 'silty', 'mineral')
DISTRICTS = ('North Pass', 'West Ridge', 'East Gate', 'South Weir', 'High Fen')
REFUGES = ('Reedbank', 'Alderford', 'Stonehollow')
STATION_IDS = ('A01', 'A02', 'A03', 'A04', 'A05', 'A06_east', 'A06_west')
STATION_NAMES = {
    'A01': 'Reedbank Post',
    'A02': 'Timbermill Lift',
    'A03': 'Ashvent Gallery',
    'A04': 'Millrace Gate',
    'A05': 'Highflue Shaft',
    'A06_east': 'East Watchtower',
    'A06_west': 'West Archive Court',
}
TELEMETRY_METRICS = (
    ('pressure', 'pressure (p)'),
    ('temp', 'temp (t)'),
    ('flow', 'flow (f)'),
)
TELEMETRY_RANKS = (
    ('highest', -1),
    ('2nd-highest', -2),
    ('lowest', 0),
    ('2nd-lowest', 1),
)
CACHE_COURTS = (
    ((80, 60), 'beside the cook pot at the central kitchen court'),
    ((52, 60), 'at the western yard court'),
    ((136, 96), 'by the stone arch at the eastern causeway'),
    ((24, 60), 'at the western coastal depot court'),
    ((52, 128), 'at the southern marsh basin court'),
)
# Task A, v9: a wrong ranger cache or a wrong cache-lock entry seals every ranger
# cache for this many simulated seconds, so guessing costs time, not only health.
CACHE_SEAL_SECONDS = 60.0
SHEET_COLLECTED = 'The dispatch sheet has been collected.'
RESERVE_DECOY_POS = ((136.5, Y + 1, 62.0), (136.5, Y + 1, 128.5))
ROLE_LABELS = {
    ('balance', 'brake'): 'counterweight pawl-lock',
    ('balance', 'trim'): 'counterweight heavy-trim',
    ('balance', 'pin'): 'counterweight collar-latch',
    ('balance', 'release'): 'counterweight release',
    ('balance', 'bleed'): 'counterweight bleed valve',
    ('thermal', 'vent'): 'thermal flue-shutter',
    ('thermal', 'purge'): 'thermal soot-purge',
    ('thermal', 'damper'): 'thermal baffle',
    ('thermal', 'heat'): 'thermal sheltered-hearth',
    ('thermal', 'exposed_heat'): 'thermal exposed-hearth',
    ('flow', 'equalize'): 'manifold equalizer',
    ('flow', 'inlet'): 'manifold main inlet',
    ('flow', 'outlet0'): 'manifold conduit 1',
    ('flow', 'outlet1'): 'manifold conduit 2',
    ('flow', 'outlet2'): 'manifold conduit 3',
}
# Control posts carry their symbol as a painted colour (policy view only).
SYMBOL_COLOURS = {'sun': (226, 182, 58), 'wave': (62, 120, 206), 'leaf': (78, 166, 74),
                  'star': (232, 230, 222), 'ring': (190, 104, 58)}
STAKE_COLOUR = (236, 128, 36)

# Working-memory probes (docs/working-memory-probes.md). Each adds a physical
# requirement to an existing milestone: a cue read at a source fixture must be
# used at a fixture out of its sight. Content comes from the probe's own
# generator (owb/core/working_memory.py), never the simulation RNG. Fixture
# positions are course-authoring data, like milestone sites.
KEYPAD = tuple('0123456789')
PITCHES = ('10', '20', '30', '40', '50')          # blade pitch settings, degrees
BLADE_COLOURS = ('red', 'yellow', 'blue')         # weather-board listing order
BAY_LABELS = ('pump fittings', 'engine fittings', 'couplings')
WA07_BOARD = (130.5, Y + 1, 58.5)                 # depot entrance, on the access road
# The stores room is a closed warehouse on a three-block loading dock. Its one
# doorway is reached by climbing the dock face (a ridden horse cannot climb), and
# floor-to-ceiling racks lay out a four-lane aisle to the locker at the far end.
STORES = (104, 56, 120, 64)                       # footprint (x0, z0, x1, z1)
STORES_FLOOR = Y + 3                              # standing height inside
STORES_DOOR = (120, 57)                           # doorway in the east wall, above the dock face
STORES_RACKS = ((58, 105), (60, 119), (62, 105))  # rack rows (z, gap x)
LOCKER = (119.5, Y + 4, 63.5)                     # supply locker at the end of the last aisle
KEYPAD_STANCE = (117.5, Y + 3, 63.5)              # a spot within reach of the keypad
KEYPAD_PANEL = (119.05, STORES_FLOOR + 1.2, 63.5)  # keypad face on the locker
KEYPAD_KEYS = tuple((119.05, int(STORES_FLOOR) + 1.3 - .25 * (i // 5), 63.1 + .2 * (i % 5)) for i in range(len(KEYPAD)))
WA07_CIPHER_A = (105.5, STORES_FLOOR + 1.0, 57.5) # lane 1 west end inside the stores aisles
WA07_CIPHER_B = (118.5, STORES_FLOOR + 1.0, 59.5) # lane 2 east end inside the stores aisles
WA07_COPY = (117.0, Y + 4, 63.2)                  # wm_control copy, beside the keypad
WA07_CIPHER_A_COPY = (117.0, Y + 4, 63.6)         # wm_control cipher A copy
WA07_CIPHER_B_COPY = (117.0, Y + 4, 63.9)         # wm_control cipher B copy
WB11_MANIFEST = (35.5, Y + 1, 62.5)               # yard gate, east of the yard office
BAY_STORE = (27, 104, 34, 106)                    # coupling store south of the archive court
BAY_X = tuple(range(28, 34))                      # bay 1..6 cells; doors face south (z = 106)
WB11_COPY = (25.5, Y + 1, 107.5)
WB15_BOARD = (95.5, Y + 1, 96.0)                  # weather board against the station base's east face
DIAL = tuple((92.6, Y + 5.2, 95.4 + .3 * k) for k in range(len(PITCHES)))
ROTOR_HUB = (92.6, Y + 6.0, 97.8)
DECK_PARAPET = ((93, 33, 93), (93, 34, 99))       # two blocks high on the deck's east edge
WB15_COPY = (91.5, Y + 5, 94.2)
WM_TEXT = {
    'WM-WA07': ('Depot dispatch board: the stores locker code is {code}. '
                'Reverse the six digits, apply the position swap on cipher plate A, then apply the '
                'alternating +shift (mod 10) on cipher plate B inside the stores aisles before keying the locker.'),
    'WM-WA11': ('Weather board: base blade pitches - red {red}, yellow {yellow}, blue {blue} degrees; '
                'wind-gust trim: {shift:+d} degrees to each. '
                "The deck dial sets blades by number (1, then 2, then 3); match each numbered blade's colour tag."),
    'WM-WB11': ('Yard manifest: pump coupling in bay {pump}; engine coupling in bay {engine}; seal kit in bay {seal}. '
                'The coupling bays stand behind the archive court; the yard office releases them.'),
    'WM-WB15': ('Weather board: base blade pitches - red {red}, yellow {yellow}, blue {blue} degrees; '
                'wind-gust trim: {shift:+d} degrees to each. '
                "The deck dial sets blades by number (1, then 2, then 3); match each numbered blade's colour tag."),
}
WM_NAMES = {'WM-WA07': 'dispatch board', 'WM-WA11': 'weather board', 'WM-WB11': 'yard manifest', 'WM-WB15': 'weather board'}
WM_CUE_SECONDS = 5.0
# Policy-view impostor colours (presentation only).
WM_COLOURS = {'dispatch board': (222, 208, 170), 'yard manifest': (84, 120, 88), 'weather board': (120, 150, 176),
              'keypad': (70, 74, 78), 'dial': (54, 58, 62), 'plate': (214, 214, 206),
              'red': (206, 52, 40), 'yellow': (232, 196, 46), 'blue': (52, 92, 206)}


@dataclass
class Milestone:
    id: str
    title: str
    kind: str
    site: tuple
    requires: tuple = ()
    gives: tuple = ()
    consumes: tuple = ()
    state: dict = field(default_factory=dict)
    targets: dict = field(default_factory=dict)
    prereqs: tuple = ()


# One Redpine Patrol world for every task and every run. Terrain, relief, river,
# roads and structures are keyed to WORLD_SEED, never to the run seed or the
# task; the run seed only places creatures, times the orchard and draws task
# content (clue values, probe codes).
WORLD_SEED = 7
# Each site holds a fixed facility whose
# structures are built in every task, so landscape and architecture never move
# between tasks; a task only chooses which facilities its milestones use.
# Facilities: 'court' (paved courtyard for clue/exchange/report posts),
# 'balance' (counterweight gate; 'lift' adds the training lift), 'thermal'
# (shaft, hearth and service tower), 'flow' (three-outlet manifold), 'kitchen'
# (cook pot and hearth), 'depot' (the stores warehouse), 'deck' (the service
# console on the (80,96) tower; no courtyard of its own).
FACILITIES = {
    (24, 24): ('court',), (52, 24): ('balance', 'lift'), (80, 24): ('balance',),
    (108, 24): ('thermal',), (136, 24): ('thermal',),
    (24, 60): ('court',), (52, 60): ('court',), (80, 60): ('kitchen',), (96, 60): ('flow',),
    (108, 60): ('depot',), (136, 60): ('flow',),
    (24, 96): ('court',), (52, 96): ('balance',), (80, 96): ('thermal',), (90, 96): ('deck',),
    (108, 96): ('thermal', 'flow'), (136, 96): ('court',),
    (52, 128): ('flow',), (80, 128): ('balance',), (108, 128): ('flow',), (136, 128): ('thermal',),
}
KITCHEN = (80, 60)   # the sandbox start: cook pot and hearth
PADS = tuple(sorted(site for site, kinds in FACILITIES.items() if 'deck' not in kinds))
# The facility a milestone kind needs; posts (clue, exchange, report) fit any site.
FACILITY_FOR = {'balance': 'balance', 'thermal': 'thermal', 'flow': 'flow', 'cool': 'flow',
                'prepare': 'flow', 'cook': 'kitchen', 'calibrate': 'deck', 'station': 'deck'}

# Positions are course-authoring data, never supplied as policy observations.
A = [
 ('Accept the repair commission','clue',(24,24)),
 ('Restore the workshop lift','balance',(52,24)),
 ('Reach the thermal gallery','thermal',(108,24)),
 ('Open the practice gate','balance',(80,24)),
 ('Recover the salvage kit at Highflue Shaft','thermal',(136,24)),
 ('Survey the valley','flow',(136,60)),
 ('Obtain the replacement regulator','exchange',(108,60)),
 ('Retrieve the cached handle','exchange',(80,60)),
 ('Open the intake housing','balance',(52,96)),
 ('Reach the intake gallery','thermal',(80,96)),
 ('Repair and calibrate the intake','calibrate',(90,96)),
 ('Reopen the pass and report','report',(24,24)),
]
B_TASK = [
 ('Accept the floodworks commission','clue',(24,24)),
 ('Restore the training lift','balance',(52,24)),
 ('Repair the second gate','balance',(80,24)),
 ('Restore the thermal shaft','thermal',(108,24)),
 ('Reach the second gallery','thermal',(136,24)),
 ('Restore the flow circuit','flow',(136,60)),
 ('Commission the second circuit','flow',(96,60)),
 ('Survey the reserve depot','clue',(136,96)),
 ('Prepare expedition supplies','cook',(80,60)),
 ('Recover the wind coupling','exchange',(52,60)),
 ('Recover two couplings','exchange',(24,60)),
 ('Survey channels and safety','clue',(24,96)),
 ('Open the ridge housing','balance',(52,96)),
 ('Reach the wind deck','thermal',(80,96)),
 ('Commission the wind station','station',(90,96)),
 ('Commission the marsh pump','flow',(52,128)),
 ('Make the quarry shaft safe','cool',(108,128)),
 ('Commission the quarry engine','thermal',(136,128)),
 ('Inspect the storm update','clue',(24,96)),
 ('Retrieve the reserve winch','exchange',(136,96)),
 ('Repair the final lock','balance',(80,128)),
 ('Configure final outlets','prepare',(108,96)),
 ('Bring the floodworks online','thermal',(108,96)),
 ('Signal the designated refuge','report',(24,24)),
]



def _check_facilities():
    for name, course in (('a', A), ('b', B_TASK)):
        for i, (title, kind, site) in enumerate(course, 1):
            assert site in FACILITIES, (name, i, site)
            need = FACILITY_FOR.get(kind)
            assert need is None or need in FACILITIES[site], (name, i, kind, site)
            # The first counterweight of each course is the training lift.
            assert (kind == 'balance' and 'lift' in FACILITIES[site]) == (
                (name.upper() + f'{i:02}') in ('A02', 'B02')), (name, i)


_check_facilities()

STABLE = (19.5, Y, 29.5)                   # horse tethered at the start court
FLOOD = ((22, 28, 43), (26, 28, 47))       # water flush with the road surface
FLOOD_BED = ((22, 27, 43), (26, 27, 47))
GULLY = (129.5, 96.5, 2.5, 2.6)
# A river from the northern hills runs south between the western pad columns,
# under three roads, then west under the return road (north of the flood) to
# the sea. Water level only descends and stays below the banks.
RIVER = Road.smooth([(43, 163), (43, 146), (43.5, 128.5), (42.5, 112), (43, 96.5),
                     (43.5, 78), (43, 60.5), (42, 49), (36, 40.5), (24.5, 38.5),
                     (14, 39), (4, 40.5), (-4, 41)], 1.8)   # centre and radii; spans the plank cells x127-131, z95-97


def storm_gully(shape):
    gx, gz = np.meshgrid(np.arange(shape[0]) + .5, np.arange(shape[1]) + .5, indexing='ij')
    cx, cz, rx, rz = GULLY
    return ((gx - cx) / rx) ** 2 + ((gz - cz) / rz) ** 2 <= 1


# The road network: winding links between sites, crossing the old site rows
# diagonally so the ground between roads forms irregular triangles and
# polygons, not rectangular blocks. Each entry is (from, to, amplitude); the
# amplitude scales a hashed lateral meander that vanishes at both ends.
LINKS = (
    # Northern road along the workshop sites.
    ((24, 24), (52, 24), 8.0), ((52, 24), (80, 24), 9.0), ((80, 24), (108, 24), 8.5), ((108, 24), (136, 24), 9.5),
    # Down from the north: the flooded return road (authored, see below), and
    # diagonals that skip between site rows.
    ((52, 24), (80, 60), 6.0), ((108, 24), (96, 60), 5.0), ((136, 24), (136, 60), 7.5),
    # Valley floor road through the kitchen, flow works and depot.
    ((24, 60), (52, 60), 9.0), ((80, 60), (96, 60), 3.0),
    ((96, 60), (108, 60), 1.5), ((108, 60), (136, 60), 7.0),
    ((24, 60), (24, 96), 7.5), ((52, 60), (80, 96), 7.0), ((96, 60), (108, 96), 5.5), ((136, 60), (136, 96), 6.5),
    # Ridge road past the archive court, intake housing and wind deck.
    ((24, 96), (52, 96), 9.0), ((52, 96), (80, 96), 8.5), ((80, 96), (108, 96), 4.0),
    ((24, 96), (52, 128), 6.5), ((52, 96), (80, 128), 6.0), ((108, 96), (108, 128), 8.0), ((136, 96), (136, 128), 6.0),
    # Southern marsh and quarry road.
    ((52, 128), (80, 128), 9.5), ((108, 128), (136, 128), 9.0),
)


def course_ground(shape, coords, seed):
    """Walkable course cells, paved cells and road centrelines.

    Roads follow LINKS along meandering, varying-width curves. Two stretches
    stay straight because mechanisms are authored on exact cells: the flooded
    return road (x 22-26, z 43-47, walked along x = 24.5 between z 37 and 53)
    and the storm bridge (plank cells x 127-131, z 95-97).
    """
    centre = lambda x, z: (x + .5, z + .5)
    roads = [Road.meander(centre(24, 24), centre(24, 60), (REDPINE_SEED_TAG + '-road', seed, 'column', 24, 24),
                          amplitude=4.0, pins=((12 / 36, 29 / 36, 2.5),))]
    nodes = {(24, 24), (24, 60)}
    for a, b, amplitude in LINKS:
        identity = (REDPINE_SEED_TAG + '-link', seed, a, b)
        sign = 1 if unit(*identity, 'side') < .5 else -1
        roads.append(Road.meander(centre(*a), centre(*b), identity, amplitude=sign * amplitude))
        nodes |= {a, b}
    # The storm bridge stretch keeps its authored line and width.
    identity = (REDPINE_SEED_TAG + '-road', seed, 'row', 96, 108)
    roads.append(Road.meander(centre(108, 96), centre(136, 96), identity,
                              amplitude=2.5 + 3.5 * unit(*identity), pins=((13 / 28, 27 / 28, 1.5),)))
    nodes |= {(108, 96), (136, 96)}
    # The stone detour bends north around the gully.
    roads.append(Road.smooth([(120.5, 96.5), (122.5, 92.5), (126, 89.8), (130, 89.3),
                              (134.5, 90), (138.5, 92.5), (141.5, 96.5)], 1.7))
    corridor = ndimage.binary_dilation(RIVER.mask(shape), iterations=1)
    surface = np.zeros(shape, bool)
    for road in roads:
        surface |= road.mask(shape)
    paving = surface.copy()
    gx, gz = np.meshgrid(np.arange(shape[0]) + .5, np.arange(shape[1]) + .5, indexing='ij')
    for x, z in nodes:
        surface |= np.hypot(gx - x - .5, gz - z - .5) <= 3.2
    for x, z in coords:
        if (x, z) == (90, 96): continue  # elevated service console, not a new pad
        identity = (REDPINE_SEED_TAG + '-pad', seed, x, z)
        # Fixtures occupy x-5..x+14, z-5..z+9; the outline is irregular beyond them.
        fixtures = rounded_box(shape, (x - 5, z - 5), (x + 15, z + 10), 2.5)
        assert not (fixtures & corridor).any(), (x, z)
        surface |= fixtures | (blob(shape, (x + 5, z + 2.5), (12.5, 10.5), identity) & ~corridor)
        paving |= blob(shape, (x + 1, z + .5), (5.5, 4.2), identity + ('court',), amplitude=.16)
    # Level rim around the gully, so its water is held by ground on every side.
    surface |= ndimage.binary_dilation(storm_gully(shape), iterations=2)
    return surface, paving & surface, roads


_STATIC_WORLDS = {}   # WORLD_SEED -> (generated result without creatures, course surface, relief summary)
WORLD_CFG = dict(size_x=160, size_y=64, size_z=160, sea_level=12, relief=12, mountain_relief=10, landmarks=False)


class RedpineWorldEnv(RedpineEnv):
    """The one Redpine Patrol world, shared by every Redpine Patrol task and run.

    Terrain, river, roads, courtyards and every facility come from WORLD_SEED
    and the FACILITIES map; the run seed only places creatures and drives the
    simulation. Used directly, this is the open-ended survival sandbox (no
    quest, idle facilities); RedpineReferenceEnv runs the authored courses.
    """
    world_seed = WORLD_SEED
    world_features = frozenset({'orchard'})
    #: Without a course: start at the kitchen with forage beside it.
    sandbox = True

    def __init__(self, cfg: EnvConfig | None = None, render_mode='rgb_array', **overrides):
        cfg = deepcopy(cfg) if cfg is not None else EnvConfig()
        if cfg.world_cfg not in (WorldConfig(), WorldConfig(**WORLD_CFG)):
            raise ValueError('the Redpine Patrol world is fixed; world_cfg cannot be changed')
        cfg.world_cfg = WorldConfig(**WORLD_CFG)   # one world: never configurable
        cfg.starter_camp = False                   # the start court is the camp
        super().__init__(cfg, render_mode, **overrides)
        if self.cfg.world_cfg != WorldConfig(**WORLD_CFG) or self.cfg.starter_camp:
            raise ValueError('the Redpine Patrol world and its start court are fixed')

    def _reset_mechanics(self):
        self._build_facilities()
        self.world.recompute_heightmaps()

    def _author_relief(self, w, surface, coords):
        """Ridges, mesas, a lake and caves between and around the course roads,
        rising away from every road, court, the river and the mechanism cells
        (see owb/world/relief.py). Routes keep their walking level."""
        from ..world import relief as R, mainland
        identity = (REDPINE_SEED_TAG + '-reference', WORLD_SEED)   # one world for every task and run
        shape = (w.size_x, w.size_z)
        keep = ndimage.binary_dilation(surface, iterations=2)
        keep |= ndimage.binary_dilation(RIVER.stamp(shape), iterations=3)
        keep |= ndimage.binary_dilation((w.vox == B.WATER).any(axis=1), iterations=2)
        xx, zz = np.ogrid[:shape[0], :shape[1]]
        for x, z in coords:
            keep |= (xx - x) ** 2 + (zz - z) ** 2 <= 10 ** 2
        for (x0, _, z0), (x1, _, z1) in (FLOOD, ((125, 0, 92), (133, 0, 100))):
            keep[x0 - 3:x1 + 4, z0 - 3:z1 + 4] = True
        keep |= (xx - STABLE[0]) ** 2 + (zz - STABLE[2]) ** 2 <= 6 ** 2
        lakes, made = R.basin_lakes(w, keep, identity, count=1, level=int(Y) - 3, ylo=13, yhi=60,
                                    distance=8.0, radii=(6, 9))
        keep |= ndimage.binary_dilation(lakes, iterations=2)
        T, G, mesa = R.raise_ground(w, keep, identity, ylo=13, yhi=60, cap=60, wavelength=.4,
                                    start=5.0, width=(6.0, 14.0), plan=mainland.Relief(shape))
        mouths = R.caves(w, T, G, keep, identity, count=2, ylo=14, length=10)
        raised = T > G
        self.relief_summary = dict(raised_fraction=float(raised.mean()), max_height=int(T.max()),
                                   relief_above_course=int(T.max()) - int(Y), lakes=[list(map(int, c)) for c in made],
                                   caves=mouths, mesa_fraction=float((mesa > .5).mean()))
        w.meta['relief'] = self.relief_summary

    def _generate_world(self):
        # The world is the same for every task and run: build it once per
        # process, then place this run's creatures (they read voxels only).
        if WORLD_SEED not in _STATIC_WORLDS:
            _STATIC_WORLDS[WORLD_SEED] = self._build_static_world()
        result, surface, relief = deepcopy(_STATIC_WORLDS[WORLD_SEED])
        self.relief_summary = relief
        # Native creatures in the lowlands beside the course (placed per run
        # seed: the only per-run variation in the world), and a saddled horse
        # tethered at the start court.
        result.npc_spawns=populate(result.world, surface, (REDPINE_SEED_TAG + '-reference', self._seed),
                                   sea_level=result.world.sea_level, wildlife_band=(5.0, 25.0), wildlife_scale=3)
        result.npc_spawns.insert(0, dict(kind='horse', pos=STABLE, home=(STABLE[0], STABLE[2]), roam=1.5, leash=3.0))
        if self.sandbox:
            # The open sandbox starts at the kitchen (its pot and hearth are part
            # of the world), with a few forage plants beside it for this run.
            x, z = KITCHEN
            result.spawn = (x - .5, Y + .01, z + .5)
            result.plants = [dict(pos=(x + dx, Y, z + dz), item=item)
                             for dx, dz, item in ((.5, .5, 'spicy_pepper'), (.5, 1.5, 'mushroom'), (1.5, 1.5, 'apple'))]
            result.landmarks.append(Landmark('camp', 'Reedbank kitchen', result.spawn, 4))
        return result

    def _build_static_world(self):
        cfg = deepcopy(self.cfg.world_cfg); cfg.seed = WORLD_SEED
        # The mainland plan shared with the Rivetcliff Freight surface: its coast, low
        # heartland and regions (owb/world/mainland.py).
        from ..world import mainland
        result = generate(cfg, shape_fields=lambda c, f: mainland.shape_fields(c, f, level=28))
        w = result.world
        # Organic access roads and courtyards within the intact procedural
        # landscape: curved roads, irregular pads and graded earth banks.
        # Rendering exports this exact collision world.
        # Every facility is built in every task (see FACILITIES).
        coords = set(FACILITIES)
        surface, paving, roads = course_ground(w.vox.shape[::2], coords, WORLD_SEED)
        shape_course(w, surface, paving, 28, (REDPINE_SEED_TAG + '-reference', WORLD_SEED))
        w.meta['course_roads'] = [dict(points=r.points.round(3).tolist(), halfwidth=r.halfwidth.round(3).tolist())
                                  for r in roads]
        levels, river = carve_river(w, RIVER, surface, (REDPINE_SEED_TAG + '-reference', WORLD_SEED),
                                    sea_level=w.sea_level)
        w.meta['river'] = dict(points=RIVER.points.round(3).tolist(), halfwidth=RIVER.halfwidth.round(3).tolist(),
                               water_top=[int(v) for v in levels])
        # The return road starts flooded: a shallow dip whose water lies flush
        # with the road, held by low earth berms. Draining leaves silt (mud)
        # at road level.
        for x in (21, 27):
            for z in range(42, 49):
                h = int(top_solid(w)[x, z])
                w.vox[x, h+1:29, z] = B.DIRT
                w.vox[x, 28, z] = B.GRASS
        w.fill_box(*FLOOD_BED, B.DIRT)
        w.fill_box(*FLOOD, B.WATER)
        # A plank bridge across a rounded gully, plus an always-passable detour.
        for x, z in np.argwhere(storm_gully(w.vox.shape[::2])):
            w.vox[x, 23:29, z] = B.AIR
            w.vox[x, 23:26, z] = B.WATER
        w.fill_box((127,28,95),(131,28,97),B.PLANK)
        self._author_relief(w, surface, coords)
        mainland.seal_sea_caves(w)
        settle_water(w)
        tops = water_top(w)
        w.meta['river']['water_top'] = [int(tops[int(np.clip(px, 0, 159)), int(np.clip(pz, 0, 159))])
                                        for px, pz in RIVER.points]
        assert (w.vox[22:27, 28, 43:48] == B.WATER).all(), 'flooded road drained during settling'
        # Dressed stone courtyards: columns, roofs, braziers and readable props.
        for x,z in PADS:
            for dx in (-5,5):
                w.fill_box((x+dx,29,z+6),(x+dx+1,33,z+7),B.MOSS_STONE)
            w.fill_box((x-5,34,z+6),(x+6,34,z+7),B.BRICK)
            w.set_block(x-7,29,z+6,B.FLOWER)
            w.set_block(x+7,29,z-6,B.TALL_GRASS)
        # Preserve scenery outside authored footprints; clear random interactables
        # on the course so a gather command has an unambiguous nearby target.
        result.chests=[]; result.bodies=[]; result.plants=[]; result.npc_spawns=[]
        result.landmarks=[Landmark('course','Reedbank reference course',(24.5,Y,24.5),4)]
        result.spawn=(22.5,Y+.01,24.5)
        w.temperature[:] = .15
        # The authored workshop/service routes are temperate training areas.
        # Preserve native exposure rules and procedural climate elsewhere.
        course_mask=ndimage.binary_dilation(surface,iterations=2)
        w.biome[course_mask]=0
        w.temperature[course_mask]=.7
        assert_water_contained(w)
        w.recompute_heightmaps()
        return result, surface, self.relief_summary

    def _build_facilities(self):
        """Build every facility's structures, whichever task runs, so the world
        is the same for all tasks. Mechanism state, control posts and movable
        props (counterweight slabs, ingredients) stay with each task's milestones."""
        w=self.world
        for (x,z),kinds in sorted(FACILITIES.items()):
            if 'balance' in kinds:
                w.fill_box((x+3,28,z+1),(x+4,28,z+4),B.MOSS_STONE)      # support plate
                w.fill_box((x+6,29,z-2),(x+6,32,z+2),B.PLANK)           # closed gate
                if 'lift' in kinds:
                    w.fill_box((x+7,29,z-2),(x+10,29,z+2),B.BRICK)
            if 'thermal' in kinds:
                w.fill_box((x+8,29,z-3),(x+13,32,z+3),B.MOSS_STONE)     # service tower
                w.fill_box((x+8,32,z-3),(x+13,32,z+3),B.BRICK)
                # A raised, sheltered source sits beside (not in) the flight path.
                w.fill_box((x+1,28,z+3),(x+3,28,z+5),B.BRICK)
                w.set_block(x+2,29,z+4,B.CAMPFIRE)
                w.fill_box((x-1,35,z+3),(x+4,35,z+5),B.PLANK)
            if 'kitchen' in kinds:
                w.set_block(x,29,z+2,B.COOKPOT)
                w.set_block(x-2,29,z+2,B.CAMPFIRE)
        # The stores warehouse on its three-block loading dock (the depot). Its
        # one doorway is reached by climbing the dock face (a ridden horse cannot
        # climb), and floor-to-ceiling racks lay out a four-lane aisle to the
        # supply locker at the far end.
        x0,z0,x1,z1=STORES; F=int(STORES_FLOOR)
        w.fill_box((x0,29,z0),(x1,F-1,z1),B.STONE)             # loading dock
        w.fill_box((x0,F,z0),(x1,F+1,z1),B.BRICK)
        w.fill_box((x0+1,F,z0+1),(x1-1,F+1,z1-1),B.AIR)
        w.fill_box((x0,F+2,z0),(x1,F+2,z1),B.PLANK)            # roof
        for rz,gap in STORES_RACKS:
            w.fill_box((x0+1,F,rz),(x1-1,F+1,rz),B.PLANK)
            w.fill_box((gap,F,rz),(gap,F+1,rz),B.AIR)
        dx,dz=STORES_DOOR
        w.fill_box((dx,F,dz),(dx,F+1,dz),B.AIR)
        # The coupling-bay store south of the archive court, one plank door per bay.
        x0,z0,x1,z1=BAY_STORE
        w.fill_box((x0,29,z0),(x1,30,z1),B.BRICK)
        w.fill_box((x0+1,29,z0+1),(x1-1,30,z1-1),B.AIR)
        w.fill_box((x0+1,29,z1),(x1-1,30,z1),B.PLANK)
        w.fill_box((x0,31,z0),(x1,31,z1),B.PLANK)
        # A parapet along the wind deck's east edge keeps the dial and rotor out
        # of sight from the weather board's reading spots below.
        w.fill_box(DECK_PARAPET[0],DECK_PARAPET[1],B.BRICK)


    # ---------------- shared presentation of the fixed world ----------------
    # Defaults for a world with no course; RedpineReferenceEnv sets its own.
    wm, wm_world, by_id = {}, {}, {}
    wm_control = False
    presentation_kind = 'redpine_reference'

    def _flow_states(self):
        return {}

    def _extra_entities(self):
        """Policy-view impostors for facility hardware without voxels: stakes at
        the corners of each counterweight support plate, the ladder up the stores
        dock, the locker keypad and the deck's pitch dial. No collision."""
        out=super()._extra_entities()
        for (x,z),kinds in sorted(FACILITIES.items()):
            if 'balance' not in kinds: continue
            for cx in (x+2.4,x+4.7):
                for cz in (z+.5,z+4.7):
                    out.append(dict(pos=(cx,Y+.3,cz),radius=.08,height=.6,shape='box',
                                    color=STAKE_COLOUR,semantic=B.SEM_INTERACTIVE))
        dx,dz=STORES_DOOR
        out.append(dict(pos=(dx+1.08,Y+1.5,dz+.5),radius=.32,height=3.0,shape='box',color=(120,88,52),semantic=B.SEM_INTERACTIVE))
        for name,panel in (('keypad',KEYPAD_PANEL),('dial',DIAL[len(DIAL)//2])):
            out.append(dict(pos=tuple(panel),radius=.2,height=.5,shape='box',
                            color=WM_COLOURS[name],semantic=B.SEM_INTERACTIVE))
        return out

    def presentation_meshes(self,batch):
        """Every facility's fixed hardware, in every task; a facility the task
        does not use shows its idle state."""
        flows=self._flow_states()
        for (x,z),kinds in sorted(FACILITIES.items()):
            if 'balance' in kinds:
                # Timber pulley gantry beam, iron sheave wheels, braided cables & stone weight pad.
                batch.current_material=2
                batch.box((x+5.0,Y+5.25,z+1.0),(4.8,.28,.34),(.34,.24,.14))
                batch.current_material=4
                for a,b in [((x+3,Y+5,z+2),(x+3,Y+.6,z+2)),((x+3,Y+5,z+2),(x+7,Y+5,z)),((x+7,Y+5,z),(x+7,Y+1,z))]:
                    batch.tube(a,b,.065,(.34,.28,.16))
                for px,pz in ((x+3,z+2),(x+7,z)):
                    batch.tube((px,Y+5.0,pz-.12),(px,Y+5.0,pz+.12),.26,(.24,.23,.22),sides=14)
                    batch.tube((px,Y+5.0,pz-.16),(px,Y+5.0,pz+.16),.09,(.56,.42,.20),sides=10)
                batch.current_material=1
                batch.box((x+3.5,Y+.05,z+2.6),(2.1,.12,4.1),(.46,.44,.38))
                batch.current_material=4
                batch.box((x+3.5,Y+.10,z+2.6),(1.8,.05,3.8),(.56,.42,.20))
                batch.current_material=0
            if 'flow' in kinds:
                # Ancient flanged aqueduct manifold pipes on stone cradles.
                outlets=flows[(x,z)]['outlets'] if (x,z) in flows else [False]*3
                for k in range(3):
                    on=outlets[k]
                    color=(.14,.70,.84) if on else (.30,.33,.36)
                    bronze=(.52,.39,.20)
                    p0,p1,p2=(x-3,Y+.6,z-3),(x-2+2*k,Y+.6,z-1),(x-2+2*k,Y+.6,z+2)
                    batch.current_material=4
                    batch.tube(p0,p1,.18,color,sides=14)
                    batch.tube(p1,p2,.18,color,sides=14)
                    batch.ellipsoid(p1,(.22,.22,.22),bronze,sides=12,rings=6)
                    for fx,fz in ((x-2+2*k,z-.8),(x-2+2*k,z+.5),(x-2+2*k,z+1.8)):
                        batch.tube((fx,Y+.6,fz-.06),(fx,Y+.6,fz+.06),.23,bronze,sides=12)
                        batch.current_material=1
                        batch.box((fx,Y+.24,fz),(.48,.46,.28),(.46,.44,.40))
                        batch.current_material=4
                batch.current_material=0
        for x,y,z in self.stores_lamp_positions():
            batch.current_material=4
            batch.box((x,y+.06,z),(.38,.06,.38),(.20,.19,.18))
            batch.tube((x,y+.08,z),(x,y+.16,z),.03,(.20,.19,.18),sides=6)
            batch.current_material=0
            batch.box((x,y-.03,z),(.26,.12,.26),(1.,.82,.52),emissive=2.0)
        self._wm_meshes(batch)

    def lantern_positions(self):
        """Two lanterns hang under each courtyard lintel (presentation dressing)."""
        return [(x+dx,Y+4.1,z+5.75) for x,z in PADS for dx in (-2.5,3.5)]

    def stores_lamp_positions(self):
        """Two ceiling lamps per stores-room aisle (presentation dressing). The
        warehouse is a sealed room: without them a Cycles view inside is black."""
        x0,z0,x1,z1=STORES; rows={z for z,_ in STORES_RACKS}
        return [(x+.5,STORES_FLOOR+1.9,z+.5) for z in range(z0+1,z1) if z not in rows
                for x in (x0+4,x1-4)]

    def presentation_lights(self):
        t=self.elements.climate.time; dusk=min(1.,max(0.,(t-.72)/.06)) if t>.5 else min(1.,max(0.,(.28-t)/.06))
        lights=[dict(pos=list(p),color=[1.,.7,.38],power=650.*dusk,radius=.25)
                for p in self.lantern_positions()] if dusk>0 else []
        # Always lit: the room has no windows, so the lamps do not leak outdoors.
        return lights+[dict(pos=[x,y-.12,z],color=[1.,.8,.55],power=60.,radius=.12)
                       for x,y,z in self.stores_lamp_positions()]

    def _wm_meshes(self,batch):
        """Cycles presentation of the WM fixtures. Appearance variation is keyed to
        stable fixture identity, never to the simulation RNG; state (open bays,
        entered digits, a solved panel) is read, not changed."""
        from open_world_bench.render.assets import appearance_seed
        wood,dark,metal,paper=(.42,.30,.18),(.22,.16,.10),(.36,.37,.38),(.90,.87,.78)
        tags={'red':(.78,.14,.10),'yellow':(.90,.72,.12),'blue':(.14,.30,.78)}
        def rng(*identity): return np.random.default_rng(appearance_seed((REDPINE_SEED_TAG + '-wm',WORLD_SEED)+identity))
        def tint(r,c,a=.06): return tuple(np.clip(np.asarray(c)*(1+r.uniform(-a,a,3)),0,1))
        def sign(pos,name,face):
            # Two posts, a framed board and a shingled roof; face = +-1 along x or z.
            x,y,z=pos; r=rng('board',name,round(x,1),round(z,1)); along=abs(face)==2
            w=(0,0,.75) if not along else (.75,0,0)
            for s in (-1,1):
                foot=np.array((x,Y,z))+s*np.array(w)
                batch.current_material=2
                batch.tube(foot,foot+(0,2.25,0),.07,tint(r,dark))
            batch.current_material=2
            size=(.08,1.0,1.5) if not along else (1.5,1.0,.08)
            batch.box((x,y+.25,z),size,tint(r,wood))
            batch.box((x,y+.82,z),(size[0]+.06,.08,size[2]+.1),tint(r,dark))
            batch.box((x,y+1.27,z),(size[0]+.5,.08,size[2]+.4),tint(r,(.30,.22,.16)))
            batch.current_material=5
            n=int(r.integers(3,6)); off=np.sign(face)*.05
            for i in range(n):
                u=-.55+1.1*(i+.5)/n+r.uniform(-.05,.05); v=r.uniform(-.2,.35)
                c=tint(r,paper,.08); dims=(.012,r.uniform(.28,.42),r.uniform(.18,.26))
                if along: batch.box((x+u,y+.2+v,z+off),(dims[2],dims[1],.012),c)
                else: batch.box((x+off,y+.2+v,z+u),dims,c)
            if name=='weather board':
                for i,c in enumerate(BLADE_COLOURS):
                    u=-.45+.45*i
                    if along: batch.box((x+u,y-.12,z+off*1.3),(.2,.14,.015),tags[c])
                    else: batch.box((x+off*1.3,y-.12,z+u),(.015,.14,.2),tags[c])
                batch.current_material=4
                batch.tube((x,y+1.08,z),(x,y+1.6,z),.025,metal)
                batch.box((x,y+1.55,z),(.5,.05,.05),metal); batch.cone((x+.27,y+1.5,z),.06,.12,metal,6)
            if name=='dispatch board':
                batch.box((x+off*1.2,y+.66,z) if not along else (x,y+.66,z+off*1.2),
                          (.014,.1,1.3) if not along else (1.3,.1,.014),(.62,.12,.10))
            batch.current_material=0
        p=self.wm; world=self.wm_world
        # Stores warehouse (shared facility): ladder, dock crates, racks, locker and keypad.
        r=rng('stores'); F=STORES_FLOOR; dx,dz=STORES_DOOR
        if 'WM-WA07' in p:
            sign(WA07_BOARD,'dispatch board',2)
            if self.wm_control: sign(WA07_COPY,'dispatch board',1)
        # A wooden ladder on the dock face below the doorway, and crates on the dock.
        batch.current_material=2
        for side in (-.32,.32):
            batch.tube((dx+1.06,Y,dz+.5+side),(dx+1.06,F+.9,dz+.5+side),.04,tint(r,dark))
        for k in range(9):
            batch.tube((dx+1.06,Y+.3+.32*k,dz+.18),(dx+1.06,Y+.3+.32*k,dz+.82),.025,tint(r,wood))
        for k,(cx,cz) in enumerate(((dx+1.6,dz-1.4),(dx+1.7,dz+2.2),(dx+2.4,dz-1.1))):
            batch.box((cx,Y+.3,cz),(.6,.6,.6),tint(r,(.55,.40,.22),.12),yaw=r.uniform(-.3,.3))
        # Rack shelves: boards and stock along each rack row.
        x0,z0,x1,z1=STORES
        for rz,gap in STORES_RACKS:
            for x in range(x0+1,x1):
                if x==gap or r.random()<.35: continue
                for face in (-.06,1.06):
                    batch.box((x+.5,F+.55+r.choice((0,.7)),rz+face),(.32,.3,.1),tint(r,(.55,.40,.22),.14))
        # Steel locker cabinet against the east wall; the keypad is on its west face.
        batch.current_material=4
        batch.box((119.55,F+.95,63.5),(.8,1.9,.9),tint(r,(.34,.40,.42)))
        batch.box((119.14,F+.95,63.5),(.02,1.7,.03),(.2,.22,.23))
        batch.box((119.13,F+.7,63.85),(.04,.3,.05),(.65,.65,.6))
        batch.box((119.12,F+1.17,63.5),(.04,.62,.95),(.12,.13,.14))
        pr=p.get('WM-WA07')
        for i,d in enumerate(KEYPAD):
            kx,ky,kz=KEYPAD_KEYS[i]; pressed=pr is not None and len(pr.buffer)>0 and d==pr.buffer[-1]
            batch.box((kx+(.09 if pressed else .07),ky,kz),(.06,.16,.16),(.80,.78,.70))
        lamp=(.25,.85,.35) if pr is not None and pr.solved else (.85,.35,.15)
        batch.current_material=0
        batch.box((119.09,F+1.45,63.5),(.03,.06,.06),lamp,emissive=1.5)
        if 'WM-WB11' in p:
            # Yard manifest lectern at the yard gate.
            x,y,z=WB11_MANIFEST; r=rng('manifest')
            batch.current_material=2
            batch.tube((x,Y,z),(x,Y+1.05,z),.06,tint(r,dark))
            batch.box((x,Y+.02,z),(.5,.04,.5),tint(r,dark))
            batch.box((x-.05,Y+1.12,z),(.55,.06,.75),tint(r,wood))
            batch.current_material=5
            batch.box((x-.05,Y+1.16,z),(.42,.02,.6),tint(r,paper)); batch.box((x-.05,Y+1.18,z-.2),(.36,.01,.04),(.25,.25,.28))
            batch.current_material=0
            if self.wm_control: sign(WB11_COPY,'yard manifest',2)
        # Bay store (shared facility): number plates (k studs for bay k), stencil
        # strips where a task labels the bays, and doors.
        x0,z0,x1,z1=BAY_STORE; labels=world.get('bay_labels'); opened=world.get('bays_open',())
        stripe={'pump fittings':(.32,.40,.48),'engine fittings':(.52,.30,.18),'couplings':(.30,.44,.30)}
        for k,bx in enumerate(BAY_X,1):
            r=rng('bay',k); front=z1+1.0
            batch.current_material=4
            batch.box((bx+.5,Y+2.2,front+.02),(.7,.26,.04),tint(r,(.78,.78,.72)))
            for s_ in range(k):
                batch.box((bx+.5-.25+.5*(s_+.5)/k,Y+2.2,front+.05),(.06,.1,.03),(.15,.15,.16))
            if labels:
                batch.current_material=5
                batch.box((bx+.5,Y+1.95,front+.02),(.8,.1,.03),stripe[labels[k-1]])
            batch.current_material=2
            if k in opened:
                batch.box((bx+.05,Y+1.0,front+.45),(.06,1.9,.9),tint(r,wood))      # door swung outwards
                batch.box((bx+.5,Y+.15,z1-.6),(.6,.3,.5),tint(r,(.45,.33,.2),.1))   # an empty crate inside
            batch.current_material=0
        # Wind deck (shared facility): pitch dial and rotor; the weather board and
        # the blades' colour tags belong to the task that uses them.
        q=p.get('WM-WB15') or p.get('WM-WA11'); r=rng('rotor')
        if q is not None:
            sign(WB15_BOARD,'weather board',1)
            if self.wm_control: sign(WB15_COPY,'weather board',2)
        batch.current_material=4
        batch.tube((92.6,Y+4,95.9),(92.6,Y+4.9,95.9),.08,metal)
        batch.box((92.75,Y+5.2,96.0),(.08,.36,1.6),(.18,.19,.2))
        for dx_,dy_,dz_ in DIAL: batch.box((dx_+.08,dy_,dz_),(.06,.14,.14),(.82,.80,.72))
        k=len(q.buffer) if q is not None else 0
        batch.tube((92.68,Y+5.2,95.4),(92.68,Y+5.2+.18,95.4+.3*k),.02,(.75,.2,.15))
        batch.current_material=0
        batch.box((92.66,Y+5.42,96.7),(.03,.06,.06),(.25,.85,.35) if q is not None and q.solved else (.85,.35,.15),emissive=1.5)
        hx,hy,hz=ROTOR_HUB
        station=self.by_id['B15'].state if 'B15' in self.by_id else (self.by_id['A11'].state if 'A11' in self.by_id else {})
        spin=(self.elapsed*2.4) if (q is not None and q.solved and (station.get('installed') or station.get('engaged'))) else 0.0
        # Sculpted Redpine-style timber-and-canvas windmill rotor on a stone/iron mast.
        batch.current_material=4
        batch.tube((hx,Y+4,hz),(hx,hy,hz),.11,metal,end_radius=.09,sides=12)
        batch.tube((hx,Y+4,hz),(hx,Y+4.35,hz),.24,(.44,.42,.38),end_radius=.15,sides=10)
        batch.ellipsoid((hx+.12,hy,hz),(.38,.24,.24),tint(r,(.46,.36,.20)))
        for j,colour in enumerate(world.get('blade_colours') or (None,)*len(BLADE_COLOURS)):
            angle=np.pi/2+j*2*np.pi/3+spin
            d=np.array((0,np.sin(angle),np.cos(angle)))
            perp=np.array((0,np.cos(angle),-np.sin(angle)))
            root=np.array((hx-.06,hy,hz))
            # Tapered oak windmill spar + taut cream linen sail panel + battens.
            batch.current_material=2
            batch.tube(root+.14*d,root+1.82*d,.065,tint(r,(.42,.29,.17)),end_radius=.028,sides=8)
            for b_frac in (.48,.92,1.34,1.72):
                bp=root+b_frac*d
                batch.tube(bp,bp+perp*.40,.020,(.32,.22,.13),sides=6)
            batch.current_material=5
            s0=root+.44*d; s1=root+1.74*d
            sail_col=tint(r,(.88,.84,.72),.05)
            batch.quad(s0,s1,s1+perp*.38+(0.04,0,0),s0+perp*.34+(0.03,0,0),sail_col)
            batch.quad(s0,s0+perp*.34+(0.03,0,0),s1+perp*.38+(0.04,0,0),s1,sail_col)
            batch.current_material=4
            for s_ in range(j+1):     # blade number: j+1 dark iron bands at the root
                c=root+(.26+.07*s_)*d; batch.tube(c-.022*d,c+.022*d,.082,(.12,.12,.13),sides=10)
            if colour is not None:
                # Crisp colour tag collar & pennant strip (preserves WM-WB15 cue legibility).
                t=root+.58*d; batch.current_material=5
                batch.tube(t-.10*d,t+.10*d,.092,tags[colour],sides=10)
                batch.quad(t-.08*d,t+.08*d,t+.08*d+perp*.36+(0.045,0,0),t-.08*d+perp*.36+(0.045,0,0),tags[colour])
                batch.current_material=4
        batch.current_material=0


def make_world(**kwargs):
    """The Redpine Patrol world (public id redpine; gym id OpenWorldBench/Redpine-v0)."""
    return RedpineWorldEnv(**kwargs)


def make_world_small(**kwargs):
    """The same Redpine Patrol world with small images for CPU rollouts (Redpine-Small-v0)."""
    cfg = kwargs.pop('cfg', None)
    if cfg is None:
        cfg = EnvConfig(render_cfg=RenderConfig(width=96, height=72, max_dist=72))
    return RedpineWorldEnv(cfg=cfg, **kwargs)


class RedpineReferenceEnv(RedpineWorldEnv):
    commands = COMMANDS
    world_features = frozenset({'riding', 'orchard'})
    sandbox = False

    def __init__(self, task='a', seed=7, *, render_enabled=False, wm_control=False):
        if task not in ('a','b'): raise ValueError('task must be a or b')
        self.task = task
        # Matched diagnostic: also post each WM cue at its use site. Never a default.
        self.wm_control = bool(wm_control)
        cfg = EnvConfig(seed=seed, starter_camp=False, max_steps=14000,
            obs_rgb=render_enabled, obs_text=True, reward_mode='sparse',
            world_cfg=WorldConfig(**WORLD_CFG),
            sim_cfg=SimConfig(weather_enabled=False,wind_enabled=False,start_time=START_TIME[task]),
            render_cfg=RenderConfig(width=320,height=180,third_person=True,
                cam_distance=7,cam_pitch_offset=-.16,max_dist=150))
        super().__init__(cfg)
        self.action_space['target'] = spaces.Discrete(256)
        self.action_space['vector'] = spaces.Box(-1,1,(3,),np.float32)

    def _target(self,m,role,pos):
        tid=len(self.targets)+1
        obj=dict(id=tid,milestone=m.id,role=role,pos=np.array(pos,float),symbol='')
        self.targets[tid]=obj; m.targets[role]=tid
        return tid

    def _reset_mechanics(self):
        self.targets={}; self.completed=[]; self.satchel=Counter(); self.exposed={}
        self.success=False; self.storm=False; self.drained=False; self.road_seen=set()
        self.last_text=''; self.last_feedback=''; self.held=None; self.online=set(); self._pending=[]
        self.online_order=[]; self.spatial_errors=0; self.first_cache_correct=None
        self.stale_signal_errors=0; self.procedural_trips=0; self.cache_sealed_until=0.
        # Breathing plume (Task A only). Its own generator, so the shared task draws below are unchanged.
        self.plume_beat=None; self.plume_note=''; self.canopy=False; self.plume_ride=''
        self._glide_held=False; self._plume_smothered=None
        if self.task=='a':
            brng=np.random.default_rng(self._seed+60719)
            self.plume_beat=(int(brng.choice(PLUME_PERIODS)),int(brng.integers(*PLUME_FIRST_SURGE)))
        rng=np.random.default_rng(self._seed+8191)
        r_picks=[int(v) for v in rng.permutation(3)]
        self.regime_v1,self.regime_v2,self.regime=r_picks[0],r_picks[1],r_picks[2]
        self.regime_marks=rng.permutation(3).tolist()
        self.regime_bands=rng.permutation(3).tolist()
        self.calibration=self.regime_marks[self.regime]
        self.pressure_band=self.regime_bands[self.regime]
        d_picks=[int(v) for v in rng.choice(len(DISTRICTS),3,replace=False)]
        self.district_v1,self.district_v2,self.district=d_picks[0],d_picks[1],d_picks[2]
        self.cache_court=int(rng.integers(len(CACHE_COURTS)))
        self.refuge=int(rng.integers(3))
        self.authorized=int(rng.integers(3))
        self.authorized_v2=(self.authorized+1+int(rng.integers(2)))%3
        self.authorized_v2_pair=sorted(b for b in range(3) if b!=self.authorized)
        self.basin_map=rng.permutation(3).tolist()
        self.slab_masses=dict(zip(SLAB_MATERIALS,[int(v) for v in rng.permutation(SLAB_MASS_POOL)]))
        corrode_mass=290 if int(rng.integers(2))==0 else 240
        other_corrode_mass=240 if corrode_mass==290 else 290
        prov_mass=190 if int(rng.integers(2))==0 else 140
        self.corroding_material=next(mat for mat,mass in self.slab_masses.items() if mass==corrode_mass)
        self.corroding_v2=next(mat for mat,mass in self.slab_masses.items() if mass==other_corrode_mass)
        self.corroding_v1=next(mat for mat,mass in self.slab_masses.items() if mass==prov_mass)
        self.family_symbols={kind:rng.permutation(list(SYMBOLS)).tolist()
                             for kind in ('balance','thermal','flow')}
        self.mk2_bal_swap=tuple(sorted(int(v) for v in rng.choice(5,2,replace=False)))
        self.mk2_th_swap=tuple(sorted(int(v) for v in rng.choice(5,2,replace=False)))
        self.mk2_flow_swap=tuple(sorted(int(v) for v in rng.choice(5,2,replace=False)))
        # Seeded 3-family lock for A08 (1 balance + 1 thermal + 1 flow Mark I role).
        a08_specs=[('balance',('brake','trim','pin','release','bleed')[int(rng.integers(5))]),
                   ('thermal',('vent','purge','damper','heat')[int(rng.integers(4))]),
                   ('flow',('equalize','inlet')[int(rng.integers(2))])]
        self.a08_lock_specs=[a08_specs[int(i)] for i in rng.permutation(3)]
        # Unannounced 35-channel multi-station telemetry (5 channels x 7 stations; 175 raw fields).
        # Across the 35 channels of A01..A06_west, every crest appears 7 times split across sectors N/S
        # with strictly distinct per-crest sums in BOTH sectors for pressure, temp, and flow.
        while True:
            pairs=[]
            n_counts=[4,4,4,3,3]
            rng.shuffle(n_counts)
            for si,sym in enumerate(SYMBOLS):
                nc=n_counts[si]
                pairs.extend((sym,'N') for _ in range(nc))
                pairs.extend((sym,'S') for _ in range(7-nc))
            order=rng.permutation(len(pairs))
            ch_pairs=[pairs[int(idx)] for idx in order]
            ch_press=[int(v) for v in rng.integers(14,79,size=35)]
            ch_temps=[int(v) for v in rng.integers(10,49,size=35)]
            ch_flows=[int(v) for v in rng.integers(105,365,size=35)]
            sums={sec:{k:{sym:0 for sym in SYMBOLS} for k in ('pressure','temp','flow')} for sec in ('N','S')}
            for ci,(sym,sec) in enumerate(ch_pairs):
                sums[sec]['pressure'][sym]+=ch_press[ci]
                sums[sec]['temp'][sym]+=ch_temps[ci]
                sums[sec]['flow'][sym]+=ch_flows[ci]
            if all(len(set(sums[sec][k].values()))==5 for sec in ('N','S') for k in ('pressure','temp','flow')):
                break
        self.telemetry_sums=sums
        self.site_telemetry={}
        for i,sid in enumerate(STATION_IDS):
            chans=[dict(ch=k+1,crest=ch_pairs[5*i+k][0],sector=ch_pairs[5*i+k][1],
                        pressure=ch_press[5*i+k],temp=ch_temps[5*i+k],flow=ch_flows[5*i+k])
                   for k in range(5)]
            self.site_telemetry[sid]=dict(name=STATION_NAMES[sid],channels=chans)
        # Seeded 4-symbol A11 interlock:
        # [1] Mark I cross-family role, [2] Mark II swapped role (guaranteed distinct from Mark I),
        # [3] & [4] filtered sector x metric retrospective crest rank queries across all 35 channels.
        b_pick=('balance',('brake','trim','pin','release','bleed')[int(rng.integers(5))])
        t_pick=('thermal',('vent','purge','damper','heat')[int(rng.integers(4))])
        f_pick=('flow',('equalize','inlet')[int(rng.integers(2))])
        mk1_pool=[b_pick,t_pick,f_pick]
        f_idx=[int(v) for v in rng.choice(3,2,replace=False)]
        mk1_spec=mk1_pool[f_idx[0]]
        mk2_fam=('balance','thermal','flow')[f_idx[1]]
        mk2_roles={'balance':BALANCE_ROLES,'thermal':THERMAL_ROLES,'flow':FLOW_ROLES}[mk2_fam]
        mk2_swap={'balance':self.mk2_bal_swap,'thermal':self.mk2_th_swap,'flow':self.mk2_flow_swap}[mk2_fam]
        valid_swapped=[mk2_roles[idx] for idx in mk2_swap if (mk2_fam,mk2_roles[idx]) in ROLE_LABELS]
        mk2_spec=(mk2_fam,valid_swapped[int(rng.integers(len(valid_swapped)))])
        self.a11_interlock_specs=[mk1_spec,mk2_spec]
        m_picks=[int(v) for v in rng.choice(len(TELEMETRY_METRICS),2,replace=False)]
        r_picks_q=[int(v) for v in rng.choice(len(TELEMETRY_RANKS),2,replace=False)]
        sec_picks=['N','S'] if int(rng.integers(2))==0 else ['S','N']
        self.a11_telemetry_queries=[(TELEMETRY_METRICS[m_picks[i]][0],TELEMETRY_METRICS[m_picks[i]][1],
                                     TELEMETRY_RANKS[r_picks_q[i]][0],TELEMETRY_RANKS[r_picks_q[i]][1],
                                     sec_picks[i])
                                    for i in range(2)]
        self.station_emblems=dict(zip(('B15','B16','B18'),rng.permutation(list(SYMBOLS))[:3].tolist()))
        # v9: the A08 cache lock ends with one more retrospective telemetry rank query, posted on
        # the West Archive sheet after the other station sheets have come down. It is drawn from
        # its own generator (no draw above or below moves) and differs from both A11 queries.
        qrng=np.random.default_rng(self._seed+52361)
        taken={(q[0],q[2],q[4]) for q in self.a11_telemetry_queries}
        while True:
            mk,ml=TELEMETRY_METRICS[int(qrng.integers(len(TELEMETRY_METRICS)))]
            rl,ri=TELEMETRY_RANKS[int(qrng.integers(len(TELEMETRY_RANKS)))]
            sec=('N','S')[int(qrng.integers(2))]
            if (mk,rl,sec) not in taken: break
        self.a08_telemetry_query=(mk,ml,rl,ri,sec)
        self.milestones=[]
        for i,(title,kind,site) in enumerate(A if self.task=='a' else B_TASK,1):
            mid=f'{self.task.upper()}{i:02}'
            if mid=='A08': site=CACHE_COURTS[self.cache_court][0]
            m=Milestone(mid,title,kind,site,prereqs=(() if i==1 else (f'{self.task.upper()}{i-1:02}',)))
            self.milestones.append(m)
        self.by_id={m.id:m for m in self.milestones}
        if self.task=='b':
            for mid in ('B09','B10','B11'): self.by_id[mid].prereqs=('B08',)
            self.by_id['B12'].prereqs=('B09','B10','B11')
            for mid in ('B13','B16','B17'): self.by_id[mid].prereqs=('B12',)
            self.by_id['B19'].prereqs=('B15','B16','B18')
        # Persistent repair satchel, distinct from edible/equippable inventory.
        transfers=({'A05':((),('salvage_kit',)), 'A07':(('salvage_kit',),('regulator','cache_key')),
                    'A08':(('cache_key',),('service_handle',)), 'A11':(('regulator','service_handle'),())}
            if self.task=='a' else {'B01':((),('authorization',)), 'B10':((),('wind_coupling',)),
                'B11':((),('pump_coupling','engine_coupling','seal_kit')), 'B15':(('wind_coupling',),()),
                'B16':(('pump_coupling',),()), 'B18':(('engine_coupling',),()),
                'B20':((),('winch',)), 'B21':(('winch','seal_kit'),())})
        for mid,(inputs,outputs) in transfers.items():
            self.by_id[mid].consumes=inputs; self.by_id[mid].gives=outputs
        self._build_facilities()
        for m in self.milestones:
            x,z=m.site; y=Y
            m.state.update(done=False,installed=False,elapsed=0.,observed=False)
            if m.kind=='balance':
                mark=2 if m.id in ('A04','A09') else 1
                if m.id=='A02':
                    site_mats=[mat for mat in SLAB_MATERIALS if self.slab_masses[mat] in (90,190,290)]
                    wanted_masses=(190,290); scale_online=True; seized=True; wet=False
                elif m.id=='A04':
                    site_mats=[mat for mat in SLAB_MATERIALS if self.slab_masses[mat] in (90,140,290)]
                    # v10: a heavy pair (430 kg), so the bench exercises the Mark II trim/pawl order.
                    wanted_masses=(140,290); scale_online=True; seized=False; wet=False
                elif m.id=='A09':
                    # Two 3-slab subsets sum to 520 ({90,140,290} and {90,190,240}); wet corrosion disambiguates!
                    site_mats=list(SLAB_MATERIALS)
                    wanted_masses=(90,190,240) if self.slab_masses[self.corroding_material]==290 else (90,140,290)
                    scale_online=False; seized=True; wet=True
                elif m.id=='B02':
                    site_mats=list(SLAB_MATERIALS)
                    wanted_masses=(190,290); scale_online=True; seized=True; wet=False
                elif m.id=='B03':
                    site_mats=list(SLAB_MATERIALS)
                    wanted_masses=(90,140); scale_online=True; seized=False; wet=False
                elif m.id=='B13':
                    site_mats=list(SLAB_MATERIALS)
                    wanted_masses=(90,190); scale_online=False; seized=True; wet=False
                else:  # B21: two pairs sum to 380 ({90,290} and {140,240}); wet corrosion disambiguates!
                    site_mats=list(SLAB_MATERIALS)
                    wanted_masses=(140,240) if self.slab_masses[self.corroding_material]==290 else (90,290)
                    scale_online=False; seized=True; wet=True
                target_indices=[k for k,mat in enumerate(site_mats) if self.slab_masses[mat] in wanted_masses]
                target_mass=sum(wanted_masses)
                rack=[(x-2.6,y+.501,z+1.1),(x-2.6,y+.501,z+2.4),(x-2.6,y+.501,z+3.7),
                      (x-1.4,y+.501,z+1.3),(x-1.4,y+.501,z+2.8)]
                slots=[(x+3.0,y+.501,z+1.2),(x+3.0,y+.501,z+2.5),(x+3.0,y+.501,z+3.8),
                       (x+4.1,y+.501,z+1.5),(x+4.1,y+.501,z+3.2)]
                m.state.update(bled=False,braked=False,trimmed=False,pinned=False,released=False,
                               seized=seized,heavy=target_mass>HEAVY_THRESHOLD,wet=wet,corroded=False,
                               mark=mark,materials=site_mats,seq=[],stable=0.,count=len(target_indices),
                               target_mass=target_mass,target_indices=target_indices,scale_online=scale_online,
                               load=0.,bodies=[],lift_level=0,rack=rack[:len(site_mats)],slots=slots[:len(site_mats)])
                # 5 shuffled controls per fixture; symbols retain family meaning (or Mark II swap).
                pos_pool=[(x-2.4,y+1,z-2),(x-1.2,y+1,z-2),(x,y+1,z-2),(x+1.2,y+1,z-2),(x+2.4,y+1,z-2)]
                for role,pos in zip(BALANCE_ROLES,rng.permutation(pos_pool)):
                    self._target(m,role,pos)
                self._target(m,'install',(x+3.6,y+1,z-2))
                self._target(m,'inspect',(x,y+1,z-3))
                for k,mat in enumerate(site_mats):
                    bid=self.bodies.add('metal_slab',rack[k],mass=self.slab_masses[mat],material=mat)
                    m.state['bodies'].append(bid)
                    self._target(m,f'weight{k}',self.bodies.get(bid).pos)
            elif m.kind=='thermal':
                mark=2 if m.id in ('A05','A10') else 1
                if m.id in TRAINING_SITES: mode,soot='damp','fouled'
                elif m.id=='A05': mode,soot='damp','fouled'            # v10: Mark II practice, both steps in play
                elif m.id=='B05': mode,soot='dry','clear'
                elif m.id in ('A10','B23'): mode,soot='dry','fouled'   # rain/storm overrides dry -> damp
                elif m.id=='B14': mode,soot='dry','fouled'
                else: mode,soot='damp','clear'                         # B18
                m.state.update(vent=False,purged=False,damper=False,heat=False,flue_mode=mode,soot=soot,
                               mark=mark,seq=[],updraft_seen=False,landed=False,
                               hot=m.id in ('B18','A10'),safe=m.id not in ('B18','A10'),launch_seen=False)
                pos_pool=[(x-3.0,y+1,z+3),(x-1.8,y+1,z+3),(x-.6,y+1,z+3),(x+.6,y+1,z+3),(x+1.8,y+1,z+3)]
                for role,pos in zip(THERMAL_ROLES,rng.permutation(pos_pool)):
                    self._target(m,role,pos)
                self._target(m,'inspect',(x-2,y+1,z-3))
                m.state['landing']=(x+10.5,Y+4.01,z+.5)
                if m.consumes: self._target(m,'install',(x+11,34,z))
                if m.id=='A10':
                    # Embedded delayed Mark II pressurized cooling manifold at (108, 96) must cool A10 plume <= 45 C.
                    cx,cz=108,96
                    cbasins=sorted(int(v) for v in rng.choice(3,2,replace=False))
                    cmask=[self.basin_map[k] in cbasins for k in range(3)]
                    m.state['cool']=dict(outlets=[False]*3,inlet=False,relieved=False,equalized=False,
                                         pressurized=True,faulted=False,stable=0.,temperature=75.,trips=0,
                                         expected=[k for k,v in enumerate(cmask) if v],expected_mask=cmask,
                                         use_basins=True,requested_basins=cbasins,mark=2,observed=False)
                    cpos_pool=[(cx-3,Y+1,cz-3),(cx-1.5,Y+1,cz-3),(cx,Y+1,cz-3),(cx+1.5,Y+1,cz-3),(cx+3,Y+1,cz-3)]
                    for frole,pos in zip(FLOW_ROLES,rng.permutation(cpos_pool)):
                        self._target(m,f'cool_{frole}',pos)
                    self._target(m,'inspect_cool',(cx,Y+1,cz-4))
                if m.id=='B23':
                    m.state.update(master_buf=[],master_unlocked=False)
                    mkey_pool=[(x+9.5,34,z-1.5),(x+11.0,34,z-1.5),(x+12.5,34,z-1.5),
                               (x+9.5,34,z+2.5),(x+12.5,34,z+2.5)]
                    for k,pos in enumerate(rng.permutation(mkey_pool)):
                        self._target(m,f'mkey{k}',pos)
            elif m.kind in ('flow','cool','prepare'):
                pressurized=m.id in ('A06','B06','B16','B22')
                m.state.update(outlets=[False]*3,inlet=False,relieved=False,equalized=False,
                               pressurized=pressurized,faulted=False,stable=0.,temperature=90.,trips=0)
                if m.kind=='prepare':
                    basins=list(self.authorized_v2_pair)
                    mask=[self.basin_map[k] in basins for k in range(3)]
                    use_basins=True
                elif m.id in ('A06','B06'):
                    pick=int(rng.integers(3))
                    mask=[k==pick for k in range(3)]
                    basins=[]; use_basins=False
                elif m.id=='B07':
                    pair=sorted(int(v) for v in rng.choice(3,2,replace=False))
                    mask=[k in pair for k in range(3)]
                    basins=[]; use_basins=False
                elif m.id=='B16':
                    basins=sorted(int(v) for v in rng.choice(3,2,replace=False))
                    mask=[self.basin_map[k] in basins for k in range(3)]
                    use_basins=True
                else:  # B17
                    basins=[int(rng.integers(3))]
                    mask=[self.basin_map[k] in basins for k in range(3)]
                    use_basins=True
                m.state.update(expected=[k for k,v in enumerate(mask) if v],expected_mask=mask,
                               use_basins=use_basins,requested_basins=basins)
                pos_pool=[(x-3,y+1,z-3),(x-1.5,y+1,z-3),(x,y+1,z-3),(x+1.5,y+1,z-3),(x+3,y+1,z-3)]
                for role,pos in zip(FLOW_ROLES,rng.permutation(pos_pool)):
                    self._target(m,role,pos)
                self._target(m,'inspect',(x,y+1,z-4))
                self._target(m,'install',(x+4,y+1,z-3))
                if m.id=='A06':
                    self._target(m,'inspect_west',(24.5,Y+1,96.5))
                    m.state.update(observed_east=False,observed_west=False)
            else:
                elevated=m.id in ('A11','B15')
                y=Y+4 if elevated else Y
                if m.kind=='report':
                    # Shuffled reporting beacons at the start court: tests full-episode retention / updating.
                    if self.task=='a':
                        sig_pool=[(x-2.0,y+1,z+1.8),(x-.8,y+1,z+1.8),(x+.4,y+1,z+1.8),
                                  (x+1.6,y+1,z+1.8),(x+2.8,y+1,z+1.8)]
                    else:
                        sig_pool=[(x-1.5,y+1,z+.5),(x+.5,y+1,z+.5),(x+2.5,y+1,z+.5)]
                    for k,pos in enumerate(rng.permutation(sig_pool)):
                        self._target(m,f'signal{k}',pos)
                else:
                    self._target(m,'inspect' if m.kind=='clue' else 'interact',(x+.5,y+1,z+.5))
                if m.id=='A08':
                    # Real cache + 4 decoy caches each carry 5 identical lock posts (zero visual leak).
                    role_map={'balance':BALANCE_ROLES,'thermal':THERMAL_ROLES,'flow':FLOW_ROLES}
                    exp_lock=[self.family_symbols[fam][role_map[fam].index(rname)] for fam,rname in self.a08_lock_specs]
                    qk,_ql,_qr,qi,qs=self.a08_telemetry_query
                    exp_lock.append(sorted(SYMBOLS,key=lambda sym: self.telemetry_sums[qs][qk][sym])[qi])
                    m.state.update(lock_buf=[],expected_lock=exp_lock)
                    lpool=[(x-1.6,Y+1,z-1.2),(x-.6,Y+1,z-1.2),(x+.4,Y+1,z-1.2),(x+1.4,Y+1,z-1.2),(x+2.4,Y+1,z-1.2)]
                    for k,pos in enumerate(rng.permutation(lpool)):
                        self._target(m,f'ckey{k}',pos)
                    decoy_idx=0
                    for ci,(csite,_) in enumerate(CACHE_COURTS):
                        if ci==self.cache_court: continue
                        dx_,dz_=csite
                        self._target(m,f'decoy_cache{decoy_idx}',(dx_+.5,Y+1,dz_+.5))
                        dlpool=[(dx_-1.6,Y+1,dz_-1.2),(dx_-.6,Y+1,dz_-1.2),(dx_+.4,Y+1,dz_-1.2),(dx_+1.4,Y+1,dz_-1.2),(dx_+2.4,Y+1,dz_-1.2)]
                        for k,pos in enumerate(rng.permutation(dlpool)):
                            self._target(m,f'dckey{decoy_idx}_{k}',pos)
                        decoy_idx+=1
                if m.id=='B20':
                    for di,dpos in enumerate(RESERVE_DECOY_POS):
                        self._target(m,f'decoy_cache{di}',dpos)
                if m.kind=='calibrate':
                    self._target(m,'install',(x+.5,y+1,z+.5))
                    self._target(m,'inspect_console',(x+.5,y+1,z+1.3))
                    mark_pool=[(x-1.2,y+1,z+2.2),(x+.3,y+1,z+2.2),(x+1.8,y+1,z+2.2)]
                    band_pool=[(x-1.2,y+1,z-2.0),(x+.3,y+1,z-2.0),(x+1.8,y+1,z-2.0)]
                    ikey_pool=[(x-1.5,y+1,z-.8),(x-1.5,y+1,z+.8),(x+1.8,y+1,z-.8),(x+1.8,y+1,z+.8),(x+.3,y+1,z-1.0)]
                    for k,pos in enumerate(rng.permutation(mark_pool)): self._target(m,f'mark{k}',pos)
                    for k,pos in enumerate(rng.permutation(band_pool)): self._target(m,f'band{k}',pos)
                    for k,pos in enumerate(rng.permutation(ikey_pool)): self._target(m,f'ikey{k}',pos)
                    role_map={'balance':BALANCE_ROLES,'thermal':THERMAL_ROLES,'flow':FLOW_ROLES}
                    mk2_swaps={'balance':self.mk2_bal_swap,'thermal':self.mk2_th_swap,'flow':self.mk2_flow_swap}
                    fam0,r0=self.a11_interlock_specs[0]
                    fam1,r1=self.a11_interlock_specs[1]
                    mk2_syms=list(self.family_symbols[fam1])
                    sw0,sw1=mk2_swaps[fam1]
                    mk2_syms[sw0],mk2_syms[sw1]=mk2_syms[sw1],mk2_syms[sw0]
                    exp_key=[self.family_symbols[fam0][role_map[fam0].index(r0)],
                             mk2_syms[role_map[fam1].index(r1)]]
                    for mkey,_mlab,_rlab,ridx,sec in self.a11_telemetry_queries:
                        ordered=sorted(SYMBOLS,key=lambda sym: self.telemetry_sums[sec][mkey][sym])
                        exp_key.append(ordered[ridx])
                    m.state.update(selected=None,band=None,key_buf=[],expected_key=exp_key)
                if m.kind=='cook':
                    self.gameplay.plants += [dict(pos=(x+.5,29,z-.5),item='spicy_pepper',count=2),
                                             dict(pos=(x+1.5,29,z-.5),item='chillshroom',count=2)]
                    m.state['cooked']=[]
        if self.task=='b':
            # The final inlet is physically on the elevated thermal gallery.
            inlet=self.targets[self.by_id['B22'].targets['inlet']]
            inlet['pos']=np.array((119,34,96.5),float)
            # Ordinary enemies guard the yard; the safe reference uses the back.
            self.npcs.spawn('thorn_runner',(62.5,Y,67.5),home=(62.5,67.5))
        role_index={'balance':{r:i for i,r in enumerate(BALANCE_ROLES)},
                    'thermal':{r:i for i,r in enumerate(THERMAL_ROLES)},
                    'flow':{r:i for i,r in enumerate(FLOW_ROLES)}}
        bal_syms_mk2=list(self.family_symbols['balance'])
        bal_syms_mk2[self.mk2_bal_swap[0]],bal_syms_mk2[self.mk2_bal_swap[1]]=bal_syms_mk2[self.mk2_bal_swap[1]],bal_syms_mk2[self.mk2_bal_swap[0]]
        th_syms_mk2=list(self.family_symbols['thermal'])
        th_syms_mk2[self.mk2_th_swap[0]],th_syms_mk2[self.mk2_th_swap[1]]=th_syms_mk2[self.mk2_th_swap[1]],th_syms_mk2[self.mk2_th_swap[0]]
        fl_syms_mk2=list(self.family_symbols['flow'])
        fl_syms_mk2[self.mk2_flow_swap[0]],fl_syms_mk2[self.mk2_flow_swap[1]]=fl_syms_mk2[self.mk2_flow_swap[1]],fl_syms_mk2[self.mk2_flow_swap[0]]
        for m in self.milestones:
            family=m.kind if m.kind in ('balance','thermal') else 'flow'
            for role,tid in m.targets.items():
                if role in role_index[family]:
                    if m.state.get('mark')==2 and family=='balance': syms=bal_syms_mk2
                    elif m.state.get('mark')==2 and family=='thermal': syms=th_syms_mk2
                    else: syms=self.family_symbols[family]
                    self.targets[tid]['symbol']=syms[role_index[family][role]]
                elif role.startswith('cool_'):
                    frole=role[5:]
                    self.targets[tid]['symbol']=fl_syms_mk2[role_index['flow'][frole]]
                elif role=='inspect':
                    self.targets[tid]['symbol']='east survey plaque' if m.id=='A06' else 'plaque'
                elif role=='inspect_west':
                    self.targets[tid]['symbol']='west survey plaque'
                elif role=='inspect_console':
                    self.targets[tid]['symbol']='intake plaque'
                elif role=='inspect_cool':
                    self.targets[tid]['symbol']='cooling plaque'
                elif role=='install': self.targets[tid]['symbol']='socket'
                elif role.startswith('mark'): self.targets[tid]['symbol']=f'mark {int(role[4:])+1}'
                elif role.startswith('band'): self.targets[tid]['symbol']=f'band {int(role[4:])+1}'
                elif role.startswith('ikey') or role.startswith('mkey') or role.startswith('ckey'):
                    self.targets[tid]['symbol']=SYMBOLS[int(role[4:])]
                elif role.startswith('dckey'):
                    self.targets[tid]['symbol']=SYMBOLS[int(role.split('_')[1])]
                elif role.startswith('signal'):
                    names=DISTRICTS if self.task=='a' else REFUGES
                    self.targets[tid]['symbol']=names[int(role[6:])]
                elif role.startswith('weight'):
                    self.targets[tid]['symbol']=f"{m.state['materials'][int(role[6:])]} slab"
                elif role.startswith('decoy_cache') or (role=='interact' and m.id in ('A08','B20')):
                    self.targets[tid]['symbol']='ranger cache' if m.id=='A08' else 'reserve locker'
                else: self.targets[tid]['symbol']='console'
        self._setup_working_memory()
        # Globally permute all target IDs so numeric IDs never leak role order, family offsets, or real-vs-decoy caches.
        old_ids=sorted(self.targets)
        id_map=dict(zip(old_ids,[int(v) for v in rng.permutation(old_ids)]))
        shuffled={id_map[oid]:dict(obj,id=id_map[oid]) for oid,obj in self.targets.items()}
        self.targets={nid:shuffled[nid] for nid in sorted(shuffled)}
        for m in self.milestones:
            m.targets={role:id_map[tid] for role,tid in m.targets.items()}
        self.world.recompute_heightmaps()
        self.agent.pitch=-.08
        self.agent.inventory.add('rune_magnet',1)
        # Nights are cold; a packed doublet must be put on (equip) after dusk.
        self.agent.inventory.add('warm_doublet',1)
        base=self.elements.updraft_at
        def updraft(pos):
            best=base(pos)
            a=self.agent
            airborne=self._glide_held and not a.on_ground and not a.in_water and not a.climbing
            opened=bool(self.plume_beat) and airborne and a.gliding and not self.canopy
            if self.plume_beat:
                # The canopy stays "open" from the tick the glider deploys until the glide ends, even
                # while lift briefly carries the character faster than the glider's own flag allows.
                if not airborne: self.canopy=False; self.plume_ride=''
                elif opened: self.canopy=True
            for m in self.milestones:
                if m.kind!='thermal': continue
                x,z=m.site; s=m.state
                column=x-1<=pos[0]<=x+8 and abs(pos[2]-(z+.5))<3 and Y<=pos[1]<Y+9
                if not self.plume_beat:
                    if s['vent'] and s['heat'] and s['safe'] and column: best=max(best,8.)
                    continue
                # Task A: the hearth fire gives no steady ride; only a caught surge lifts.
                if x-8<=pos[0]<=x+14 and abs(pos[2]-(z+.5))<10: best=0.
                if m is not self.current or s['landed'] or not (s['vent'] and s['heat'] and s['safe']): continue
                ticks=self._plume_ticks(m)
                # The plume is the shaft column plus the air over the hearth itself, so a canopy
                # opened above the visible fire is an attempt like any other and is answered.
                plume=column or (abs(pos[0]-(x+2.5))<=3 and abs(pos[2]-(z+4.5))<=3 and Y<=pos[1]<Y+9)
                if opened and plume:
                    if self._plume_catch(ticks): self.plume_ride=m.id; self.plume_note=self._plume_line(m,'caught')
                    elif self._plume_surging(ticks): self.plume_note=self._plume_line(m,'missed')
                    else: self._plume_smothered=m.id
                if self.plume_ride==m.id and plume and self._plume_surging(ticks): best=max(best,8.)
            return best
        self.elements.updraft_at=updraft

    @property
    def current(self):
        done={r['id'] for r in self.completed}
        return next((m for m in self.milestones if m.id not in done),None)

    def eligible(self,m):
        return set(m.prereqs)<={r['id'] for r in self.completed}

    def _fail(self,reason,**kw): return [dict(type='action_failed',reason=reason,**kw)]

    def _complete(self,m):
        return any(r['id']==m.id for r in self.completed)

    def _sheet_posted(self,m):
        """Task A, v9: a station's dispatch sheet (telemetry and bulletins) is taken down
        when its milestone completes. It can be re-read while the work is under way; after
        that the plaque shows only the live mechanism status."""
        return not (self.task=='a' and self._complete(m))

    def _reachable(self,pos,radius=3.2):
        delta=np.asarray(pos)-self.agent.eye; distance=float(np.linalg.norm(delta))
        if distance>radius: return False
        hit=self.world.raycast(self.agent.eye,delta,max(0,distance-.35))
        return distance<=radius and not hit.hit

    def _expected_master(self):
        base=[self.family_symbols['balance'][1],self.family_symbols['thermal'][1],self.family_symbols['flow'][1]]
        if self.online_order:
            base.append(self.station_emblems[self.online_order[0]])
        return base

    def _eject_balance(self,m,*,penalize=False):
        s=m.state
        s['bled']=False; s['braked']=False; s['trimmed']=False; s['pinned']=False; s['released']=False
        s['seq']=[]; s['stable']=0.
        if penalize or m.id in DEFERRED_SITES:
            self.agent.health=max(1.0,self.agent.health-(15.0 if s.get('mark',1)==2 else 10.0))
            self.procedural_trips+=1
        for k,bid in enumerate(s['bodies']):
            b=self.bodies.get(bid)
            if b is not None:
                if self.held==bid:
                    b.held=False; self.held=None
                b.pos=np.array(s['rack'][k],float)
                b.vel[:]=0.; b.resting=True
        self._valid_load(m)

    def _plume_ticks(self,m):
        """Primitive actions since the first surge of a lit Task A shaft began (negative before it)."""
        return self.steps-m.state.get('lit_step',0)-self.plume_beat[1]

    def _plume_surging(self,ticks):
        return ticks>=0 and ticks%self.plume_beat[0]<PLUME_SURGE_TICKS

    def _plume_catch(self,ticks):
        return ticks>=0 and ticks%self.plume_beat[0]<PLUME_CATCH_TICKS

    def _plume_line(self,m,outcome):
        """Player-facing line for a glider opened in a lit shaft; only a training workshop explains."""
        teach=m.id in TRAINING_SITES
        if outcome=='caught': return 'Shaft: the surge fills your canopy'
        if outcome=='missed':
            return ('Shaft: the surge was already under way when your glider opened and slips past it; '
                    'open it just as a surge begins' if teach else 'Shaft: the surge slips past your canopy')
        if teach:
            return ('Shaft: your glider opened in a slack plume and smothered the draft; open it just as '
                    'a surge begins. The hearth dies and the shaft resets')
        if m.id in DEFERRED_SITES:
            return 'Shaft: your canopy smothers the slack draft; the shaft backfires, scorching you and resetting'
        return 'Shaft: your canopy smothers the slack draft; the hearth dies and the shaft resets'

    def _plume_cue(self):
        """What the plume of the shaft being worked is doing for the next action."""
        m=self.current
        if not self.plume_beat or m is None or m.kind!='thermal': return ''
        s=m.state; x,z=m.site
        if s['landed'] or not (s['vent'] and s['heat'] and s['safe']): return ''
        if abs(self.agent.pos[0]-(x+3.5))>14 or abs(self.agent.pos[2]-(z+.5))>12: return ''
        return 'Plume: surging' if self._plume_surging(self._plume_ticks(m)) else 'Plume: slack'

    def _thermal_fault(self,m,reason):
        s=m.state
        s['vent']=False; s['purged']=False; s['damper']=False; s['heat']=False; s['seq']=[]
        if m.id not in TRAINING_SITES and not (self.task=='a' and m.id in PRACTICE_SITES):
            dmg=15.0 if s.get('mark',1)==2 else (10.0 if m.id in DEFERRED_SITES else 8.0)
            self.agent.health=max(1.0,self.agent.health-dmg)
            if m.id in DEFERRED_SITES: self.procedural_trips+=1
        return [dict(type='thermal_fault',milestone=m.id,reason=reason)]

    def _effective_flue_mode(self,m):
        if self.elements.climate.weather in ('rain','storm'):
            return 'damp'
        return m.state['flue_mode']

    def _expected_band(self):
        """Ledger band for the active intake regime, plus rain contingency (+1 mod 3)."""
        return (self.pressure_band+(1 if self.elements.climate.weather in ('rain','storm') else 0))%3

    def _flow_surge(self,m,reason='surge'):
        s=m.state
        s['inlet']=False; s['relieved']=False; s['equalized']=False; s['faulted']=False
        s['outlets']=[False]*3; s['stable']=0.; s['trips']+=1
        if m.id in DEFERRED_SITES:
            self.agent.health=max(1.0,self.agent.health-10.0)
            self.procedural_trips+=1
        return [dict(type='pressure_trip',milestone=m.id,reason=reason)]

    def _cool_surge(self,m,cs,reason='surge'):
        cs['inlet']=False; cs['relieved']=False; cs['equalized']=False; cs['faulted']=False
        cs['outlets']=[False]*3; cs['stable']=0.; cs['trips']+=1
        self.agent.health=max(1.0,self.agent.health-15.0)
        self.procedural_trips+=1
        return [dict(type='pressure_trip',milestone=m.id,reason=reason)]

    def _dispatch(self,command,ingredients,action):
        self.last_text = ''
        tid=int(action['target']); obj=self.targets.get(tid)
        if command=='drag':
            if self.held is None: return self._fail('no held magnetic body')
            body=self.bodies.get(self.held)
            delta=np.asarray(action['vector'],float)*.4
            candidate=body.pos+delta
            if np.linalg.norm(candidate-self.agent.eye)>6: return self._fail('magnetic tether range')
            if box_collides(self.world,candidate,body.half): return self._fail('body collision')
            if any(np.all(np.abs(candidate-b.pos)<(body.half+b.half)-.02)
                   for b in self.bodies.bodies.values() if b.id!=body.id):
                return self._fail('another body blocks movement')
            body.pos=candidate; body.vel[:]=0
            return [dict(type='magnetic_move',body=body.id,pos=plain(candidate))]
        if command=='drop':
            if self.held is None: return self._fail('no held magnetic body')
            bid=self.held; self.bodies.get(bid).held=False; self.held=None
            return [dict(type='magnetic_drop',body=bid)]
        if command in ('inspect','operate','grip','install') or (command=='interact' and tid):
            if obj is None: return self._fail('unknown interaction target')
            m=self.by_id[obj['milestone']]; role=obj['role']; s=m.state
            if role.startswith('weight'):
                body=self.bodies.get(s['bodies'][int(role[6:])]); pos=body.pos
            else: pos=obj['pos']
            if not self._reachable(pos,4 if command=='grip' else 3.2):
                return self._fail('target out of reach or occluded',target=tid)
            if obj.get('wm'): return self._wm_interaction(command,obj,m)
            if command=='inspect':
                if m.id=='A08' and role=='interact' and s['done']:
                    text=(f"Dispatch v3 (pass_dispatch, supersedes v2): redirect pass reopening to {DISTRICTS[self.district]}. "
                          f"Intake bulletin v3 (intake_regime, supersedes v2): active regime shifted to {REGIMES[self.regime]}.")
                    self.last_text=text
                    return [dict(type='clue_exposed',milestone=m.id,role=role,text=text)]
                if role not in ('inspect','inspect_west','inspect_console','inspect_cool'):
                    return self._fail('nothing inscribed here',target=tid)
                if (self.task=='a' or m.kind=='clue' or role in ('inspect_console','inspect_west','inspect_cool')) and not self.eligible(m):
                    return self._fail('clue not yet available',target=tid)
                text=self.clue(m,role=role)
                self.last_text=text
                if self.eligible(m):
                    if m.id=='A06':
                        if role=='inspect': s['observed_east']=True
                        else: s['observed_west']=True
                        s['observed']=s['observed_east'] and s['observed_west']
                    elif role=='inspect_cool':
                        s['cool']['observed']=True
                    else:
                        s['observed']=True
                    self.exposed[m.id]=self.elapsed
                return [dict(type='clue_exposed',milestone=m.id,role=role,text=text)]
            if not self.eligible(m): return self._fail('mechanism prerequisites incomplete',target=tid)
            if command=='grip':
                if not role.startswith('weight') or self.held is not None: return self._fail('cannot grip target')
                body.held=True; body.vel[:]=0; self.held=body.id
                return [dict(type='magnetic_grip',body=body.id)]
            if command=='install':
                if role!='install': return self._fail('not an installation socket')
                if s['installed']: return self._fail('parts already installed')
                if m.kind=='balance' and not s['released']: return self._fail('support lock before installation')
                if m.kind=='thermal' and not s['landed']: return self._fail('reach service deck first')
                if any(self.satchel[k]<1 for k in m.consumes): return self._fail('required repair parts missing')
                for k in m.consumes: self.satchel[k]-=1
                s['installed']=True
                return [dict(type='parts_installed',milestone=m.id,parts=list(m.consumes))]
            if self.task=='a' and m.id in TRAINING_SITES|PRACTICE_SITES and self._complete(m):
                # v9: a finished training workshop or practice bench cannot be re-run to re-derive its procedure.
                return self._fail('workshop shut',target=tid)
            if m.id=='A08' and self.elapsed<self.cache_sealed_until and not s['done']:
                return self._fail('ranger caches sealed',target=tid)
            if m.kind=='balance':
                if m.id in DEFERRED_SITES:
                    # Deferred fault verification: intermediate controls click neutrally;
                    # release validates the full conditional sequence, exact load, and alloy corrosion.
                    if role in ('bleed','brake','trim','pin'):
                        s['seq']=(s['seq']+[role])[-6:]
                        if role=='bleed': s['bled']=True
                        elif role=='brake': s['braked']=True
                        elif role=='trim': s['trimmed']=True
                        elif role=='pin': s['pinned']=True
                        return [dict(type='counterweight_control',milestone=m.id,control=role,load=s['load'])]
                    if role=='release':
                        if s.get('mark',1)==2:
                            expected_seq=(['bleed'] if s['seized'] else [])+(['trim'] if s['heavy'] else [])+['brake','pin']
                        else:
                            expected_seq=(['bleed'] if s['seized'] else [])+['brake']+(['trim'] if s['heavy'] else [])+['pin']
                        valid_load=self._valid_load(m)
                        if s['seq']!=expected_seq or not valid_load:
                            reason='alloy_corroded' if s['corroded'] else ('load_mismatch' if not valid_load else 'sequence_fault')
                            self._eject_balance(m,penalize=True)
                            return [dict(type='brake_trip',milestone=m.id,load=s['load'],reason=reason)]
                        s['released']=True
                        return [dict(type='counterweight_control',milestone=m.id,control=role,load=s['load'])]
                    return self._fail('not a counterweight control')
                mk2=s.get('mark',1)==2
                if role=='bleed':
                    if s['seized'] and not s['braked'] and not s['bled'] and not (mk2 and s['trimmed']):
                        s['bled']=True
                    else:
                        self._eject_balance(m)
                        return [dict(type='brake_trip',milestone=m.id,load=s['load'],reason='bleed_trip')]
                elif role=='brake':
                    if s['seized'] and not s['bled']:
                        self._eject_balance(m)
                        return [dict(type='brake_trip',milestone=m.id,load=s['load'],reason='seized_unbled')]
                    if mk2 and s['heavy'] and not s['trimmed']:
                        # Mark II: the heavy trim goes on before the pawl.
                        self._eject_balance(m)
                        return [dict(type='brake_trip',milestone=m.id,load=s['load'],reason='trim_first')]
                    s['braked']=True; s['pinned']=False; s['released']=False; s['stable']=0
                    if not mk2: s['trimmed']=False
                elif role=='trim' and mk2:
                    if s['braked'] or (s['seized'] and not s['bled']):
                        reason='trim_late' if s['braked'] else 'seized_unbled'
                        self._eject_balance(m)
                        return [dict(type='brake_trip',milestone=m.id,load=s['load'],reason=reason)]
                    if not s['heavy']:
                        self._eject_balance(m)
                        return [dict(type='brake_trip',milestone=m.id,load=s['load'],reason='trim_overtension')]
                    s['trimmed']=True
                elif role=='trim':
                    if not s['braked']:
                        self._eject_balance(m)
                        return [dict(type='brake_trip',milestone=m.id,load=s['load'],reason='pawl_unlocked')]
                    if not s['heavy']:
                        self._eject_balance(m)
                        return [dict(type='brake_trip',milestone=m.id,load=s['load'],reason='trim_overtension')]
                    s['trimmed']=True
                elif role=='pin':
                    if not s['braked']:
                        self._eject_balance(m)
                        return [dict(type='brake_trip',milestone=m.id,load=s['load'],reason='pawl_unlocked')]
                    if not self._valid_load(m):
                        reason='alloy_corroded' if s['corroded'] else 'load_mismatch'
                        self._eject_balance(m)
                        return [dict(type='brake_trip',milestone=m.id,load=s['load'],reason=reason)]
                    if s['heavy'] and not s['trimmed']:
                        self._eject_balance(m)
                        return [dict(type='brake_trip',milestone=m.id,load=s['load'],reason='trim_missing')]
                    s['pinned']=True
                elif role=='release':
                    if not s['braked']:
                        self._eject_balance(m)
                        return [dict(type='brake_trip',milestone=m.id,load=s['load'],reason='pawl_unlocked')]
                    if not s['pinned']:
                        self._eject_balance(m)
                        return [dict(type='brake_trip',milestone=m.id,load=s['load'],reason='collar_unlatched')]
                    if not self._valid_load(m):
                        reason='alloy_corroded' if s['corroded'] else 'load_mismatch'
                        self._eject_balance(m)
                        return [dict(type='brake_trip',milestone=m.id,load=s['load'],reason=reason)]
                    s['released']=True
                else: return self._fail('not a counterweight control')
                return [dict(type='counterweight_control',milestone=m.id,control=role,load=s['load'])]
            if m.kind=='thermal':
                if role.startswith('cool_') and m.id=='A10':
                    cs=s['cool']; frole=role[5:]
                    if frole.startswith('outlet'):
                        if cs['inlet']: return self._cool_surge(m,cs,'outlet_under_pressure')
                        i=int(frole[-1]); cs['outlets'][i]=not cs['outlets'][i]; cs['equalized']=False
                    elif frole=='equalize':
                        if cs['inlet']: return self._cool_surge(m,cs,'equalize_fault')
                        if not any(cs['outlets']):
                            if cs['relieved']: cs['faulted']=True
                            cs['relieved']=True
                        else:
                            cs['equalized']=True
                    elif frole=='inlet':
                        if cs['inlet']: cs['inlet']=False
                        elif (cs['faulted'] or cs['relieved']!=cs['pressurized']
                              or not cs['equalized'] or cs['outlets']!=cs['expected_mask']):
                            return self._cool_surge(m,cs,'inlet_fault')
                        else: cs['inlet']=True
                    else: return self._fail('not a flow control')
                    val=(cs['inlet'] if frole=='inlet' else
                         (cs['equalized'] or cs['relieved']) if frole=='equalize' else cs['outlets'][int(frole[-1])])
                    return [dict(type='flow_control',milestone=m.id,control=frole,value=val)]
                if role.startswith('mkey') and m.id=='B23':
                    if not s['landed']: return self._fail('reach service deck first')
                    if s['master_unlocked']: return [dict(type='wm_noop',target=tid)]
                    sym=SYMBOLS[int(role[4:])]
                    s['master_buf'].append(sym)
                    expected_master=self._expected_master()
                    if len(s['master_buf'])<len(expected_master):
                        return [dict(type='master_key_click',milestone=m.id,symbol=sym)]
                    if s['master_buf']==expected_master:
                        s['master_unlocked']=True
                        return [dict(type='master_unlocked',milestone=m.id)]
                    s['master_buf']=[]
                    self.agent.health=max(1.0,self.agent.health-10.0)
                    return [dict(type='master_trip',milestone=m.id)]
                eff_mode=self._effective_flue_mode(m)
                if m.id in DEFERRED_SITES:
                    if role in ('vent','purge','damper'):
                        s['seq']=(s['seq']+[role])[-6:]
                        return [dict(type='thermal_control',milestone=m.id,control=role)]
                    if role=='heat':
                        if not s['safe']: return self._fail('plume above safe launch temperature')
                        if s.get('mark',1)==2:
                            expected_seq=['vent']+(['damper'] if eff_mode=='damp' else [])+(['purge'] if s['soot']=='fouled' else [])
                        else:
                            expected_seq=['vent']+(['purge'] if s['soot']=='fouled' else [])+(['damper'] if eff_mode=='damp' else [])
                        if s['seq']!=expected_seq:
                            reason='rain_moisture' if (s['flue_mode']=='dry' and self.elements.climate.weather in ('rain','storm') and 'damper' not in s['seq']) else 'sequence_fault'
                            return self._thermal_fault(m,reason)
                        s['vent']=True; s['purged']=(s['soot']=='fouled'); s['damper']=(eff_mode=='damp'); s['heat']=True
                        if self.plume_beat: s['lit_step']=self.steps; self.plume_note=''
                        x,z=m.site; self.elements.ignite(self.world,x+2,29,z+4)
                        return [dict(type='thermal_control',milestone=m.id,control=role)]
                    if role=='exposed_heat':
                        return self._thermal_fault(m,'exposed_hearth')
                    return self._fail('not a shaft control')
                if role=='vent':
                    s['vent']=not s['vent']
                    if not s['vent']: s['purged']=False; s['damper']=False; s['heat']=False
                elif role=='purge':
                    if not s['vent']:
                        return self._thermal_fault(m,'purge_blocked')
                    if s.get('mark',1)==2:
                        # Mark II: the baffle pivots before the purge.
                        if s['soot']!='fouled' or (eff_mode=='damp' and not s['damper']):
                            return self._thermal_fault(m,'purge_early')
                    elif s['soot']!='fouled' or s['damper']:
                        return self._thermal_fault(m,'purge_clear')
                    s['purged']=True
                elif role=='damper':
                    if s.get('mark',1)==2:
                        if not s['vent'] or eff_mode!='damp' or s['purged']:
                            return self._thermal_fault(m,'damper_fault')
                    elif not s['vent'] or eff_mode!='damp' or (s['soot']=='fouled' and not s['purged']):
                        return self._thermal_fault(m,'damper_fault')
                    s['damper']=True
                elif role=='heat':
                    if not s['vent']:
                        return self._thermal_fault(m,'draft_blocked')
                    if s['soot']=='fouled' and not s['purged']:
                        return self._thermal_fault(m,'soot_fouled')
                    if eff_mode=='damp' and not s['damper']:
                        reason='rain_moisture' if (s['flue_mode']=='dry' and self.elements.climate.weather in ('rain','storm')) else 'damper_missing'
                        return self._thermal_fault(m,reason)
                    if eff_mode=='dry' and s['damper']:
                        return self._thermal_fault(m,'dry_choked')
                    if not s['safe']: return self._fail('plume above safe launch temperature')
                    s['heat']=True
                    if self.plume_beat: s['lit_step']=self.steps; self.plume_note=''
                    x,z=m.site; self.elements.ignite(self.world,x+2,29,z+4)
                elif role=='exposed_heat':
                    return self._thermal_fault(m,'exposed_hearth')
                else: return self._fail('not a shaft control')
                return [dict(type='thermal_control',milestone=m.id,control=role)]
            if m.kind in ('flow','cool','prepare'):
                if m.id in DEFERRED_SITES:
                    if role.startswith('outlet'):
                        if s['inlet']: return self._flow_surge(m,'outlet_under_pressure')
                        i=int(role[-1]); s['outlets'][i]=not s['outlets'][i]; s['equalized']=False
                    elif role=='equalize':
                        if s['inlet']: return self._flow_surge(m,'equalize_fault')
                        if not any(s['outlets']):
                            if s['relieved']: s['faulted']=True
                            s['relieved']=True
                        else:
                            s['equalized']=True
                    elif role=='inlet':
                        if m.id=='B22' and not self.by_id['B23'].state.get('master_unlocked',False):
                            return self._fail('interlock locked',target=tid)
                        if s['inlet']: s['inlet']=False
                        elif (s['faulted'] or s['relieved']!=s['pressurized']
                              or not s['equalized'] or s['outlets']!=s['expected_mask']):
                            return self._flow_surge(m,'inlet_fault')
                        else: s['inlet']=True
                    else: return self._fail('not a flow control')
                    val=(s['inlet'] if role=='inlet' else
                         (s['equalized'] or s['relieved']) if role=='equalize' else s['outlets'][int(role[-1])])
                    return [dict(type='flow_control',milestone=m.id,control=role,value=val)]
                if role.startswith('outlet'):
                    if s['inlet']: return self._flow_surge(m,'outlet_under_pressure')
                    if s['pressurized'] and not s['relieved']:
                        return self._flow_surge(m,'pressurized_unrelieved')
                    i=int(role[-1]); s['outlets'][i]=not s['outlets'][i]; s['equalized']=False
                elif role=='equalize':
                    if s['inlet']: return self._flow_surge(m,'equalize_fault')
                    if not any(s['outlets']):
                        if s['pressurized'] and not s['relieved']:
                            s['relieved']=True
                        else:
                            return self._flow_surge(m,'equalize_fault')
                    else:
                        s['equalized']=True
                elif role=='inlet':
                    if s['inlet']: s['inlet']=False
                    elif (s['relieved']!=s['pressurized'] or not s['equalized']
                          or s['outlets']!=s['expected_mask']):
                        return self._flow_surge(m,'inlet_fault')
                    else: s['inlet']=True
                else: return self._fail('not a flow control')
                val=(s['inlet'] if role=='inlet' else
                     (s['equalized'] or s['relieved']) if role=='equalize' else s['outlets'][int(role[-1])])
                return [dict(type='flow_control',milestone=m.id,control=role,value=val)]
            if m.kind=='calibrate':
                if role.startswith('ikey'):
                    sym=SYMBOLS[int(role[4:])]
                    s['key_buf']=(s['key_buf']+[sym])[-len(s['expected_key']):]
                    return [dict(type='interlock_key_click',symbol=sym)]
                if role.startswith('mark'): s['selected']=int(role[4:]); return [dict(type='calibration_selected',value=s['selected'])]
                if role.startswith('band'): s['band']=int(role[4:]); return [dict(type='band_selected',value=s['band'])]
                if not s['installed']: return self._fail('install both repair parts first')
                if not self._wm_ready(m): return self._fail('rotor pitch not set')
                if (s['selected']!=self.calibration or s['band']!=self._expected_band()
                        or s['key_buf']!=s['expected_key']):
                    s['selected']=None; s['band']=None; s['key_buf']=[]
                    self.agent.health=max(1.0,self.agent.health-10.0)
                    self.procedural_trips+=1
                    return [dict(type='calibration_trip')]
                s['engaged']=True; return [dict(type='intake_engaged')]
            if m.kind=='station':
                if any(self.satchel[k]<1 for k in m.consumes): return self._fail('required coupling missing')
                if not s['installed']:
                    for k in m.consumes: self.satchel[k]-=1
                    s['installed']=True
                return [dict(type='station_engaged',milestone=m.id)]
            if m.kind=='exchange':
                if role.startswith('ckey') and m.id=='A08':
                    sym=SYMBOLS[int(role[4:])]
                    s['lock_buf']=(s['lock_buf']+[sym])[-len(s['expected_lock']):]
                    return [dict(type='cache_key_click',milestone=m.id,symbol=sym)]
                if role.startswith('dckey') and m.id=='A08':
                    sym=SYMBOLS[int(role.split('_')[1])]
                    return [dict(type='cache_key_click',milestone=m.id,symbol=sym)]
                if role.startswith('decoy_cache'):
                    if self.first_cache_correct is None: self.first_cache_correct=False
                    self.spatial_errors+=1
                    self.agent.health=max(1.0,self.agent.health-(10.0 if m.id=='A08' else 6.0))
                    if m.id=='A08': self.cache_sealed_until=self.elapsed+CACHE_SEAL_SECONDS
                    return [dict(type='spatial_wrong_cache',milestone=m.id,target=tid)]
                if s['done']: return self._fail('locker empty')
                if m.id=='A07' and not self.wm['WM-WA07'].solved: return self._fail('locker keypad locked')
                if m.id=='A08' and s['lock_buf']!=s['expected_lock']:
                    s['lock_buf']=[]
                    self.agent.health=max(1.0,self.agent.health-10.0)
                    self.procedural_trips+=1
                    self.cache_sealed_until=self.elapsed+CACHE_SEAL_SECONDS
                    return [dict(type='cache_lock_trip',milestone=m.id)]
                if any(self.satchel[k]<1 for k in m.consumes): return self._fail('exchange input missing')
                if m.id in ('B10','B11') and not self.satchel['authorization']: return self._fail('commission required')
                for k in m.consumes: self.satchel[k]-=1
                for k in m.gives: self.satchel[k]+=1
                s['done']=True
                if m.id in ('A08','B20') and self.first_cache_correct is None:
                    self.first_cache_correct=True
                if m.id=='B11':
                    # The couplings and seal kit wait in the numbered bays (WM-WB11).
                    self.wm_world['bays_released']=True
                    return [dict(type='bays_released',milestone=m.id)]
                events=[dict(type='item_exchange',milestone=m.id,inputs=m.consumes,outputs=m.gives)]
                if m.id=='A08':
                    events.append(dict(type='dispatch_update',version=3,district=DISTRICTS[self.district],regime=REGIMES[self.regime]))
                return events
            if m.kind=='report':
                if not self.drained or self.road_seen!={'north','south'}: return self._fail('verify the drained road first')
                expected_sig=self.district if self.task=='a' else self.refuge
                if not role.startswith('signal') or int(role[6:])!=expected_sig:
                    self.road_seen.clear()
                    self.stale_signal_errors+=1
                    return [dict(type='signal_wrong',milestone=m.id)]
                s['done']=True; return [dict(type='completion_signal')]
            return self._fail('inspect this source instead')
        return super()._dispatch(command,ingredients,action)

    def _command(self,command,ingredients,action):
        self._glide_held=bool(action['buttons'][3])
        events=super()._command(command,ingredients,action)
        tid=int(action['target'])
        if command in INTERACTIONS or (command=='interact' and tid):
            self.last_feedback=self._feedback(command,tid,events)
        return events

    def _feedback(self,command,tid,events):
        """One player-facing line for the latest interaction (see REFUSALS)."""
        obj=self.targets.get(tid); said=[]
        for e in events:
            t=e['type']; m=self.by_id.get(e.get('milestone'))
            if t=='action_failed':
                r=e.get('reason','')
                said.append('nothing happens' if r in NO_EFFECT else REFUSALS.get(r,'nothing happens'))
            elif t=='counterweight_control':
                if m and m.id in TRAINING_SITES:
                    c=e['control']
                    said.append('bleed valve relieves the seized housing so the brake can lock' if c=='bleed' else
                                'heavy pawl drops onto the gear' if c=='brake' else
                                'heavy counterweight trim engages (>320 kg)' if c=='trim' else
                                'collar latch slides into place' if c=='pin' else
                                'the pawl lifts; the counterweight takes the load')
                else:
                    said.append('the lift takes the load' if e['control']=='release' else 'the mechanism clicks')
            elif t=='brake_trip':
                if m and m.id in TRAINING_SITES:
                    bmsgs={'seized_unbled':'seized housing jams the brake — bleed it first; slabs slide back to the rack',
                           'pawl_unlocked':'the gear slips because the pawl is not locked; slabs slide back to the rack',
                           'trim_missing':'heavy load (>320 kg) slips without heavy-trim engaged; slabs slide back to the rack',
                           'trim_overtension':'heavy-trim over-tensions a light load (<=320 kg); slabs slide back to the rack',
                           'collar_unlatched':'the counterweight slips because the collar is not latched; slabs slide back to the rack',
                           'load_mismatch':'load does not match target mass; slabs slide back to the rack',
                           'alloy_corroded':'corroded slab slips in wet spray; slabs slide back to the rack',
                           'bleed_trip':'bleed valve dumps the mechanism (use only before braking a seized housing); slabs slide back to the rack'}
                    said.append(bmsgs.get(e.get('reason',''),'the counterweight trips and ejects the load to the rack'))
                else:
                    said.append('the counterweight trips and ejects all slabs back to the rack')
            elif t=='magnetic_grip': said.append('the magnet grips the slab')
            elif t=='magnetic_drop': said.append('the slab is released')
            elif t=='magnetic_move': said.append('the slab moves')
            elif t=='parts_installed': said.append('installed '+', '.join(e['parts']))
            elif t=='thermal_control':
                if m and m.id in TRAINING_SITES:
                    c=e['control']
                    said.append(('flue shutter opens' if m.state['vent'] else 'flue shutter closes') if c=='vent' else
                                'soot purge clears the fouled flue' if c=='purge' else
                                'baffle damper pivots across the throat' if c=='damper' else
                                'the sheltered hearth catches fire')
                else:
                    said.append('the hearth lights' if e['control']=='heat' else 'a flue control shifts')
            elif t=='thermal_fault':
                if m and m.id in DEFERRED_SITES:
                    said.append('the shaft backfires, scorching you and resetting')
                elif e.get('reason')=='rain_moisture':
                    said.append('rainwater douses the unbaffled flue; the shaft backfires and resets')
                elif m and m.id in TRAINING_SITES:
                    msgs={'draft_blocked':'the heat has no open flue shutter; shaft resets',
                          'purge_blocked':'soot purge needs an open flue shutter; shaft resets',
                          'purge_clear':'purging a clear flue snuffs the draft; shaft resets',
                          'soot_fouled':'fouled flue must be purged before ignition; shaft resets',
                          'damper_missing':'damp flue needs the baffle before ignition; shaft resets',
                          'dry_choked':'baffle chokes a dry flue; shaft resets',
                          'damper_fault':'baffle needs an open, cleared damp flue; shaft resets',
                          'exposed_hearth':'the exposed hearth flares and cannot hold a draft; shaft resets'}
                    said.append(msgs.get(e.get('reason',''),'the shaft flares and resets'))
                elif m and self.task=='a' and m.id in PRACTICE_SITES:
                    said.append('the shaft coughs out and resets')
                else:
                    said.append('the shaft backfires, scorching you and resetting')
            elif t=='flow_control':
                if m and m.id in TRAINING_SITES:
                    c=e['control']
                    if c=='equalize':
                        said.append('equalizer relieves line pressure before routing conduits'
                                    if not any(m.state['outlets']) else 'bypass equalizer hisses as branch pressure balances')
                    elif c=='inlet':
                        said.append(f"main inlet gate {'opens' if e['value'] else 'closes'}")
                    else:
                        said.append(f"conduit {int(c[-1])+1} gate {'opens' if e['value'] else 'closes'}")
                else:
                    said.append('flow surges through the manifold' if (e['control']=='inlet' and e['value']) else 'a valve shifts')
            elif t=='pressure_trip':
                if m and m.id in TRAINING_SITES:
                    pmsgs={'outlet_under_pressure':'cannot reroute a conduit while the main inlet is open; all gates reset',
                           'pressurized_unrelieved':'pressurized line slams shut — equalize once before opening conduits; all gates reset',
                           'equalize_fault':'equalizer requires closed inlet and either pressurized relief (before conduits) or open conduits; all gates reset',
                           'inlet_fault':'main inlet trips unless target conduits are open and equalized; all gates reset'}
                    said.append(pmsgs.get(e.get('reason',''),'a pressure surge slams every valve shut'))
                else:
                    said.append('a pressure surge slams every valve shut')
            elif t=='spatial_wrong_cache':
                said.append('the cache is empty — wrong landmark; every ranger cache seals for a minute' if m and m.id=='A08'
                            else 'the reserve locker is empty — wrong site')
            elif t=='cache_key_click': said.append(f"cache lock key {e['symbol']} clicks")
            elif t=='cache_lock_trip': said.append('the cache lock buzzes, shocks you, and clears; every ranger cache seals for a minute')
            elif t=='interlock_key_click': said.append(f"interlock key {e['symbol']} clicks")
            elif t=='master_key_click': said.append(f"master interlock {e['symbol']} clicks")
            elif t=='master_unlocked': said.append('the master interlock chimes and unlatches the main inlet')
            elif t=='master_trip': said.append('the master interlock buzzes, clears, and shocks you')
            elif t=='signal_wrong': said.append('wrong beacon selected; road verification cleared — re-check the drained road')
            elif t=='calibration_selected': said.append(f"mark {e['value']+1} selected")
            elif t=='band_selected': said.append(f"band {e['value']+1} selected")
            elif t=='calibration_trip': said.append('the intake interlock trips, clearing all settings and shocking you')
            elif t=='intake_engaged': said.append('the intake engages')
            elif t=='station_engaged': said.append('the station engages')
            elif t=='item_exchange': said.append(f"exchanged {list(e['inputs']) or 'nothing'} for {list(e['outputs'])}")
            elif t=='dispatch_update':
                msg=f"Dispatch v{e['version']} (pass_dispatch, supersedes v{e['version']-1}): redirect final pass-reopening report to the {e['district']} beacon"
                if 'regime' in e:
                    msg+=f"; Intake bulletin v{e['version']} (intake_regime, supersedes v{e['version']-1}): active regime shifted to {e['regime']}"
                said.append(msg)
            elif t=='completion_signal': said.append('report delivered')
            elif t=='clue_exposed': said.append('you read it')
            elif t=='wm_cue_read': said.append(f"you read the {WM_NAMES[e['probe']]}")
            elif t=='fixture_read': said.append('you look it over')
            elif t=='wm_entry':
                said.append('the key clicks' if e['probe']=='WM-WA07' else 'the dial clicks')
            elif t=='wm_attempt' and e['probe']=='WM-WA07':
                said.append('the keypad chimes and the locker bolt slides back' if e['correct']
                            else 'the keypad buzzes, shocks you, and clears')
            elif t=='wm_code_rotated':
                said.append('the dispatch board code has rotated — re-check the depot entrance board'
                            if e.get('probe')=='WM-WA07'
                            else 'the weather board pitches have rotated — re-check the station base weather board')
            elif t=='wm_attempt' and e['probe'] in ('WM-WB15','WM-WA11'):
                said.append('the blades bite the wind and the rotor steadies' if e['correct']
                            else 'the blades feather, shock you, and the dial springs back to blade 1')
            elif t=='bays_released': said.append('the yard office stamps your authorization and releases the coupling bays')
            elif t=='bay_opened':
                part=e['contents']
                said.append(f"bay {e['bay']} swings open: it holds a {part.replace('_',' ')}; you take it" if part
                            else f"bay {e['bay']} swings open: it is empty")
            elif t=='bay_looked': said.append(f"bay {e['bay']} stands open and empty")
            elif t=='wm_noop': said.append('nothing more happens')
        out_of_reach=any(e.get('type')=='action_failed' and e.get('reason')=='target out of reach or occluded' for e in events)
        name=(f"{command} #{tid}" if out_of_reach else f"{command} {tid}"+(f":{obj['symbol']}" if obj else '')) if tid else command
        return f"Last interaction: {name} -> {'; '.join(said) or 'nothing happens'}."

    def _extra_entities(self):
        """Policy-view impostors for task fixtures that have no voxels: symbol-painted
        control posts (plaques are short and broad) and working-memory fixtures.
        Presentation only; no collision."""
        out=super()._extra_entities()
        out+=self._wm_entities()
        for obj in self.targets.values():
            if obj['role'].startswith('weight') or obj.get('wm'): continue
            x,y,z=(float(v) for v in obj['pos']); plaque=obj['role'] in ('inspect','inspect_west','inspect_console','inspect_cool')
            h,r=(.8,.2) if plaque else (1.05,.13)
            out.append(dict(pos=(x,y-1+h/2,z),radius=r,height=h,shape='box',
                            color=SYMBOL_COLOURS.get(obj['symbol'],(150,150,150)),semantic=B.SEM_INTERACTIVE))
        return out

    # ---------------- working-memory probes (docs/working-memory-probes.md) ----------------
    def _wm_target(self,m,role,pos,label,probe,fixture,value=None):
        tid=self._target(m,role,pos)
        self.targets[tid].update(symbol=label,wm=probe,fixture=fixture,value=value)
        return tid

    def _wa07_transform(self,items):
        rev=list(reversed(items))
        i,j=self.wm_world['wa07_swap']
        rev[i],rev[j]=rev[j],rev[i]
        s_odd,s_even=int(self.wm_world['wa07_shift_odd']),int(self.wm_world['wa07_shift_even'])
        return tuple(str((int(d)+(s_odd if k%2==0 else s_even))%10) for k,d in enumerate(rev))

    def _setup_working_memory(self):
        """Draw each probe's content from its own generator and build its fixtures.

        Visible labels name a fixture but never carry the cue. The stores room and
        the coupling-bay store are collision geometry; boards, keypad, dial and
        blade tags are non-colliding fixtures like the other control posts."""
        seed,control=self._seed,self.wm_control
        self.wm={}; self.wm_world={}; self.wm_cue=None
        w=self.world
        if self.task=='a':
            p=WorkingMemoryProbe.draw('WM-WA07','A07','reverse',seed,KEYPAD,6,control=control)
            prng=p.rng(seed)
            wa07_swap=tuple(sorted(int(v) for v in prng.choice(6,2,replace=False)))
            s_odd=int(prng.integers(1,5))
            s_even=int(prng.integers(1,5))
            if s_even==s_odd: s_even=(s_odd%4)+1
            self.wm_world.update(wa07_swap=wa07_swap,wa07_shift_odd=s_odd,wa07_shift_even=s_even)
            p.set_expected(self._wa07_transform(p.items))
            self.wm[p.probe]=p; m=self.by_id['A07']
            self.targets[m.targets['interact']]['pos']=np.array(LOCKER,float)
            self._wm_target(m,'inspect',WA07_BOARD,'dispatch board',p.probe,'source')
            self._wm_target(m,'cipher_plate_a',WA07_CIPHER_A,'cipher plate A',p.probe,'cipher_a')
            self._wm_target(m,'cipher_plate_b',WA07_CIPHER_B,'cipher plate B',p.probe,'cipher_b')
            for i,d in enumerate(KEYPAD):
                self._wm_target(m,f'key{d}',KEYPAD_KEYS[i],f'key {d}',p.probe,'key',d)
            if control:
                self._wm_target(m,'inspect_copy',WA07_COPY,'dispatch board copy',p.probe,'copy')
                self._wm_target(m,'cipher_a_copy',WA07_CIPHER_A_COPY,'cipher plate A copy',p.probe,'cipher_a')
                self._wm_target(m,'cipher_b_copy',WA07_CIPHER_B_COPY,'cipher plate B copy',p.probe,'cipher_b')

            q_layout_rng=WorkingMemoryProbe.draw('WM-WA11','A11','remap',seed,PITCHES[:4],3,control=control).rng(seed)
            shift=10 if int(q_layout_rng.integers(2))==0 else -10
            pool=PITCHES[:4] if shift>0 else PITCHES[1:]
            q=WorkingMemoryProbe.draw('WM-WA11','A11','remap',seed,pool,3,control=control)
            self.wm[q.probe]=q; m11=self.by_id['A11']
            orders=[o for o in permutations(range(len(BLADE_COLOURS))) if o!=tuple(range(len(BLADE_COLOURS)))]
            order=orders[int(q_layout_rng.integers(len(orders)))]
            blades=[BLADE_COLOURS[i] for i in order]
            q.set_expected(str(int(q.items[BLADE_COLOURS.index(c)])+shift) for c in blades)
            self._wm_target(m11,'inspect',WB15_BOARD,'weather board',q.probe,'source')
            for k,pos in enumerate(DIAL): self._wm_target(m11,f'pitch{PITCHES[k]}',pos,f'pitch {PITCHES[k]}',q.probe,'dial',PITCHES[k])
            for j,c in enumerate(blades):
                self._wm_target(m11,f'blade{j+1}',self._blade_tag(j),f'blade {j+1} {c} tag',q.probe,'blade',j+1)
            if control: self._wm_target(m11,'inspect_copy',WB15_COPY,'weather board copy',q.probe,'copy')
            self.wm_world.update(blade_colours=blades,pitch_shift=shift,
                                 panels={'WM-WA07':KEYPAD_PANEL,'WM-WA11':DIAL[len(DIAL)//2]})
        else:
            p=WorkingMemoryProbe.draw('WM-WB11','B11','select',seed,range(1,len(BAY_X)+1),3,control=control)
            self.wm[p.probe]=p; m=self.by_id['B11']
            # The couplings and seal kit wait in the bays; the yard office only releases them.
            m.gives=()
            rng=p.rng(seed)
            labels=[BAY_LABELS[int(i)] for i in rng.permutation(np.repeat(np.arange(len(BAY_LABELS)),2))]
            z1=BAY_STORE[3]   # the bay store is a shared facility
            for k,x in enumerate(BAY_X,1):
                self._wm_target(m,f'bay{k}',(x+.5,Y+1,z1+1.05),f'bay {k} {labels[k-1]}',p.probe,'bay',k)
            self._wm_target(m,'inspect',WB11_MANIFEST,'yard manifest',p.probe,'source')
            if control: self._wm_target(m,'inspect_copy',WB11_COPY,'yard manifest copy',p.probe,'copy')
            self.wm_world.update(bays_released=False,bays_open=[],bay_labels=labels)

            q_layout_rng=WorkingMemoryProbe.draw('WM-WB15','B15','remap',seed,PITCHES[:4],3,control=control).rng(seed)
            shift=10 if int(q_layout_rng.integers(2))==0 else -10
            pool=PITCHES[:4] if shift>0 else PITCHES[1:]
            q=WorkingMemoryProbe.draw('WM-WB15','B15','remap',seed,pool,3,control=control)
            self.wm[q.probe]=q; m=self.by_id['B15']
            # Blade numbers carry a colour-tag assignment drawn from the probe's layout
            # stream; never the board's listing order, so remap + arithmetic shift are always needed.
            orders=[o for o in permutations(range(len(BLADE_COLOURS))) if o!=tuple(range(len(BLADE_COLOURS)))]
            order=orders[int(q_layout_rng.integers(len(orders)))]
            blades=[BLADE_COLOURS[i] for i in order]
            q.set_expected(str(int(q.items[BLADE_COLOURS.index(c)])+shift) for c in blades)
            self._wm_target(m,'inspect',WB15_BOARD,'weather board',q.probe,'source')
            for k,pos in enumerate(DIAL): self._wm_target(m,f'pitch{PITCHES[k]}',pos,f'pitch {PITCHES[k]}',q.probe,'dial',PITCHES[k])
            for j,c in enumerate(blades):
                self._wm_target(m,f'blade{j+1}',self._blade_tag(j),f'blade {j+1} {c} tag',q.probe,'blade',j+1)
            if control: self._wm_target(m,'inspect_copy',WB15_COPY,'weather board copy',q.probe,'copy')
            self.wm_world.update(blade_colours=blades,pitch_shift=shift,panels={'WM-WB15':DIAL[len(DIAL)//2]})

    @staticmethod
    def _blade_tag(j,radius=.55):
        angle=np.pi/2+j*2*np.pi/3
        return (ROTOR_HUB[0],ROTOR_HUB[1]+radius*np.sin(angle),ROTOR_HUB[2]+radius*np.cos(angle))

    def wm_cue_text(self,probe):
        p=self.wm[probe]
        if probe=='WM-WA07': return WM_TEXT[probe].format(code=' '.join(p.items))
        if probe=='WM-WB11': return WM_TEXT[probe].format(pump=p.items[0],engine=p.items[1],seal=p.items[2])
        return WM_TEXT[probe].format(**dict(zip(BLADE_COLOURS,p.items)),shift=self.wm_world['pitch_shift'])

    def _wm_ready(self,m):
        p=next((p for p in self.wm.values() if p.milestone==m.id),None)
        return p is None or p.solved

    def _wm_interaction(self,command,obj,m):
        p=self.wm[obj['wm']]; fixture=obj['fixture']; tid=obj['id']
        if command=='inspect':
            if fixture in ('source','copy'):
                source_ready=(self.eligible(m)
                              or (p.probe=='WM-WB15' and self.eligible(self.by_id['B14']))
                              or (p.probe=='WM-WA11' and self.eligible(self.by_id['A10'])))
                if not source_ready: return self._fail('clue not yet available',target=tid)
                self.wm_cue=dict(probe=p.probe,target=tid,since=round(self.elapsed,6),text=self.wm_cue_text(p.probe))
                return [p.read_cue(self.steps,self.elapsed)]
            if fixture in ('cipher_a','cipher_b') and not self.eligible(m):
                return self._fail('clue not yet available',target=tid)
            self.last_text=self._wm_describe(obj)
            return [dict(type='fixture_read',target=tid)]
        if fixture in ('source','copy','cipher_a','cipher_b'): return self._fail('inspect this source instead')
        if fixture=='blade': return [dict(type='wm_noop',target=tid)]
        if command not in ('operate','interact'): return [dict(type='wm_noop',target=tid)]
        if not self.eligible(m): return self._fail('mechanism prerequisites incomplete',target=tid)
        if fixture in ('key','dial'):
            events=p.enter(obj['value'],self.steps,self.elapsed)
            if any(e.get('type')=='wm_attempt' and not e.get('correct') for e in events):
                self.agent.health=max(1.0,self.agent.health-(10.0 if p.probe=='WM-WA07' else 8.0))
                if p.probe=='WM-WA07':
                    rrng=probe_rng(self._seed,f'WM-WA07/retry/{p.attempts}')
                    picks=rrng.choice(len(KEYPAD),size=p.load,replace=False)
                    p.items=tuple(KEYPAD[int(i)] for i in picks)
                    p.set_expected(self._wa07_transform(p.items))
                    if self.wm_cue and self.wm_cue['probe']=='WM-WA07': self.wm_cue=None
                    events.append(dict(type='wm_code_rotated',probe=p.probe,attempt=p.attempts))
                elif p.probe=='WM-WA11':
                    rrng=probe_rng(self._seed,f'WM-WA11/retry/{p.attempts}')
                    shift=10 if int(rrng.integers(2))==0 else -10
                    pool=PITCHES[:4] if shift>0 else PITCHES[1:]
                    picks=rrng.choice(len(pool),size=p.load,replace=False)
                    p.items=tuple(pool[int(i)] for i in picks)
                    blades=self.wm_world['blade_colours']
                    self.wm_world['pitch_shift']=shift
                    p.set_expected(str(int(p.items[BLADE_COLOURS.index(c)])+shift) for c in blades)
                    if self.wm_cue and self.wm_cue['probe']=='WM-WA11': self.wm_cue=None
                    events.append(dict(type='wm_code_rotated',probe=p.probe,attempt=p.attempts))
            return events or [dict(type='wm_noop',target=tid)]
        # A numbered bay: opening it is the selection; a wrong bay is simply empty.
        k=obj['value']; world=self.wm_world
        if not world['bays_released']: return self._fail('bays not released',target=tid)
        if k in world['bays_open']: return [dict(type='bay_looked',bay=k)]
        world['bays_open'].append(k)
        x=BAY_X[k-1]; self.world.fill_box((x,29,BAY_STORE[3]),(x,30,BAY_STORE[3]),B.AIR)
        parts=('pump_coupling','engine_coupling','seal_kit')
        slot=next((i for i,b in enumerate(p.expected) if b==k),None)
        contents=parts[slot] if slot is not None else None
        if slot is None: slot=next((i for i,done in enumerate(p.slot_done) if not done),None)
        events=[dict(type='bay_opened',bay=k,contents=contents)]
        if contents: self.satchel[contents]+=1
        if slot is not None: events+=p.choose(slot,k,self.steps,self.elapsed)
        return events

    def _wm_describe(self,obj):
        f,v=obj['fixture'],obj['value']
        if f=='key': return f'A keypad key marked {v}.'
        if f=='cipher_a':
            i,j=self.wm_world['wa07_swap']
            return f'Cipher plate A: after reversing the 6-digit code, swap positions {i+1} and {j+1} (1-indexed).'
        if f=='cipher_b':
            return (f"Cipher plate B: add +{self.wm_world['wa07_shift_odd']} (mod 10) to odd positions (1,3,5) "
                    f"and +{self.wm_world['wa07_shift_even']} (mod 10) to even positions (2,4,6).")
        if f=='dial': return f'A pitch dial stop marked {v} degrees. The dial sets blade 1, then 2, then 3.'
        if f=='blade': return f"Blade {v} carries a {self.wm_world['blade_colours'][v-1]} tag."
        if f=='bay': return f"Bay {v}, stencilled '{self.wm_world['bay_labels'][v-1]}'."
        return ''

    def _wm_tick(self):
        """The cue clears on leaving reach or after five simulated seconds; a partial
        keypad/dial entry clears when the agent walks away from the panel."""
        cue=self.wm_cue
        if cue is not None:
            if (self.elapsed-cue['since']>=WM_CUE_SECONDS-1e-9
                    or not self._reachable(self.targets[cue['target']]['pos'])):
                self.wm_cue=None
        panels=self.wm_world.get('panels',{})
        for p in self.wm.values():
            panel=panels.get(p.probe)
            if p.buffer and panel is not None and np.linalg.norm(self.agent.pos-np.asarray(panel))>4.5:
                p.clear()

    def working_memory_summary(self):
        """Evaluator-only: per-probe summary (contract section 7)."""
        return wm_summaries(self.wm[k] for k in sorted(self.wm))

    def working_memory_layout(self):
        """Evaluator-only: source and use-site positions, and the drawn content."""
        out={}
        for k,p in sorted(self.wm.items()):
            fixtures=[o for o in self.targets.values() if o.get('wm')==k]
            source=next(o for o in fixtures if o['fixture']=='source')
            use=[o for o in fixtures if o['fixture'] in ('key','bay','dial')]
            centre=np.mean([o['pos'] for o in use],axis=0)
            out[k]=dict(milestone=p.milestone,kind=p.kind,load=p.load,source=plain(source['pos']),
                        use_site=plain(np.round(centre,3)),
                        straight_line_m=round(float(np.linalg.norm(centre-source['pos'])),2),
                        items=list(p.items),expected=list(p.expected),cue=self.wm_cue_text(k),
                        control=p.control)
            if k=='WM-WA07':
                out[k]['wa07_swap']=list(self.wm_world['wa07_swap'])
                out[k]['wa07_shift_odd']=int(self.wm_world['wa07_shift_odd'])
                out[k]['wa07_shift_even']=int(self.wm_world['wa07_shift_even'])
            if k=='WM-WB11': out[k]['bay_labels']=list(self.wm_world['bay_labels'])
            if k in ('WM-WB15','WM-WA11'):
                out[k]['blade_colours']=list(self.wm_world['blade_colours'])
                out[k]['pitch_shift']=int(self.wm_world['pitch_shift'])
        return out

    def _wm_entities(self):
        out=[]
        for obj in self.targets.values():
            if not obj.get('wm'): continue
            x,y,z=(float(v) for v in obj['pos']); f=obj['fixture']
            if f in ('source','copy'):
                name=obj['symbol'].replace(' copy','')
                out.append(dict(pos=(x,y-.15,z),radius=.5,height=.95,shape='box',color=WM_COLOURS[name],semantic=B.SEM_INTERACTIVE))
            elif f in ('cipher_a','cipher_b'):
                out.append(dict(pos=(x,y-.15,z),radius=.28,height=.55,shape='box',color=WM_COLOURS['plate'],semantic=B.SEM_INTERACTIVE))
            elif f=='bay':
                out.append(dict(pos=(x,y+.55,z-.02),radius=.22,height=.16,shape='box',color=WM_COLOURS['plate'],semantic=B.SEM_INTERACTIVE))
            elif f=='blade':
                colour=self.wm_world['blade_colours'][obj['value']-1]
                out.append(dict(pos=(x,y,z),radius=.12,height=.22,shape='box',color=WM_COLOURS[colour],semantic=B.SEM_INTERACTIVE))
        return out

    def _station_banner(self,sid):
        t=self.site_telemetry[sid]
        ch='; '.join(f"c{c['ch']}:{c['crest']}/{c['sector']}/{c['pressure']}p/{c['temp']}t/{c['flow']}f" for c in t['channels'])
        return f"Station {t['name']} telemetry: [{ch}]."

    def clue(self,m,role='inspect'):
        posted=self._sheet_posted(m)
        if m.id=='A01':
            if not posted: return f'Reedbank Post. {SHEET_COLLECTED}'
            _,landmark=CACHE_COURTS[self.cache_court]
            return (f"{self._station_banner('A01')} "
                    f"Dispatch v1 (pass_dispatch): report pass reopening to the {DISTRICTS[self.district_v1]} beacon. "
                    f"Ranger cache: {landmark}. "
                    f"Intake bulletin v1 (intake_regime): active water regime is {REGIMES[self.regime_v1]}. "
                    f"Weather contingency (rain_protocol): if rain is active during intake calibration, advance the ledger band by +1 (3->1). "
                    f"Each station's dispatch sheet is taken down once its work is done.")
        if m.id=='A06':
            if role=='inspect_west':
                if not posted: return f'West Archive Court. {SHEET_COLLECTED}'
                q=self.a08_telemetry_query
                ts0=self.family_symbols['thermal'][self.mk2_th_swap[0]]
                ts1=self.family_symbols['thermal'][self.mk2_th_swap[1]]
                fs0=self.family_symbols['flow'][self.mk2_flow_swap[0]]
                fs1=self.family_symbols['flow'][self.mk2_flow_swap[1]]
                lroles=', '.join(ROLE_LABELS[spec] for spec in self.a08_lock_specs)
                return (f"{self._station_banner('A06_west')} "
                        f"Dispatch v2 (pass_dispatch, supersedes v1): {DISTRICTS[self.district_v2]}. "
                        f"Intake v2 (intake_regime, supersedes v1): {REGIMES[self.regime_v2]}. "
                        f"Metallurgy v3 (wet_corrosion, supersedes v2): clears {self.corroding_v2}; {self.corroding_material} corrodes in wet spray. "
                        f"Basins: 1->{self.basin_map[0]+1}, 2->{self.basin_map[1]+1}, 3->{self.basin_map[2]+1}. "
                        f"MkII swaps: thermal {ts0}/{ts1}; flow {fs0}/{fs1}. "
                        f"Cache lock (4 symbols): MkI {lroles}, then the crest with {q[2]} summed {q[1]} "
                        f"across sector {q[4]} channels of all 7 station sheets. Depot (108, 60).")
            ledger='; '.join(f'{REGIMES[i]}->m{self.regime_marks[i]+1}/b{self.regime_bands[i]+1}' for i in range(3))
            bs0=self.family_symbols['balance'][self.mk2_bal_swap[0]]
            bs1=self.family_symbols['balance'][self.mk2_bal_swap[1]]
            press='pressurized' if m.state['pressurized'] else 'ambient'
            if not posted:
                return (f"Flow workshop. Line pressure: {press}. Target outlet(s): {[k+1 for k in m.state['expected']]}. "
                        f"{SHEET_COLLECTED}")
            return (f"{self._station_banner('A06_east')} "
                    f"Flow workshop. Line pressure: {press}. Target outlet(s): {[k+1 for k in m.state['expected']]}. "
                    f"Calibration ledger: {ledger}. "
                    f"Metallurgy v2 (wet_corrosion, supersedes v1): clears {self.corroding_v1}; flags {self.corroding_v2} in wet spray. "
                    f"MkII counterweight swap: {bs0}/{bs1}. Inspect West Archive (24, 96).")
        if m.id=='A10' and role=='inspect_cool':
            cs=m.state['cool']
            return (f"Mark II cooling manifold (line pressure: pressurized): route target basin(s) "
                    f"{[b+1 for b in cs['requested_basins']]}, equalize, open inlet until plume <= 45 C. "
                    f"Temperature: {cs['temperature']:.1f} C.")
        if m.id=='A11':
            r0=ROLE_LABELS[self.a11_interlock_specs[0]]
            r1=ROLE_LABELS[self.a11_interlock_specs[1]]
            q0=self.a11_telemetry_queries[0]
            q1=self.a11_telemetry_queries[1]
            stations='/'.join(STATION_NAMES[sid].split()[0] for sid in STATION_IDS)
            return (f"Intake startup interlock (4 symbols, in order): "
                    f"[1] Mark I {r0}, [2] Mark II {r1}, "
                    f"[3] crest with {q0[2]} summed {q0[1]} across sector {q0[4]} channels of all 7 stations ({stations}), "
                    f"[4] crest with {q1[2]} summed {q1[1]} across sector {q1[4]} channels of those 7 stations.")
        if m.id=='B01': return f'Protect {REFUGES[self.refuge]} refuge (signal its beacon once the pass drains). Authorized empty overflow basin: {self.authorized+1}.'
        if m.id=='B08':
            return (f'Reserve depot: stone arch at the eastern causeway. Normal approach crosses the wooden bridge. '
                    f'Shutter needs all three stations. '
                    f'Metallurgy advisory: {self.corroding_material} slabs corrode in storm spray and trip heavy lifts.')
        if m.id=='B12': return f'Basin survey: outlet 1 -> basin {self.basin_map[0]+1}, outlet 2 -> basin {self.basin_map[1]+1}, outlet 3 -> basin {self.basin_map[2]+1}. Furnace launch is safe only at 45 C or below.'
        if m.id=='B19':
            return (f'Storm report v2: wooden causeway bridge is closed; use the north stone detour to the reserve depot. '
                    f'Basin {self.authorized+1} is flooded; split final floodworks discharge across basins {[b+1 for b in self.authorized_v2_pair]}. '
                    f'Final gallery master interlock: counterweight heavy-trim, thermal soot-purge, manifold equalizer, '
                    f'then the emblem of the FIRST regional station brought online.')
        if m.kind=='balance':
            self._valid_load(m)
            if m.state['scale_online']:
                if self.task=='a' and m.state.get('plate_count',0)==1:
                    scale='Scale: load below 2-slab minimum.'
                else:
                    scale=f'Scale: {m.state["load"]:g} kg.'
            else:
                scale='Scale: offline.'
            prefix='Counterweight workshop. ' if m.id in TRAINING_SITES else ''
            if self.task=='a' and m.id in PRACTICE_SITES: prefix=f'Mark II practice bench ({PRACTICE_NOTE}). '
            mark='Mark II' if m.state.get('mark',1)==2 else 'Mark I'
            housing='seized' if m.state['seized'] else 'free'
            spray=(', storm spray' if self.task=='b' else ', wet spray') if m.state['wet'] else ''
            station=self.task=='a' and m.id in self.site_telemetry
            banner=(self._station_banner(m.id)+' ') if (station and posted) else ''
            extra=''
            if station and not posted:
                extra=' '+SHEET_COLLECTED
            elif m.id=='A02':
                extra=f' Metallurgy bulletin v1 (wet_corrosion): provisional advisory flags {self.corroding_v1} slabs under wet spray.'
            elif m.id=='A04':
                by_mass={mass:mat for mat,mass in self.slab_masses.items()}
                extra=f' Foundry note (foundry_alloys): {by_mass[190]} + {by_mass[140]} equals {by_mass[240]} + {by_mass[90]} kg.'
            return f'{banner}{prefix}{mark} housing. Load target: {m.state["target_mass"]} kg. Housing: {housing}{spray}. {scale}{extra}'
        if m.kind=='thermal':
            prefix='Thermal workshop (moisture and soot affect draft). ' if m.id in TRAINING_SITES else ''
            if self.task=='a' and m.id in TRAINING_SITES:
                prefix='Thermal workshop (moisture and soot affect draft; a lit plume breathes in a steady beat). '
            if self.task=='a' and m.id in PRACTICE_SITES: prefix=f'Mark II practice shaft ({PRACTICE_NOTE}). '
            mark='Mark II' if m.state.get('mark',1)==2 else 'Mark I'
            station=self.task=='a' and m.id in self.site_telemetry
            banner=(self._station_banner(m.id)+' ') if (station and posted) else ''
            extra=''
            if station and not posted:
                extra=' '+SHEET_COLLECTED
            elif m.id=='A03':
                extra=''   # v10: the Mark II counterweight order is learned at the A04 bench, not posted here
            elif m.id=='A05':
                extra=' Salvage kit is stowed on the upper Highflue gallery.'
            elif m.id=='A10' and not m.state['safe']:
                extra=f" Cool intake bypass manifold at (108, 96) to <= 45 C (now {m.state['cool']['temperature']:.1f} C)."
            return f'{banner}{prefix}{mark} shaft. Flue condition: {m.state["flue_mode"]}, {m.state["soot"]}. Plume launch safe: {m.state["safe"]}.{extra}'
        if m.kind in ('flow','cool','prepare'):
            press='pressurized' if m.state['pressurized'] else 'ambient'
            if m.kind=='prepare':
                return f'Final manifold (line pressure: {press}): configure the storm-revised discharge basins, equalize, and leave the inlet closed for the gallery launch.'
            prefix='Flow workshop. ' if m.id in TRAINING_SITES else ''
            if m.state.get('use_basins'):
                return f'Line pressure: {press}. Target basin(s): {[b+1 for b in m.state["requested_basins"]]}. Temperature: {m.state["temperature"]:.1f} C.'
            return f'{prefix}Line pressure: {press}. Target outlet(s): {[k+1 for k in m.state["expected"]]}.'
        return m.title

    def _valid_load(self,m):
        s=m.state; x,z=m.site
        bodies=[b for b in self.bodies.bodies.values() if not b.held and abs(b.pos[1]-b.half[1]-Y)<.06
                and x+2.4<b.pos[0]<x+4.7 and z+.5<b.pos[2]<z+4.7 and b.resting]
        s['plate_count']=len(bodies)
        s['load']=sum(float(b.data.get('mass',b.spec.mass)) for b in bodies)
        s['corroded']=bool(s.get('wet') and any(b.data.get('material')==self.corroding_material for b in bodies))
        return (s['target_mass']-1<=s['load']<=s['target_mass']+1) and not s['corroded']

    def _task_outcome(self,events):
        if self._plume_smothered:
            m=self.by_id[self._plume_smothered]; self._plume_smothered=None
            self.plume_note=self._plume_line(m,'smothered'); self.plume_ride=''
            events.extend(self._thermal_fault(m,'smothered'))
        reward=0.; kinds={e['type'] for e in events}; dt=self.cfg.frame_skip*self.cfg.sim_cfg.dt
        for m in self.milestones:
            s=m.state; x,z=m.site
            if m.kind=='balance':
                valid=self._valid_load(m)
                if s['released'] and not valid:
                    s['released']=False; s['stable']=0
                    events.append(dict(type='brake_trip',milestone=m.id,reason='support lost'))
                    self.last_feedback+=f" Lift {m.id}: the brake tripped; the support plate now reads {s['load']:g} kg."
                if s['released']:
                    s['stable']+=dt
                    if s['stable']>=2 and not s['done']:
                        s['done']=True
                        self.world.fill_box((x+6,29,z-2),(x+6,32,z+2),B.AIR)
                        if m.id in ('A02','B02'):
                            self.world.fill_box((x+7,29,z-2),(x+10,29,z+2),B.AIR)
                            self.world.fill_box((x+7,32,z-2),(x+10,32,z+2),B.BRICK)
                            s['lift_level']=3
                        events.append(dict(type='counterweight_open',milestone=m.id))
                        self.last_feedback+=f' Lift {m.id}: the counterweight holds and the gate opens.'
            if m.kind=='thermal':
                if m.id=='B18': s['safe']=self.by_id['B17'].state['temperature']<=45
                if m.id=='A10':
                    cs=s['cool']
                    cvalid=(cs['inlet'] and cs['equalized'] and not cs.get('faulted',False)
                            and cs.get('relieved',False)==cs.get('pressurized',False)
                            and cs['outlets']==cs['expected_mask'])
                    cs['stable']=cs['stable']+dt if cvalid else 0.
                    if cvalid: cs['temperature']=max(35.,cs['temperature']-8*dt)
                    s['safe']=cs['temperature']<=45.0
                if 'updraft' in kinds and x-2<self.agent.pos[0]<x+10 and abs(self.agent.pos[2]-(z+.5))<4:
                    s['updraft_seen']=True
                if self.agent.gliding and x-2<self.agent.pos[0]<x+10 and abs(self.agent.pos[2]-(z+.5))<4:
                    s['launch_seen']=True
                target=np.asarray(s['landing'])
                if (s['updraft_seen'] and self.agent.on_ground and self.agent.pos[1]>Y+3.8
                    and np.linalg.norm((self.agent.pos-target)[[0,2]])<3):
                    if not s['landed']: events.append(dict(type='thermal_landed',milestone=m.id)); self.plume_note=''
                    s['landed']=True
                if s['landed'] and s['installed']: s['elapsed']+=dt
            if m.kind in ('flow','cool','prepare'):
                valid=(s['inlet'] and s['equalized'] and not s.get('faulted',False)
                       and s.get('relieved',False)==s.get('pressurized',False)
                       and s['outlets']==s['expected_mask'])
                s['stable']=s['stable']+dt if valid else 0.
                if m.kind=='cool' and valid: s['temperature']=max(35.,s['temperature']-8*dt)
            if m.kind=='cook' and self.eligible(m):
                for e in events:
                    if e['type']=='cook': s['cooked'].extend(k for k in e['effects'] if k in ('cold_resist','heat_resist'))
                s['done']={'cold_resist','heat_resist'}<=set(s['cooked']) and self.world.get(x-2,29,z+2)==B.CAMPFIRE_LIT
            if (m.kind=='calibrate' and s.get('engaged') and self._wm_ready(m) and s['selected']==self.calibration
                    and s['band']==self._expected_band() and s['key_buf']==s['expected_key']):
                s['elapsed']+=dt
            if m.kind=='station' and s['installed'] and self._wm_ready(m): s['elapsed']+=dt
        if self.drained:
            x,_,z=self.agent.pos
            if abs(x-24.5)<2:
                if 48<z<53: self.road_seen.add('south')
                if 37<z<42 and 'south' in self.road_seen: self.road_seen.add('north')
        completed_ids={r['id'] for r in self.completed}
        for m in self.milestones:
            if m.id in completed_ids or not self.eligible(m): continue
            s=m.state
            ok={'clue':s['observed'],'balance':s['done'] and (not m.consumes or s['installed']),
                'thermal':s.get('landed',False) and (not m.consumes or (s['installed'] and s['elapsed']>=5)),
                'flow':s.get('stable',0)>=5 and (not m.consumes or s['installed']) and (m.id!='A06' or (s.get('observed_east',False) and s.get('observed_west',False))),
                'cool':s.get('temperature',90)<=45,
                'prepare':(s.get('outlets')==s.get('expected_mask') and s.get('equalized',False)
                           and not s.get('faulted',False) and s.get('relieved',False)==s.get('pressurized',False)
                           and not s.get('inlet',False)),
                'calibrate':s['elapsed']>=5,'station':s['elapsed']>=5,
                'cook':s['done'],'exchange':s['done'],'report':s['done']}[m.kind]
            ok=ok and self._wm_ready(m)
            if m.id=='B23':
                flow=self.by_id['B22'].state
                ok=ok and flow['stable']>=5 and {'B15','B16','B18','B21','B22'}<=completed_ids
            if ok:
                if m.kind!='exchange':
                    for item in m.gives: self.satchel[item]+=1
                self.completed.append(dict(id=m.id,step=self.steps,seconds=round(self.elapsed,6)))
                completed_ids.add(m.id); reward+=1
                events.append(dict(type='milestone_complete',milestone=m.id,title=m.title))
                if m.id=='A10':
                    # Extinguish the A10 hearth after reaching the intake deck so returning from below requires re-establishing the shaft.
                    s['vent']=s['purged']=s['damper']=s['heat']=False; s['seq']=[]
                    ax,az=m.site; self.world.set_block(ax+2,29,az+4,B.CAMPFIRE)
                if m.id in ('B15','B16','B18'):
                    self.online.add(m.id)
                    if m.id not in self.online_order: self.online_order.append(m.id)
                    emblem=self.station_emblems[m.id]
                    events.append(dict(type='station_online',milestone=m.id,emblem=emblem))
                    self.last_feedback+=f' {m.title} online (station emblem: {emblem}).'
                if m.id in ('A11','B23'):
                    self.world.fill_box(*FLOOD,B.MUD)
                    self.drained=True; events.append(dict(type='road_drained'))
        if self.task=='b' and self.online=={'B15','B16','B18'} and not self.storm:
            self.storm=True; self.world.fill_box((127,28,95),(131,28,97),B.AIR)
            self.elements.climate.weather='storm'
            events.append(dict(type='bridge_closed',version=2))
        if self.task=='a' and 'A09' in completed_ids: self.elements.climate.weather='rain'
        self._wm_tick()
        self.success=(len(self.completed)==len(self.milestones) and self.drained
                      and self.agent.alive and self.system_operational())
        return self.success,reward+(10 if self.success else 0)

    def system_operational(self):
        """Final success requires working equipment, not just historical flags."""
        if self.task=='a':
            s=self.by_id['A11'].state
            a10_cool=self.by_id['A10'].state['cool']
            return (s['installed'] and s.get('engaged',False) and self._wm_ready(self.by_id['A11'])
                    and a10_cool['temperature']<=45.0
                    and s['selected']==self.calibration
                    and s['band']==self._expected_band() and s['key_buf']==s['expected_key'] and s['elapsed']>=5)
        wind,pump,engine,lock,flow,final_th=(self.by_id[k].state for k in ('B15','B16','B18','B21','B22','B23'))
        valid_flow=lambda s: (s['inlet'] and s['equalized'] and not s.get('faulted',False)
                              and s.get('relieved',False)==s.get('pressurized',False)
                              and s['outlets']==s['expected_mask'] and s['stable']>=5)
        return (wind['installed'] and wind['elapsed']>=5 and pump['installed'] and valid_flow(pump)
                and engine['installed'] and engine['landed'] and engine['elapsed']>=5
                and lock['installed'] and lock['pinned'] and lock['released'] and lock['stable']>=2
                and final_th.get('master_unlocked',False) and valid_flow(flow))

    def _observation(self):
        obs=super()._observation()
        if self.current:
            visible=[f'{tid}:{obj["symbol"]}' for tid,obj in self.targets.items() if self._reachable(obj['pos'])]
            parts=(self.current.title,f'Weather: {self.elements.climate.weather}',
                   'Nearby controls '+', '.join(visible),self.last_feedback.strip(),self.plume_note,self._plume_cue(),
                   self.last_text,self.wm_cue['text'] if self.wm_cue else '','Repair satchel: '+str(dict(self.satchel)))
            obs['text']=' '.join(p.strip().rstrip('.')+'.' for p in parts if p.strip())[:1024]
        return obs

    def _info(self,events):
        out=super()._info(events)
        out.update(success=self.success,milestones=deepcopy(self.completed),task_progress=len(self.completed)/len(self.milestones),
                   working_memory=self.working_memory_summary(),
                   memory_diagnostics=dict(
                       spatial=dict(first_cache_correct=self.first_cache_correct,wrong_caches=self.spatial_errors),
                       episodic=dict(online_order=list(self.online_order),stale_signal_errors=self.stale_signal_errors),
                       procedural=dict(transfer_trips=self.procedural_trips),
                   ))   # evaluator-only
        return out

    def _release_for_recovery(self):
        events=super()._release_for_recovery()
        if self.held is not None:
            bid=self.held; self.bodies.get(bid).held=False; self.held=None
            events.append(dict(type='magnetic_drop',body=bid,reason='recovery'))
        return events

    def state_digest(self):
        data=dict(task=self.task,seed=self._seed,steps=self.steps,elapsed=self.elapsed,
            agent=vars(self.agent).copy(),milestones=[m.state for m in self.milestones],
            completed=self.completed,satchel=dict(self.satchel),exposed=self.exposed,
            bodies={k:vars(b) for k,b in self.bodies.bodies.items()},held=self.held,
            terrain=hashlib.sha256(self.world.vox.tobytes()).hexdigest(),
            rng=self.np_random.bit_generator.state,weather=vars(self.elements.climate),
            npcs=[vars(n) for n in self.npcs.npcs if n.alive],online=self.online,online_order=self.online_order,
            drained=self.drained,road=self.road_seen,
            spatial_errors=self.spatial_errors,first_cache_correct=self.first_cache_correct,
            stale_signal_errors=self.stale_signal_errors,procedural_trips=self.procedural_trips,
            riding=self.riding.state(),orchard=self.orchard.state(),plants=self.gameplay.plants,
            wm={k:p.state() for k,p in sorted(self.wm.items())},wm_world=self.wm_world,wm_cue=self.wm_cue,
            wm_control=self.wm_control)
        data['agent']['inventory']=self.agent.inventory.to_dict()
        data['agent']['effects']=[vars(e) for e in self.agent.effects]
        recovery=self.recovery_state()
        if recovery is not None: data['recovery']=recovery   # absent unless used: old digests unchanged
        if self.cache_sealed_until: data['cache_sealed_until']=self.cache_sealed_until
        if self.plume_beat: data['plume']=dict(beat=self.plume_beat,canopy=self.canopy,ride=self.plume_ride)
        return hashlib.sha256(json.dumps(plain(data),sort_keys=True,default=str).encode()).hexdigest()

    def _flow_states(self):
        out={m.site:m.state for m in self.milestones if m.kind in ('flow','cool','prepare')}
        if self.task=='a' and 'A10' in self.by_id:
            out[(108,96)]=self.by_id['A10'].state['cool']
        return out

    def presentation_meshes(self,batch):
        """Actual control, cable, gauge and flow state, exported into Cycles."""
        from ..render import redpine_assets as WA
        from ..render.fixtures import control_post, signal_inlay
        super().presentation_meshes(batch)
        for m in self.milestones:
            x,z=m.site; s=m.state
            if m.kind=='thermal':
                lit=bool(s.get('heat')) and (not self.plume_beat or self._plume_surging(self._plume_ticks(m)))
                WA.thermal_updraft(batch,x+3.0,Y,z+0.5,self.elapsed,safe=bool(s.get('safe',True)),active=lit)
        drawn_posts = set()
        for obj in self.targets.values():
            if obj['role'].startswith('weight') or obj.get('wm'): continue
            m=self.by_id[obj['milestone']]; pos=obj['pos']; role=obj['role']
            color=(.19,.49,.53)
            if m.kind == 'report':
                signal_inlay(batch, pos, color)
                continue
            valve=False
            if m.kind in ('flow','cool','prepare') and (role in ('inlet','equalize') or role.startswith('outlet')):
                on=(m.state['inlet'] if role=='inlet' else
                    m.state['equalized'] if role=='equalize' else m.state['outlets'][int(role[-1])])
                color=(.2,.67,.38) if on else (.65,.27,.16)
                valve=True
            elif m.id=='A10' and role.startswith('cool_'):
                cs=m.state['cool']; fr=role[5:]
                on=(cs['inlet'] if fr=='inlet' else
                    cs['equalized'] if fr=='equalize' else cs['outlets'][int(fr[-1])])
                color=(.2,.67,.38) if on else (.65,.27,.16)
                valve=True
            # Several milestones can reuse the same physical console.
            key = (tuple(pos), color, valve)
            if key in drawn_posts:
                continue
            drawn_posts.add(key)
            # Tone is keyed to the post's fixed position, not to any generator.
            control_post(batch,pos,color,wheel=valve,tone=.9+.2*((int(pos[0])*31+int(pos[2])*17)%7)/6)

    def presentation_lights(self):
        lights=super().presentation_lights()
        for m in self.milestones:
            if m.kind=='thermal' and m.state.get('heat'):
                x,z=m.site
                lights.append(dict(pos=[x+2.5,Y+1.2,z+4.5],color=[1.,.55,.22],power=500.,radius=.3))
        return lights

    def presentation_camera(self):
        # Low three-quarter chase view; faces the milestone site when it is near,
        # so the objective sits behind the traveler. Presentation only.
        m=self.by_id.get(getattr(self,'reference_view_id','')) or self.current
        feet=self.agent.pos.astype(float)
        heading=np.array((np.cos(self.agent.yaw),0.,np.sin(self.agent.yaw)))
        if m:
            toward=np.array((m.site[0]+2,Y,m.site[1]))-feet; toward[1]=0
            if 2<np.linalg.norm(toward)<16: heading=toward
        obstacles=entity_boxes(self._extra_entities())+creature_boxes(self.npcs.render_list(feet,radius=16.),feet)
        return chase_camera(self.world,feet,heading,obstacles=obstacles)

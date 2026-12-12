"""The guest dessert's whole assisted-skill interface: kitchen and navigation together
(spec, Phase 6).

    GuestChefFull   = GuestNav (doors, cards, serving)  over GuestChef (the kitchen)
    GuestTargetsFull = NavTargetsMixin (rooms, doors, seats) over GuestTargets
    GuestSkillsFull = GuestNavSkills over GuestSkills

The classes are named here, not built on the fly by the mixins' hooks, so that the
method resolution order is fixed and readable:

    GuestChefFull: GuestNav, GuestChef, FullChef, Chef
    GuestSkillsFull: GuestNavSkills, GuestSkills, Skills

Where the two halves define the same method:
- `appliance_footprints`: both drop the parked coffee machine and paper towel; GuestNav's
  runs first and calls GuestChef's, which filters again (same result).
- `do_take`: GuestNavSkills takes name cards and *loose* tart pans (on a worktop, the stove top
  or a placemat) into the hand and keeps holding them (for serving); everything else, a tart
  pan in a drawer, the oven or the fridge included, goes on to GuestSkills.
- `do_put`: a seat as destination is GuestNavSkills'; a held pan put anywhere else is first set
  down on its counter spot and then handed to GuestSkills.
- `do_goto`: doors, seats and anything in another room are GuestNavSkills'; kitchen targets go
  to GuestSkills (the lemon tart's goto) after the base is back on the kitchen lane.
- The driver is the kitchen's (an EnvView of the environment) with the navigation layer's
  per-step monitors and trace added (`GuestDriverFull`).

Like the two halves, the controllers read privileged poses; what reaches a model is the
neutral feedback of the skills.
"""
from __future__ import annotations

from owb.bench.baselines.guest_dessert_skills import GuestSkills, GuestTargets
from owb.bench.tasks import GUEST_DESSERT_NATIVE_BUDGET
from owb.scripts.guest_dessert_full import GuestChef, GuestDriver as KitchenDriver
from owb.scripts.guest_dessert_nav import NAV_ITEM_NAMES, GuestNav, GuestNavSkills, NavTargetsMixin

# Budgets of the skills interface (assisted_skills): 2x the verified skill oracle, per count, as the
# lemon tart's (lemon_tart_skills.BUDGET). One seed is verified: seed 1, 295 skill rows (skills 0-278
# with retries), 52,789 primitives of 4 control steps, 211,156 control steps
# (assets/evaluation/guest-dessert-v1/skill-oracle-seed-1). The primitives are the native budget.
BUDGET = dict(calls=590, primitives=GUEST_DESSERT_NATIVE_BUDGET, control_steps=422312,
              # a safety cap, not the budget: 422,312 control steps at about 71 ms each (the seed-1
              # replay check ran 211,156 in 4 h 9 min) plus 590 calls at 22 s is about 43,000 s;
              # 14 h leaves about 15% over that, so the counts, not the clock, end a run
              wall_seconds=50400,
              source="2x the verified skill oracle (seed 1: 295 skills, 52,789 primitives, 211,156 control "
                     "steps), assets/evaluation/guest-dessert-v1/skill-oracle-seed-1")


class GuestDriverFull(KitchenDriver):
    """The kitchen's driver (EnvView) plus the navigation layer's monitors and trace."""

    def __init__(self, env, recorder=None, verbose=True):
        self.monitors = []
        self.said = []
        super().__init__(env, recorder, verbose)

    def say(self, *args):
        log = getattr(self, "said", None)
        if log is not None:
            log.append(f"[{self.steps}] " + " ".join(str(a) for a in args))
            del log[:-200]
        super().say(*args)

    def step(self, base=(0.0, 0.0, 0.0), torso=None):
        info = super().step(base, torso)
        for monitor in self.monitors:
            monitor(self)
        return info


class GuestChefFull(GuestNav, GuestChef):
    """Doors, name cards and serving over the guest kitchen."""


class GuestTargetsFull(NavTargetsMixin, GuestTargets):
    """Rooms, doors and seats over the guest kitchen's targets. Kitchen items keep GuestTargets'
    points (a piece used up and parked under the floor has none)."""

    def point(self, key):
        cls, name = key
        if cls == "item" and name not in NAV_ITEM_NAMES:
            return GuestTargets.point(self, key)
        p = super().point(key)
        if p is not None and cls == "item" and p[2] < -1.0:
            return None
        return p


class GuestSkillsFull(GuestNavSkills, GuestSkills):
    """Every guest-dessert skill: the lemon tart's 17, `pass(door)`, and the guest
    extensions (spec, Assisted skills)."""

    def make_driver(self, env, verbose=False):
        return GuestDriverFull(env, None, verbose=verbose)

    def make_chef(self, driver, chef_class=None):
        return GuestSkills.make_chef(self, driver, chef_class=chef_class or GuestChefFull)

    def make_targets(self):
        return GuestTargetsFull(self.env, self.chef)

    # ---- where the two halves did not meet ----
    def do_take(self, action):
        """GuestNavSkills.do_take accepts only items and halves: a punnet (a fixture) goes
        straight to the kitchen's take. A saucepan standing on the stove comes off it to the
        counter (the lemon tart's "take ... off the stove"; GuestSkills calls a saucepan on the
        stove "already out")."""
        from owb.tasks import guest_dessert_prep as gprep

        key = self.targets.by_id.get(action["target"])
        if key is not None and key[0] == "fixture":
            if self.chef.nav_holding() is not None:
                raise self._refused("the hand is full")
            return GuestSkills.do_take(self, action)
        if key is not None and key[0] == "item" and key[1] in gprep.SAUCEPANS and self.chef.nav_holding() is None:
            self._target(action["target"], "item")
            if key[1] in self.raw_env._sense_flow()["on_stove"]:
                self.chef.saucepan_to_counter(key[1], roomy=getattr(self.chef, "POT_ROOM", None))
                return
        if (key is not None and key[0] == "item" and key[1] in gprep.SAUCEPANS + gprep.TART_PANS
                and self.chef.nav_holding() is None and self._where(key[1]) == "fridge"):
            # (GuestSkills.do_take sends anything in the fridge to the lemon tart's fridge_take,
            # which knows the butter, the egg and the lemon only)
            self._target(action["target"], "item")
            if not self._is_open(("fixture", "fridge")):
                raise self._refused("it is shut away")
            if key[1] in gprep.SAUCEPANS:
                self.chef.saucepan_from_fridge(key[1])
            else:
                self.chef.tart_pan_from_fridge(key[1])
            return
        return super().do_take(action)

    def do_add(self, action):
        """A lemon half also goes back into the fridge (the lemon tart's add(half, fridge));
        GuestSkills.do_add takes only the bowl and the saucepans."""
        from owb.tasks import guest_dessert_prep as gprep

        dest = self._target(action["destination"], "item", "fixture")
        if dest != ("fixture", "fridge"):
            return super().do_add(action)
        key = self._target(action["target"], "half")
        name, which = key[1].split(":")
        if not self.env.prep.state()["cut"].get(name):
            raise self._refused("not in view from here")
        if not self._is_open(dest):
            raise self._refused("it is closed")
        if gprep.kind_of(name) != "lemon":
            raise self._refused("it does not belong in there")
        self.chef.half_to(name, int(which), "fridge")

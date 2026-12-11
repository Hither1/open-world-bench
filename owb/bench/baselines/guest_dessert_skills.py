"""Assisted-skill action interface for the guest dessert's kitchen (spec, Phase 5).

The lemon tart's skills (`lemon_tart_skills.Skills`), generalised from one of each
to the guest dessert's indexed objects: four saucepans, four tart pans, four
butters, three lemons, nine strawberries and 21 blueberries (two punnets in the
fridge drawer). The skills run `owb.scripts.guest_dessert_full.GuestChef`, which
reads privileged poses, so runs with this interface are `information_condition:
assisted_skills`.

What the feedback gives away: nothing the lemon tart's does not. Targets are
listed by kind only ("saucepan", "tart pan", "strawberry", "strawberry punnet");
which saucepan is which, the guests' orders, the door mapping and the knob order
never appear in a message. A refusal says why in a category ("take it out first",
"that does not need cutting"); a failure says "the attempt did not work".

Extending it. The constructor builds the driver, chef and targets through
`make_driver`, `make_chef` and `make_targets`, and takes and passes on keyword
arguments, so that a mixin can add skills or swap the chef:

    class GuestSkillsFull(GuestNavSkills, GuestSkills):
        pass

with `GuestNavSkills.__init__(self, env, **kw)` calling `super().__init__(env, **kw)`,
and `GuestNavSkills.make_chef` returning a chef class that mixes its navigation
into GuestChef (`super().make_chef(driver, chef_class=...)`).
"""
from __future__ import annotations

import numpy as np

from .lemon_tart_skills import Refused, Skills, Targets, _failed, doors_disabled, homes_overridden

GUEST_KINDS = {
    "flour": "flour bag", "sugar": "sugar bag", "egg": "egg cup", "bowl": "bowl", "whisk": "whisk",
    "knife": "knife", "recipe_card": "recipe card",
}
FIXTURES = ("fridge", "fridge_drawer", "strawberry_punnet", "blueberry_punnet", "dishwasher", "oven_door",
            "oven_button", "oven_rack", "stove")
CUT_KINDS = ("butter", "lemon", "strawberry")


def _gprep():
    from owb.tasks import guest_dessert_prep as gprep
    return gprep


def item_names():
    """Every item a skill can name, in a fixed order (the target IDs do not depend on the episode)."""
    g = _gprep()
    return (list(GUEST_KINDS) + list(g.SAUCEPANS) + list(g.TART_PANS) + list(g.BUTTERS) + list(g.LEMONS)
            + list(g.STRAWBERRIES) + list(g.BLUEBERRIES) + list(g.NAME_CARDS))


def item_kind(name):
    """What the model is told an item is: its kind, never its index."""
    if name in GUEST_KINDS:
        return GUEST_KINDS[name]
    g = _gprep()
    if name.startswith("name_card"):
        return "name card"
    for base, label in (("saucepan", "saucepan"), ("tart_pan", "tart pan")):
        if name == base or name.startswith(base + "_"):
            return label
    return g.kind_of(name)


class GuestTargets(Targets):
    """Stable opaque IDs for the guest kitchen's items, halves and fixtures; visibility as in
    the lemon tart (range and a clear camera ray)."""

    def __init__(self, env, chef):
        self.env, self.chef = env, chef
        g = _gprep()
        keys = [("item", n) for n in item_names()]
        keys += [("half", f"{n}:{i}") for n in g.CUT_PIECES for i in (0, 1)]
        keys += [("fixture", f) for f in FIXTURES]
        keys += [("knob", k) for k in chef.KNOB_JOINT]
        keys += [("drawer", d.name) for d in env.drawers]
        keys += [("cabinet", c.name) for c in env.cabinets]
        self.by_id = {i + 1: key for i, key in enumerate(keys)}
        self.ids = {key: i for i, key in self.by_id.items()}
        xs = sorted(chef.KNOB_JOINT, key=lambda k: chef.d.geom_pos(chef.KNOB_GEOM[k])[0])
        self.knob_label = {k: f"oven knob ({p})" for k, p in zip(xs, ("left", "middle", "right"))}

    def kind(self, key):
        cls, name = key
        if cls == "item":
            return item_kind(name)
        if cls == "half":
            return f"{item_kind(name.split(':')[0])} half"
        if cls == "fixture" and name in ("strawberry_punnet", "blueberry_punnet", "fridge_drawer"):
            return name.replace("_", " ")
        return super().kind(key)

    def point(self, key):
        cls, name = key
        chef, d = self.chef, self.chef.d
        if cls == "item":
            p = d.obj_pos(name)
            return None if p[2] < -1.0 else p  # parked under the floor (used up)
        if cls == "half":
            piece, which = name.split(":")
            if not self.env.prep.cut.get(piece):
                return None
            return np.asarray(chef.half_centre(piece, int(which))[0], float)
        if cls == "fixture" and name == "fridge_drawer":
            return np.asarray(chef.fdrawer_handle()[0], float)
        if cls == "fixture" and name.endswith("_punnet"):
            kind = name.split("_")[0]
            g = _gprep()
            names = g.STRAWBERRIES if kind == "strawberry" else g.BLUEBERRIES
            inside = [n for n in names if chef.in_fridge_drawer(n)]
            if chef.fdrawer_out() < 0.30 or not inside:
                return None  # in the shut drawer, or empty
            return np.mean([d.obj_pos(n) for n in inside], axis=0)
        if cls == "fixture" and name == "stove":
            x = np.mean([xy[0] for xy in chef.STOVE_ROW])
            return np.array([x, chef.STOVE_ROW[0][1], 0.92])
        return super().point(key)


DW_DOOR_STOP = 0.01  # rad: the dishwasher door this near its stop stays shut


class GuestSkills(Skills):
    """Runs one skill with GuestChef. Every native action goes through env.step."""

    def __init__(self, env, verbose=False, **kwargs):
        # (not Skills.__init__: that builds the lemon tart's FullChef)
        self.raw_env = env
        self.driver = self.make_driver(env, verbose)
        self.env = self.driver.env  # the EnvView: indexed names, raw pieces, the lemon tart's keys
        self.chef = self.make_chef(self.driver)
        self.targets = self.make_targets()
        self.last_error = None

    # ---- construction hooks (for mixins) ----
    def make_driver(self, env, verbose=False):
        from owb.scripts.guest_dessert_full import GuestDriver
        return GuestDriver(env, None, verbose=verbose)

    def make_chef(self, driver, chef_class=None):
        from owb.scripts.guest_dessert_full import GuestChef
        return (chef_class or GuestChef)(driver)

    def make_targets(self):
        return GuestTargets(self.env, self.chef)

    # ---- where things are (evaluator-side; used only to refuse) ----
    def _where(self, item):
        g = _gprep()
        if item in g.CUT_PIECES or item in g.BLUEBERRIES:
            info = self._state()["pieces"][item]
            storage = set().union(*[set(s) for s in info["storage"]])
            if "fridge" in storage or self.chef.in_fridge_drawer(item):
                return "fridge"
            vessels = [v for v in info["vessel"] if v]
            return vessels[0] if vessels else "out"
        return super()._where(item)

    def _is_open(self, key):
        cls, name = key
        if name == "fridge_drawer" or name.endswith("_punnet"):
            return "fridge" in self._state()["open"] and self.chef.fdrawer_out() > 0.30
        return super()._is_open(key)

    # ---- skills ----
    def do_open(self, action):
        key = self._target(action["target"], "drawer", "cabinet", "fixture")
        if key[1] == "fridge_drawer":
            if not self._is_open(("fixture", "fridge")):
                raise Refused("it is closed")
            if self.chef.fdrawer_out() > 0.30:
                raise Refused("it is already open")
            self.chef.open_fridge_drawer()
            return
        return super().do_open(action)

    def do_close(self, action):
        key = self._target(action["target"], "drawer", "cabinet", "fixture")
        if key[1] == "fridge_drawer":
            if self.chef.fdrawer_out() < 0.01:
                raise Refused("it is already closed")
            self.chef.close_fridge_drawer()
            return
        if key[1] == "fridge" and self.chef.fdrawer_out() > 0.01:
            raise Refused("something is in the way")  # the drawer, pulled out, stops the door
        out = super().do_close(action)
        if key[1] == "dishwasher" and self.env.time_of_day == "afternoon":
            # The door left a little open (under DISHWASHER_SHUT, 0.05 rad, so "shut") falls open
            # under its own weight: closed to 0.041 rad at 263 (the last close of the day), it was
            # at 0.049 three skills on and open (0.6 rad) by the end of serving, and the bowl, at
            # home in the dishwasher, was no longer "home and shut": all 30 milestones and no
            # success (scout RF1, from the reference's ck_G11/s206; the reference's own G11 s264
            # has the door at 0.041 too). Pushed again until it is at its stop
            chef = self.chef
            for _ in range(2):
                if chef.d.joint(chef.DW_DOOR) <= DW_DOOR_STOP:
                    break
                chef.d.say(f"dishwasher: the door is at {chef.d.joint(chef.DW_DOOR):.3f} rad; pushing it shut again")
                chef.close_dishwasher()
        return out

    def do_take(self, action):
        key = self._target(action["target"], "item", "fixture")
        chef = self.chef
        g = _gprep()
        if key[0] == "fixture":
            if not key[1].endswith("_punnet"):
                raise Refused("that is not something this skill can use")
            if not self._is_open(key):
                raise Refused("it is shut away")
            name = chef.from_punnet(key[1].split("_")[0])
            chef.piece_down(name, chef.piece_spot(name))
            return
        name = key[1]
        if name == "recipe_card":
            raise Refused("use read for the recipe card")
        place = self._where(name)
        if place == "out":
            raise Refused("it is already out")
        if place in g.SAUCEPANS or place == "bowl":
            raise Refused("it is in something")
        if not self._is_open(self._container_key(place)):
            raise Refused("it is shut away")
        base = chef.base_of(name)
        if name in g.STRAWBERRIES or name in g.BLUEBERRIES:
            # a piece out of its punnet: the next one the hand can reach is taken (they are alike)
            if not self._is_open(("fixture", "fridge_drawer")):
                raise Refused("it is shut away")
            got = chef.from_punnet(g.kind_of(name))
            chef.piece_down(got, chef.piece_spot(got))
        elif place == "fridge":
            with chef.alias(**{base: name}), chef.sizes_of(**({base: name} if base in ("butter", "lemon") else {})):
                saved = dict(chef.SPOTS)
                if base in chef.SPOTS:
                    chef.SPOTS[base] = tuple(chef.piece_spot(base) if base != "egg" else chef.SPOTS[base])
                try:
                    chef.fridge_take(base)
                finally:
                    chef.SPOTS = saved
        elif place == "toaster_oven":
            if base != "tart_pan":
                raise Refused("it does not fit in the oven")
            _, cur, top = chef.oven_tray()
            if cur < top - 0.02:
                raise Refused("the oven rack is pushed in")
            chef.pan_from_oven_to(name)
        elif place == "dishwasher":
            if base == "saucepan":
                chef.saucepan_off_rack(name)
            else:
                with chef.alias(**{base: name}):
                    self._from_rack(base)
        elif place in {x.name for x in self.raw_env.drawers}:
            with chef.alias(**{base: name}), doors_disabled(chef), homes_overridden(chef, {base: place}):
                chef.fetch_from_drawer(place, base)
        else:
            with chef.alias(**{base: name}):
                chef.fetch_from_cabinet(chef.cabinet(place), base)

    def do_put(self, action):
        key = self._target(action["target"], "item", "half")
        dest = self._target(action["destination"], "item", "drawer", "cabinet", "fixture")
        if key[0] == "half":
            return self.do_add(action)
        chef, g = self.chef, _gprep()
        name = key[1]
        base = chef.base_of(name)
        c, where = dest
        origin = self._where(name)
        if c == "item":  # a piece into a saucepan or the bowl
            if where not in g.SAUCEPANS and where != "bowl":
                raise Refused("it does not go there")
            if name not in g.CUT_PIECES + g.BLUEBERRIES:
                raise Refused("it does not go there")
            if origin != "out" or self._where(where) != "out":
                raise Refused("take it out first")
            self._check_upright_on_worktop(where)
            chef.home()
            chef.drive(chef.d.obj_pos(name)[0], chef.STANCE_Y)
            chef.take_top(name, chef.piece_points(skip=(name,), near=chef.d.obj_pos(name)))
            chef.carry(fwd=0.40)
            chef.piece_into(name, where)
            return
        if c in ("drawer", "cabinet") or where in ("fridge", "dishwasher", "oven_door"):
            if not self._is_open(dest):
                raise Refused("it is closed")
        if where in ("strawberry_punnet", "blueberry_punnet"):
            raise Refused("it does not go there")  # fruit goes back on the shelf (put in fridge)
        if where == "stove":
            if base != "saucepan":
                raise Refused("it does not go on the stove")
            if origin not in ("out",):
                raise Refused("take it out first")
            k = chef.free_stove_slot()
            if k is None:
                raise Refused("there is no room for it there")
            chef.saucepan_to_stove(name, k)
        elif where == "oven_door":
            if base != "tart_pan":
                raise Refused("it does not fit in the oven")
            if origin != "out":
                raise Refused("take it out first")
            _, cur, top = chef.oven_tray()
            if cur < top - 0.02:
                raise Refused("the oven rack is pushed in")
            if chef.free_oven_slot() is None:
                raise Refused("there is no room for it there")
            chef.pan_to_oven_slot(name)
        elif where == "fridge":
            self._put_in_fridge(name, base, origin)
        elif where == "dishwasher":
            if origin == "dishwasher":
                raise Refused("it is in there already")
            if base == "saucepan":
                if sum(1 for s in g.SAUCEPANS if self._where(s) == "dishwasher") >= 3:
                    raise Refused("there is no room for it there")
                chef.saucepans_to_rack([name])
            else:
                with chef.alias(**{base: name}):
                    chef.to_rack(base)
        elif c == "drawer":
            if origin not in ("out", "dishwasher"):
                raise Refused("take it out first")
            with chef.alias(**{base: name}), doors_disabled(chef), homes_overridden(chef, {base: where}):
                if origin == "dishwasher":
                    chef.rack_to_drawer(base)
                else:
                    chef.put_in_drawer(where, base)
        elif c == "cabinet":
            if origin not in ("out", "dishwasher"):
                raise Refused("take it out first")
            cab = chef.cabinet(where)
            with chef.alias(**{base: name}):
                if origin == "dishwasher":
                    chef.rack_to_cabinet(base, cab)
                else:
                    chef.put_in_cabinet(cab, base, chef.cabinet_floor_spot(cab))
        else:
            raise Refused("it does not go there")

    def _put_in_fridge(self, name, base, origin):
        chef, g = self.chef, _gprep()
        if origin != "out":
            raise Refused("take it out first")
        if base == "saucepan":
            used = [k for k in range(4) if any(np.linalg.norm(chef.d.obj_pos(s)[:2] - chef.fridge_slot(s, k)) < 0.06
                                               for s in g.SAUCEPANS)]
            free = [k for k in range(4) if k not in used]
            if not free:
                raise Refused("there is no room for it there")
            chef.saucepan_to_fridge(name, free[0])
        elif base == "tart_pan":
            used = [k for k in range(4) if any(np.linalg.norm(chef.d.obj_pos(p)[:2] - chef.fridge_slot(p, k)) < 0.06
                                               for p in g.TART_PANS)]
            free = [k for k in range(4) if k not in used]
            if not free:
                raise Refused("there is no room for it there")
            # the back row goes in before the saucepans' front row is in the way
            if any(self._where(s) == "fridge" for s in g.SAUCEPANS):
                raise Refused("something is in the way")
            chef.tart_pan_to_fridge(name, free[0])
        elif name == "egg" or name in g.LEMONS or name in g.STRAWBERRIES:
            self._piece_to_shelf(name)
        else:
            raise Refused("it does not belong in there")

    def _piece_to_shelf(self, name):
        """The egg cup, a whole lemon or a whole strawberry back on the upper shelf (the
        lemon tart's egg put, at a free spot of the shelf's front row)."""
        chef, d, g = self.chef, self.driver, _gprep()
        if name in g.CUT_PIECES and self.env.prep.cut.get(name):
            raise Refused("it does not belong in there")
        p = d.obj_pos(name)
        chef.home()
        chef.lower_torso()
        chef.drive(p[0], max(-1.15, p[1] - 0.60))
        if name == "egg":
            chef.pick("egg", 45, heading="long")
        else:
            chef.take_top(name, chef.piece_points(skip=(name,), near=p))
        chef.carry(fwd=0.42, z=1.18)
        # (the lemon tart's egg slot is on lemon_2 here: GuestChef.EGG_FRIDGE_SLOT)
        slot = getattr(chef, "EGG_FRIDGE_SLOT", chef.FRIDGE_SLOTS["egg"]) if name == "egg" else chef.shelf_spot_for(name)
        chef.drive(min(4.48, slot[0] - 0.02), -1.12)
        z = chef.SHELF_Z - self.env.objects[name].bottom_offset[2] + 0.004
        chef.place(name, [slot[0], slot[1], z])
        chef.carry(fwd=0.42, z=1.18)

    def do_pour(self, action):
        key = self._target(action["target"], "item")
        dest = self._target(action["destination"], "item")
        name, vessel = key[1], dest[1]
        g = _gprep()
        if name not in ("flour", "sugar", "egg") or (vessel != "bowl" and vessel not in g.SAUCEPANS):
            raise Refused("nothing pours that way")
        if self._where(name) != "out" or self._where(vessel) != "out":
            raise Refused("take it out first")
        self._check_upright_on_worktop(name)
        self._check_upright_on_worktop(vessel)
        self.chef.pour_dose(name, vessel)

    def do_cut(self, action):
        key = self._target(action["target"], "item")
        name = key[1]
        g = _gprep()
        if name not in g.CUT_PIECES:
            raise Refused("that does not need cutting")
        if self.env.prep.state()["cut"].get(name):
            raise Refused("it is already cut")
        if self._where("knife") != "out" or self._where(name) != "out":
            raise Refused("the knife and the item have to be out on the counter")
        for n in ("knife", name):
            if self.driver.obj_pos(n)[2] < 0.85:
                raise _failed(f"the {n} is not on the counter: it is at {np.round(self.driver.obj_pos(n), 3)}")
        self.chef.cut_piece(name)

    def do_add(self, action):
        key = self._target(action["target"], "half")
        dest = self._target(action["destination"], "item", "fixture")
        name, which = key[1].split(":")
        vessel = dest[1]
        g = _gprep()
        if vessel != "bowl" and vessel not in g.SAUCEPANS:
            raise Refused("it does not go there")
        if not self.env.prep.state()["cut"].get(name):
            raise Refused("not in view from here")
        if self._where(vessel) != "out":
            raise Refused("take it out first")
        self._check_upright_on_worktop(vessel)
        self.chef.half_to(name, int(which), vessel)

    def do_stir(self, action):
        key = self._target(action["target"], "item")
        g = _gprep()
        if key[1] != "bowl" and key[1] not in g.SAUCEPANS:
            raise Refused("there is nothing to stir in it")
        if self._where("whisk") != "out":
            raise Refused("the whisk has to be out")
        self._ready_on_worktop(key[1])
        self._ready_on_worktop("whisk")
        self.chef.stir_in(key[1])
        self._check_standing(key[1])
        self._check_standing("whisk")

    def do_tip(self, action):
        key = self._target(action["target"], "item")
        dest = self._target(action["destination"], "item")
        g = _gprep()
        if (key[1] != "bowl" and key[1] not in g.SAUCEPANS) or dest[1] not in g.TART_PANS:
            raise Refused("that does not tip there")
        self._ready_on_worktop(key[1])
        self._ready_on_worktop(dest[1])
        if self.chef.lump_of(key[1]) is None:
            raise _failed(f"there is nothing in the {key[1]} to tip out")
        # the bowl goes back where it stood (the lemon tart sets it 14 cm left, out of its
        # saucepan's way; four crusts in a row would walk it onto the guest stove row)
        self.chef.tip_into(key[1], dest[1], back=(0.0, 0.0))
        self._check_standing(key[1])

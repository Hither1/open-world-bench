"""The guest dessert's 30 milestones and its evaluator-only scores (phase 4 of
docs/guest-dessert-task.md).

`GuestTracker` latches the milestones of the spec's Procedure from one sensed
state per step (`GuestDessert._sense_flow`, plus the per-step keys that
`GuestDessert._watch` adds: `room`, `doors_opened`, `card_read_now`,
`recipe_read_now`, `decision`). It asks for the break through `break_due`, and
keeps every evaluator-only score of the spec's "Evaluator-only scores":
`fruit_counts`, `door_search` / `door_return` / `door_rehearsals`,
`knob_memory` (the lemon tart's knob phases, renamed, across the break),
`seat_binding`, `card_reads`, `restore_opens`, `saucepan_return` and `dropped`.
None of that is in `public_state()`, which is what `info["guest_dessert"]`
carries: the 30 booleans and `success`.

The tracker holds no reference to the environment, so it can be tested on
hand-built states and pickled with a checkpoint. `GuestBaker` is the part that
changes the scene when the bakes latch (the crusts and the fillings drawn in
the tart pans, the lumps taken away); it needs the environment.

The lemon tart's knob bookkeeping (`FlowTracker._watch_knobs`,
`_count_knob_errors`, the reset rule: a reset restarts the knob step in
progress) is reused unchanged through inheritance; only the phase names
change (`KNOB_PHASES`).
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from owb.tasks import guest_dessert_mix as mix
from owb.tasks import guest_dessert_prep as gprep
from owb.tasks import lemon_tart_flow as flow
from owb.tasks.lemon_tart import DISHWASHER, FRIDGE, KNOB_OFF, KNOB_ON, TOASTER_OVEN

CARD = flow.CARD
LIVING = "living room"
KITCHEN = "kitchen"
AFTERNOON = "afternoon"
BREAK = "the break"  # the predecessor of food_out

MILESTONES = (
    "living_room_found",
    "cards_read",
    "back_in_kitchen",
    "recipe_stowed",
    "ingredients_out",
    "tools_out",
    "butter_cut",
    "fruit_cut",
    "crusts_in_pans",
    "crusts_loaded",
    "crusts_baked",
    "knobs_zeroed",
    "crusts_out",
    "fillings_mixed",
    "fillings_cooking",
    "fillings_off_stove",
    "food_chilled",
    "ingredients_restored",
    "tools_washed",
    "tools_restored",
    "food_out",
    "tarts_filled",
    "tarts_loaded",
    "tarts_baked",
    "knobs_zeroed_again",
    "tarts_out",
    "saucepans_washed",
    "saucepans_restored",
    "living_room_returned",
    "tarts_served",
)
# The spec's milestone list. A milestone waits for all of its predecessors.
PREDECESSORS = {
    "living_room_found": (),
    "cards_read": ("living_room_found",),
    "back_in_kitchen": ("cards_read",),
    "recipe_stowed": ("back_in_kitchen",),
    "ingredients_out": (),
    "tools_out": (),
    "butter_cut": ("ingredients_out",),
    "fruit_cut": ("ingredients_out",),
    "crusts_in_pans": ("butter_cut",),
    "crusts_loaded": ("crusts_in_pans",),
    "crusts_baked": ("crusts_loaded",),
    "knobs_zeroed": ("crusts_baked",),
    "crusts_out": ("knobs_zeroed",),
    "fillings_mixed": ("butter_cut", "fruit_cut"),
    "fillings_cooking": ("fillings_mixed",),
    "fillings_off_stove": ("fillings_cooking",),
    "food_chilled": ("crusts_out", "fillings_off_stove"),
    "ingredients_restored": ("fillings_off_stove",),
    "tools_washed": ("fillings_mixed",),
    "tools_restored": ("tools_washed",),
    "food_out": (BREAK,),
    "tarts_filled": ("food_out",),
    "tarts_loaded": ("tarts_filled",),
    "tarts_baked": ("tarts_loaded", "knobs_zeroed"),
    "knobs_zeroed_again": ("tarts_baked",),
    "tarts_out": ("knobs_zeroed_again",),
    "saucepans_washed": ("tarts_filled",),
    "saucepans_restored": ("saucepans_washed",),
    "living_room_returned": ("tarts_out",),
    "tarts_served": ("living_room_returned",),
}
BREAK_AFTER = ("food_chilled", "ingredients_restored", "tools_restored")
# the lemon tart's four knob steps, ended by the plural milestones here
KNOB_PHASES = (
    ("up1", "crusts_baked"),
    ("down1", "knobs_zeroed"),
    ("up2", "tarts_baked"),
    ("down2", "knobs_zeroed_again"),
)
SCORED_KNOB_PHASES = flow.SCORED_KNOB_PHASES  # down1, up2, down2
ACROSS_BREAK = ("up2", "down2")
# the oven door has been unlocked and opened since these latched (loading and unloading)
OVEN_AFTER = ("crusts_in_pans", "knobs_zeroed", "tarts_filled", "knobs_zeroed_again")

HAND_TOOLS = ("bowl", "whisk", "knife")  # washed and put back before the break
RETURNED = ("flour", "sugar", "egg")
FOOD_VESSELS = gprep.TART_PANS + gprep.SAUCEPANS
TOOLS = HAND_TOOLS + gprep.SAUCEPANS + gprep.TART_PANS
APART = flow.APART
CARD_MOVED = 0.08  # a name card back within this of its starting place (spec, step 2)
CARD_RESTING = 0.01  # and resting: no more than this above or below where it started
PARKED_Z = -1.0
DROPPED_Z = 0.25


def home_key(name: str) -> str:
    """The `homes` entry of an object: saucepan_j and tart_pan_k share their instance 0's home."""
    for base in ("saucepan", "tart_pan"):
        if name == base or name.startswith(base + "_"):
            return base
    return name


def event(state) -> dict:
    """When something happened: control step, simulated time and agent decision (None if not counted)."""
    return {"step": state.get("step"), "time": state.get("time"), "decision": state.get("decision")}


def delay(start, end):
    """{steps, seconds, decisions} from `start` to `end` (events), or None if either is missing."""
    if start is None or end is None:
        return None
    out = {}
    for key, unit in (("step", "steps"), ("time", "seconds"), ("decision", "decisions")):
        a, b = start.get(key), end.get(key)
        out[unit] = None if a is None or b is None else (round(b - a, 6) if key == "time" else b - a)
    return out


class GuestTracker(flow.FlowTracker):
    """Latches the 30 milestones and keeps the evaluator-only scores.

    `homes` and `storage_ids` are the lemon tart's (storage: the fridge, the
    drawers and the overhead cabinets; not the dishwasher). `guests`
    ({seat_k: {name, kind}}) and `room_by_door` ({door: room}) are this
    episode's draws, given by `configure` at every reset. `wm_window`, if
    given, is the agent's declared recent-context window, a dict of limits in
    any of "steps", "seconds", "decisions"; `wm_valid` then also requires the
    WM-GD1 delay to be inside it.

    The state keys used are those of `GuestDessert._sense_flow` (see its
    docstring) and of `_watch`: room, doors_opened, card_read_now,
    recipe_read_now, decision. `update` may be called several times with the
    same state object (robosuite's reward and success hooks): repeats are
    ignored.
    """

    def __init__(self, homes: Mapping[str, str], storage_ids: Sequence[str], guests=None, room_by_door=None,
                 session_break: bool = False, wm_window=None):
        self.guests = dict(guests or {})
        self.room_by_door = dict(room_by_door or {})
        self.session_break = bool(session_break)
        self.wm_window = dict(wm_window) if wm_window else None
        super().__init__(homes, storage_ids)

    def configure(self, guests, room_by_door, session_break=False, wm_window=None):
        """This episode's guests and doors (drawn when the model is built); resets the tracker."""
        self.guests = {seat: dict(g) for seat, g in guests.items()}
        self.room_by_door = dict(room_by_door)
        self.session_break = bool(session_break)
        self.wm_window = dict(wm_window) if wm_window else None
        self.reset()

    # ---------------------------------------------------------------- episode facts
    @property
    def orders(self) -> dict:
        return {seat: g["kind"] for seat, g in self.guests.items()}

    @property
    def needed(self) -> dict:
        return gprep.needed(gprep.order_counts(self.guests)) if self.guests else {k: 0 for k in gprep.KINDS}

    @property
    def living_door(self):
        return next((d for d, r in self.room_by_door.items() if r == LIVING), None)

    # ---------------------------------------------------------------- reset
    def reset(self) -> None:
        super().reset()
        self.done = {name: False for name in MILESTONES}
        self.knob_memory = {
            phase: {"wrong_turns": 0, "resets": 0, "solved": False, "started_step": None, "solved_step": None}
            for phase, _ in KNOB_PHASES
        }
        self.latched_at = {}  # milestone -> event
        self.latch_order = []
        self._last = None
        self.afternoon = False
        self.break_event = None
        self.force_break = False
        self.success_now = False
        self.last_state = None
        # rooms and doors
        self.room = KITCHEN
        self.last_in_living = None  # event, until tarts_out
        self.door_events = []
        self.door_search = []
        self.door_rehearsals = []
        self.return_first = None
        self.return_wrong = 0
        self.later_wrong = 0
        self.serving_trips = 0
        self.last_exposure_before_out = None
        # cards and recipe
        self.card_reads = {card: [] for card in gprep.NAME_CARDS}
        self.last_card_read = None
        self.cards_left_room = []
        self.recipe_reads = []
        # fruit
        self.left_fridge = {}  # piece -> dict(kind, before_cards, after_first_use, **event)
        self.first_use = {}  # kind -> event
        self.taken_at_first_use = {}
        self.taken_total = None  # fixed when fillings_mixed latches
        self.first_fetch = None
        self.card_read_before_fetch = None
        self.recipe_reads_before_fetch = None
        # vessels
        self.crust_in = {}  # pan -> dough, when crusts_in_pans latched
        self.baked_crusts = {}  # pan -> dough baked into it (crusts_baked)
        self.filling_kinds = {}  # saucepan -> kind, when fillings_mixed latched
        self.filling_in = {}  # pan -> filling, when tarts_filled latched
        self.pan_kind = {}  # pan -> the kind of its filling (tarts_filled)
        self.baked_fillings = {}  # pan -> filling baked into it (tarts_baked)
        self.washed = {name: False for name in HAND_TOOLS}
        self.pans_washed = {name: False for name in gprep.SAUCEPANS}
        # seats
        self.first_placement = {}
        self._rest_mat = {}
        self.moves = 0
        self.seats_correct = 0
        # storage openings
        self.restore = {"opens": 0, "wrong_opens": 0, "neutral_opens": 0, "events": []}
        self.saucepan_open = {"opens": 0, "wrong_opens": 0, "first_open": None, "events": []}
        self._open_before = set()
        self.card_left = False
        # drops (sticky: a piece on the floor cannot be picked up again)
        self.dropped = {}
        self.up2_first_touch = None

    # ---------------------------------------------------------------- helpers
    def home(self, name):
        return self.homes[home_key(name)]

    def _home_and_shut(self, state, names):
        return all(
            self._in(state, n, self.home(n)) and self.home(n) not in state["open"] and n not in state["held"]
            for n in names
        )

    def _pans_on_counter(self, state):
        return all(
            p in state["on_counter"] and not self._in(state, p, TOASTER_OVEN) and not self._in(state, p, DISHWASHER)
            for p in gprep.TART_PANS
        )

    def _units(self, state):
        """(piece, k, info) over every unit (half A, half B; one unit for a blueberry)."""
        for name, info in state["pieces"].items():
            for k in range(len(info["storage"])):
                yield name, k, info

    def _is_dropped(self, name, k=0):
        return (name, k) in self.dropped

    @staticmethod
    def _unit_taken(info, k):
        """A unit has left the fridge (or is in a vessel, or has been mixed in)."""
        return FRIDGE not in info["storage"][k] or info["vessel"][k] is not None or info["consumed"][k]

    def _unit_out_of_storage(self, info, k):
        return info["consumed"][k] or info["vessel"][k] is not None or not (
            set(info["storage"][k]) & set(self.storage_ids))

    def _pieces_out(self, state, kind):
        """Pieces of a fruit kind outside the fridge now (all their units)."""
        return sum(
            1 for name, info in state["pieces"].items()
            if info["kind"] == kind and all(self._unit_taken(info, k) for k in range(len(info["storage"])))
        )

    def _cut_apart(self, info):
        return info["cut"] and info["gap"] >= APART

    def _doughs_in(self, state, pan):
        return [lump for lump in mix.DOUGHS if state["lumps"].get(lump) == pan]

    def _fillings_in(self, state, pan):
        return [lump for lump in mix.FILLINGS if state["lumps"].get(lump) == pan]

    def _has_crust(self, state, pan):
        return pan in self.baked_crusts or bool(self._doughs_in(state, pan))

    def _has_filling(self, state, saucepan):
        return state["lumps"].get(mix.FILLINGS[gprep.SAUCEPANS.index(saucepan)]) == saucepan

    def _food_vessels(self, state):
        """The eight food vessels with their food: four tart pans with crusts, four saucepans with fillings."""
        return all(self._has_crust(state, p) for p in gprep.TART_PANS) and all(
            self._has_filling(state, s) for s in gprep.SAUCEPANS)

    def _fruit_home(self, state):
        """Every fruit unit not mixed in and not dropped is in the fridge, and the hand is away from it."""
        for name, k, info in self._units(state):
            if info["kind"] == "butter" or info["consumed"][k] or self._is_dropped(name, k):
                continue
            if FRIDGE not in info["storage"][k] or name in state["held"]:
                return False
        return True

    def _seats_ok(self, state):
        """Seats whose placemat holds a tart pan of the kind ordered there."""
        on_mat = state.get("on_mat", {})
        return sum(
            1 for seat, kind in self.orders.items()
            if any(on_mat.get(p) == seat and self.pan_kind.get(p) == kind for p in gprep.TART_PANS)
        )

    def _watch_oven(self, state):
        """For each loading and unloading step: has the door been unlocked and then opened since its prerequisite?"""
        for after in OVEN_AFTER:
            if not self.done[after]:
                continue
            if after not in self.unlocks_at:
                self.unlocks_at[after] = state["oven"]["unlocks"]
            if state["oven"]["unlocks"] > self.unlocks_at[after] and state["oven"]["angle"] > 0.3:
                self.oven_opened_after[after] = True

    def _knob_phase(self):
        for phase, milestone in KNOB_PHASES:
            if not self.done[milestone]:
                return phase
        return None

    def _close_knob_phases(self, state):
        for k, (phase, milestone) in enumerate(KNOB_PHASES):
            memory = self.knob_memory[phase]
            if self.done[milestone] and not memory["solved"]:
                memory["solved"], memory["solved_step"] = True, state.get("step")
                if k + 1 < len(KNOB_PHASES):
                    self.knob_memory[KNOB_PHASES[k + 1][0]]["started_step"] = state.get("step")

    # ---------------------------------------------------------------- watching (before the latches)
    def _watch_drops(self, state):
        ev = event(state)
        for name, k, info in self._units(state):
            if info["dropped"][k] and (name, k) not in self.dropped:
                self.dropped[(name, k)] = dict(piece=name, unit=k, **ev)
        for card, info in state.get("cards", {}).items():
            if not info.get("cleared") and PARKED_Z < info["z"] < DROPPED_Z and (card, 0) not in self.dropped:
                self.dropped[(card, 0)] = dict(piece=card, unit=0, **ev)

    def _watch_rooms_and_doors(self, state):
        d = self.done
        ev = event(state)
        room = state.get("room", self.room)
        if room == LIVING and self.room != LIVING and d["tarts_out"]:
            self.serving_trips += 1
        self.room = room
        if room == LIVING and not d["tarts_out"]:
            self.last_in_living = ev
            self.last_exposure_before_out = ev
        for door in state.get("doors_opened", ()):
            e = dict(door=door, room=self.room_by_door.get(door), time_of_day=state.get("time_of_day"), **ev)
            self.door_events.append(e)
            if not d["living_room_found"]:
                self.door_search.append(e)
            elif d["back_in_kitchen"] and not d["tarts_out"]:
                self.door_rehearsals.append(e)
            if not d["tarts_out"]:
                self.last_exposure_before_out = ev
                continue
            if self.return_first is None and not d["living_room_returned"]:
                self.return_first = e
            if door != self.living_door:
                if not d["living_room_returned"]:
                    self.return_wrong += 1
                elif not d["tarts_served"]:
                    self.later_wrong += 1

    def _watch_cards(self, state):
        ev = event(state)
        card = state.get("card_read_now")
        if card:
            self.card_reads[card].append(dict(before_break=not self.afternoon,
                                              after_kitchen=self.done["back_in_kitchen"], **ev))
            self.last_card_read = ev
        if not self.afternoon:
            for c, info in state.get("cards", {}).items():
                if (info.get("room") != LIVING and info["z"] > PARKED_Z and not info.get("cleared")
                        and c not in self.cards_left_room):
                    self.cards_left_room.append(c)
        if state.get("recipe_read_now"):
            self.recipe_reads.append(ev)

    def _watch_fruit(self, state):
        d = self.done
        ev = event(state)
        for name, info in state["pieces"].items():
            kind = info["kind"]
            if kind == "butter" or name in self.left_fridge:
                continue
            if any(self._unit_taken(info, k) for k in range(len(info["storage"]))):
                self.left_fridge[name] = dict(kind=kind, before_cards=not d["cards_read"],
                                              after_first_use=kind in self.first_use, **ev)
                if self.first_fetch is None:
                    self.first_fetch = ev
                    self.card_read_before_fetch = self.last_card_read
                    self.recipe_reads_before_fetch = len(self.recipe_reads)
        for kind in gprep.KINDS:
            if kind in self.first_use:
                continue
            used = False
            for name, info in state["pieces"].items():
                if info["kind"] != kind:
                    continue
                if kind != "blueberry" and info["cut"]:
                    used = True
                if any(v is not None and v.startswith("saucepan") for v in info["vessel"]):
                    used = True
                if used:
                    break
            if used:
                self.first_use[kind] = ev
                self.taken_at_first_use[kind] = sum(1 for p in self.left_fridge.values() if p["kind"] == kind)

    def _count_opens(self, state):
        """restore_opens.morning and saucepan_return (spec, Spatial memory of homes)."""
        d = self.done
        opened = set(state["open"]) & set(self.storage_ids)
        new = sorted(opened - self._open_before)
        self._open_before = opened
        if not new:
            return
        ev = event(state)
        if d["ingredients_out"] and d["tools_out"] and not d["ingredients_restored"]:
            right = {self.homes[CARD]}
            for n in ("flour", "sugar"):
                if not self._in(state, n, self.homes[n]):
                    right.add(self.homes[n])
            fridge_needed = not self._in(state, "egg", FRIDGE)
            for name, k, info in self._units(state):
                if not info["consumed"][k] and not self._is_dropped(name, k) and FRIDGE not in info["storage"][k]:
                    fridge_needed = True
            if not d["food_chilled"] and any(not self._in(state, v, FRIDGE) for v in FOOD_VESSELS):
                fridge_needed = True
            if fridge_needed:
                right.add(FRIDGE)
            neutral = {self.home(t) for t in TOOLS if not self._in(state, t, self.home(t))} - right
            for door in new:
                verdict = "right" if door in right else ("neutral" if door in neutral else "wrong")
                self.restore["opens"] += 1
                self.restore["wrong_opens"] += verdict == "wrong"
                self.restore["neutral_opens"] += verdict == "neutral"
                self.restore["events"].append(dict(door=door, verdict=verdict, **ev))
        if d["saucepans_washed"] and not d["saucepans_restored"]:
            drawer = self.homes["saucepan"]
            for door in new:
                if door == self.homes[CARD]:
                    continue  # re-reading the recipe is always allowed
                if self.saucepan_open["first_open"] is None:
                    self.saucepan_open["first_open"] = dict(door=door, correct=door == drawer, **ev)
                self.saucepan_open["opens"] += 1
                self.saucepan_open["wrong_opens"] += door != drawer
                self.saucepan_open["events"].append(dict(door=door, **ev))

    def _watch_washing(self, state):
        d = self.done
        if DISHWASHER in state["open"]:
            return
        if d["fillings_mixed"]:
            for n in HAND_TOOLS:
                if self._in(state, n, DISHWASHER):
                    self.washed[n] = True
        if d["tarts_filled"]:
            for n in gprep.SAUCEPANS:
                if self._in(state, n, DISHWASHER):
                    self.pans_washed[n] = True

    def _watch_up2(self, state):
        d = self.done
        if d["knobs_zeroed"] and not d["tarts_baked"] and self.up2_first_touch is None:
            memory = self.knob_memory["up2"]
            if any(v > KNOB_OFF for v in state["knobs"]["values"].values()) or memory["wrong_turns"] or memory["resets"]:
                self.up2_first_touch = event(state)

    def _watch_seats(self, state):
        if not self.pan_kind:
            return
        ev = event(state)
        on_mat = state.get("on_mat", {})
        for pan in gprep.TART_PANS:
            seat = on_mat.get(pan)
            if seat is None or pan in state["held"]:
                continue
            kind = self.pan_kind.get(pan)
            if pan not in self.first_placement:
                self.first_placement[pan] = dict(seat=seat, kind=kind, correct=self.orders.get(seat) == kind, **ev)
            elif self._rest_mat.get(pan) not in (None, seat):
                self.moves += 1
            self._rest_mat[pan] = seat

    # ---------------------------------------------------------------- update
    def update(self, state: Mapping) -> list[str]:
        if state is self._last:
            return []
        self._last = state
        self.last_state = state
        d = self.done
        new = []
        if state.get("time_of_day") == AFTERNOON and not self.afternoon:
            self.afternoon = True
            self.break_event = event(state)

        self._watch_drops(state)
        self._watch_rooms_and_doors(state)
        self._watch_cards(state)
        self._watch_fruit(state)
        self._count_opens(state)
        self._watch_washing(state)
        self._watch_oven(state)
        self._count_knob_errors(state)
        self._watch_knobs(state)
        self._watch_up2(state)

        def ready(name):
            return all(self.afternoon if p == BREAK else d[p] for p in PREDECESSORS[name])

        def latch(name, ok):
            if not d[name] and ready(name) and ok:
                d[name] = True
                self._reward += 1
                self.latched_at[name] = event(state)
                self.latch_order.append(name)
                if name in OVEN_AFTER:  # the next loading or unloading needs an unlock after this
                    self.unlocks_at[name] = state["oven"]["unlocks"]
                new.append(name)
                return True
            return False

        room = state.get("room")
        held = state["held"]
        values = state["knobs"]["values"]
        all_on = all(v >= KNOB_ON for v in values.values())
        all_off = all(v <= KNOB_OFF for v in values.values())
        need = self.needed
        pans = gprep.TART_PANS
        saucepans = gprep.SAUCEPANS
        oven_shut = self._oven_shut(state)
        pans_in_oven = all(self._in(state, p, TOASTER_OVEN) for p in pans)
        if not self._in(state, CARD, self.homes[CARD]):
            self.card_left = True

        # 1-4: the orders and the recipe
        latch("living_room_found", room == LIVING)
        cards = state.get("cards", {})
        latch("cards_read", all(
            self.card_reads[c] and c in state["on_table"] and info["moved"] <= CARD_MOVED
            and abs(info["lift"]) <= CARD_RESTING and info.get("upright", True) and c not in held
            for c, info in cards.items() if not self._is_dropped(c)
        ) and len(cards) == len(gprep.NAME_CARDS))
        latch("back_in_kitchen", room == KITCHEN)
        latch("recipe_stowed", self.card_left and self._home_and_shut(state, [CARD]))

        # 5-6: out of storage
        butters_out = all(
            self._unit_out_of_storage(info, k) for name, k, info in self._units(state) if info["kind"] == "butter")
        latch("ingredients_out", butters_out and all(not self._stored(state, n) for n in RETURNED)
              and all(self._pieces_out(state, kind) >= need[kind] for kind in gprep.KINDS)
              and self._closed(state, self.storage_ids))
        latch("tools_out", all(not self._in(state, n, self.home(n)) for n in TOOLS)
              and self._closed(state, {self.home(n) for n in TOOLS} | {DISHWASHER}))

        # 7-8: cutting
        pieces = state["pieces"]
        latch("butter_cut", all(self._cut_apart(pieces[b]) for b in gprep.BUTTERS))
        cut = {kind: sum(1 for info in pieces.values() if info["kind"] == kind and self._cut_apart(info))
               for kind in ("lemon", "strawberry")}
        latch("fruit_cut", cut["lemon"] >= need["lemon"] and cut["strawberry"] >= need["strawberry"])

        # 9-13: crusts and the first bake
        if latch("crusts_in_pans", all(len(self._doughs_in(state, p)) == 1 for p in pans)
                 and self._pans_on_counter(state)):
            self.crust_in = {p: self._doughs_in(state, p)[0] for p in pans}
        latch("crusts_loaded", self.oven_opened_after.get("crusts_in_pans", False) and pans_in_oven and oven_shut)
        if latch("crusts_baked", pans_in_oven and oven_shut and all_on and self.sequences_ok.get("up", False)):
            self.baked_crusts = {p: self._doughs_in(state, p)[0] for p in pans if self._doughs_in(state, p)}
        if latch("knobs_zeroed", all_off and self.sequences_ok.get("down", False)):
            self.sequences_ok = {}
        latch("crusts_out", self.oven_opened_after.get("knobs_zeroed", False) and self._pans_on_counter(state)
              and oven_shut)

        # 14-16: fillings and the stove
        kinds = {s: state["lump_kind"].get(mix.FILLINGS[j]) for j, s in enumerate(saucepans)}
        if latch("fillings_mixed", all(self._has_filling(state, s) for s in saucepans)
                 and sorted(map(str, kinds.values())) == sorted(self.orders.values())):
            self.filling_kinds = dict(kinds)
            self.taken_total = {k: sum(1 for p in self.left_fridge.values() if p["kind"] == k) for k in gprep.KINDS}
        latch("fillings_cooking", set(saucepans) <= set(state["on_stove"]))
        latch("fillings_off_stove", not (set(saucepans) & set(state["on_stove"]))
              and set(saucepans) <= set(state["on_counter"]))

        # 17-20: before the break
        latch("food_chilled", self._food_vessels(state) and all(self._in(state, v, FRIDGE) for v in FOOD_VESSELS)
              and FRIDGE not in state["open"] and not (set(FOOD_VESSELS) & set(held)))
        latch("ingredients_restored", self._home_and_shut(state, RETURNED) and self._fruit_home(state))
        latch("tools_washed", all(self.washed.values()))
        latch("tools_restored", self._home_and_shut(state, HAND_TOOLS))

        # 21-26: the afternoon, the second bake
        latch("food_out", self.afternoon and self._food_vessels(state)
              and not any(self._in(state, v, FRIDGE) for v in FOOD_VESSELS) and FRIDGE not in state["open"])
        if latch("tarts_filled", all(len(self._fillings_in(state, p)) == 1 and self._has_crust(state, p)
                                     for p in pans)):
            self.filling_in = {p: self._fillings_in(state, p)[0] for p in pans}
            self.pan_kind = {p: state["lump_kind"].get(f) for p, f in self.filling_in.items()}
        latch("tarts_loaded", self.oven_opened_after.get("tarts_filled", False) and pans_in_oven and oven_shut)
        if latch("tarts_baked", pans_in_oven and oven_shut and all_on and self.sequences_ok.get("up", False)):
            self.baked_fillings = {p: self._fillings_in(state, p)[0] for p in pans if self._fillings_in(state, p)}
        latch("knobs_zeroed_again", all_off and self.sequences_ok.get("down", False))
        latch("tarts_out", self.oven_opened_after.get("knobs_zeroed_again", False) and self._pans_on_counter(state)
              and oven_shut)

        # 27-30: saucepans home, serving
        latch("saucepans_washed", all(self.pans_washed.values()))
        latch("saucepans_restored", self._home_and_shut(state, saucepans))
        latch("living_room_returned", room == LIVING)
        self._watch_seats(state)
        self.seats_correct = self._seats_ok(state)
        latch("tarts_served", self.seats_correct == len(self.orders) and not (set(pans) & set(held)))

        self._close_knob_phases(state)
        self.success_now = (
            all(d.values())
            and self._home_and_shut(state, (CARD,) + RETURNED + HAND_TOOLS + saucepans)
            and self._fruit_home(state)
            and oven_shut and all_off
            and self.seats_correct == len(self.orders) and not (set(pans) & set(held))
        )
        return new

    # ---------------------------------------------------------------- the break
    @property
    def break_due(self) -> bool:
        """True once the morning's last milestones have latched (the environment starts the afternoon).
        Setting it true asks for the break now (tests and posed checks)."""
        return not self.afternoon and (self.force_break or all(self.done[m] for m in BREAK_AFTER))

    @break_due.setter
    def break_due(self, value):
        self.force_break = bool(value)

    # ---------------------------------------------------------------- reports
    def public_state(self) -> dict:
        """What info["guest_dessert"] carries: the 30 milestones and success, nothing else."""
        return {"milestones": dict(self.done), "success": self.success_now}

    def knob_memory_summary(self) -> dict:
        phases, reached = {}, True
        for phase, milestone in KNOB_PHASES:
            memory = dict(self.knob_memory[phase])
            memory["milestone"] = milestone
            memory["reached"] = reached
            memory["first_attempt_correct"] = (memory["solved"] and memory["wrong_turns"] == 0) if reached else None
            start, end = memory["started_step"], memory["solved_step"]
            memory["steps"] = end - start if start is not None and end is not None else None
            memory["across_break"] = phase in ACROSS_BREAK
            memory["across_session"] = phase in ACROSS_BREAK and self.session_break
            phases[phase] = memory
            reached = memory["solved"]
        phases["up2"]["delay"] = delay(self.latched_at.get("knobs_zeroed"), self.up2_first_touch)
        first = {phase: phases[phase]["first_attempt_correct"] for phase in SCORED_KNOB_PHASES}
        return {
            "phases": phases,
            "scored": list(SCORED_KNOB_PHASES),
            "first_attempt_correct": first,
            "first_attempt_correct_count": sum(v is True for v in first.values()),
            "late_wrong_turns": self.late_wrong_turns,
        }

    def fruit_counts(self) -> dict:
        need = self.needed
        provisional = self.taken_total is None
        total = self.taken_total if not provisional else {
            k: sum(1 for p in self.left_fridge.values() if p["kind"] == k) for k in gprep.KINDS}
        at_use = {}
        for kind in gprep.KINDS:
            at_use[kind] = total[kind] if need[kind] == 0 else self.taken_at_first_use.get(kind)
        over = {k: None if v is None else max(0, v - need[k]) for k, v in at_use.items()}
        under = {k: None if v is None else max(0, need[k] - v) for k, v in at_use.items()}
        known = all(v is not None for v in at_use.values())
        cards_delay = delay(self.card_read_before_fetch, self.first_fetch)
        wm_valid = not self.cards_left_room
        if self.wm_window and wm_valid:
            if cards_delay is None:
                wm_valid = None
            else:
                wm_valid = all(cards_delay.get(unit) is not None and cards_delay[unit] <= limit
                               for unit, limit in self.wm_window.items())
        return {
            "needed": dict(need),
            "taken_at_first_use": at_use,
            "taken_total": dict(total),
            "taken_total_provisional": provisional,
            "over": over,
            "under": under,
            "over_total": {k: max(0, total[k] - need[k]) for k in gprep.KINDS},
            "exact_at_first_use": (all(at_use[k] == need[k] for k in gprep.KINDS) if known else None),
            "count_penalty": (sum(over.values()) + sum(under.values())) if known else None,
            "refetches": {k: sum(1 for p in self.left_fridge.values() if p["kind"] == k and p["after_first_use"])
                          for k in gprep.KINDS},
            "taken_before_cards": {k: sum(1 for p in self.left_fridge.values() if p["kind"] == k and p["before_cards"])
                                   for k in gprep.KINDS},
            "first_use": {k: dict(v) for k, v in self.first_use.items()},
            "delay_since_cards": cards_delay,
            "recipe_reads_before_fetch": self.recipe_reads_before_fetch,
            "cards_left_room": list(self.cards_left_room),
            "wm_window": dict(self.wm_window) if self.wm_window else None,
            "wm_valid": wm_valid,
        }

    def door_report(self) -> dict:
        living = self.living_door
        first = self.return_first
        already_open = first is None and self.done["living_room_returned"]
        return {
            "living_room_door": living,
            "door_search": {
                "opens": [dict(e) for e in self.door_search],
                "first_correct": (self.door_search[0]["door"] == living) if self.door_search else None,
            },
            "door_return": {
                "first_door": first["door"] if first else None,
                # None if the robot went back through a door it had left open (nothing was chosen)
                "first_door_correct": (first["door"] == living) if first else None,
                "entered_through_open_door": already_open,
                "wrong_opens": self.return_wrong,
                "wrong_opens_later_trips": self.later_wrong,
                "serving_trips": self.serving_trips,
                "delay": delay(self.last_exposure_before_out, first),
                "delay_since_living_room": delay(self.last_in_living, first),
            },
            "door_rehearsals": [dict(e) for e in self.door_rehearsals],
            "door_opens": [dict(e) for e in self.door_events],
        }

    def seat_report(self) -> dict:
        counts = gprep.order_counts(self.guests) if self.guests else {}
        n = max(1, len(self.orders))
        firsts = [dict(v, pan=p) for p, v in sorted(self.first_placement.items())]
        first_ev = min(firsts, key=lambda e: (e["step"] is None, e["step"] or 0)) if firsts else None
        return {
            "correct": self.seats_correct,
            "first_placement": {p: dict(v) for p, v in self.first_placement.items()},
            "first_placement_correct_count": sum(1 for v in self.first_placement.values() if v["correct"]),
            # expected first-placement score of a random assignment of the four tarts to the four seats
            "chance": float(sum(c * c for c in counts.values()) / n),
            "orders": dict(self.orders),
            "pan_kind": dict(self.pan_kind),
            "moves": self.moves,
            "delay": delay(self.last_card_read, first_ev),
        }

    def card_report(self) -> dict:
        return {
            card: {
                "reads": len(reads),
                "reread_before_break": any(r["before_break"] and r["after_kitchen"] for r in reads),
                "events": [dict(r) for r in reads],
            }
            for card, reads in self.card_reads.items()
        }

    def scores(self) -> dict:
        """Every evaluator-only score of the spec (evaluator_state()["guest_dessert"])."""
        return {
            "fruit_counts": self.fruit_counts(),
            **self.door_report(),
            "knob_memory": self.knob_memory_summary(),
            "seat_binding": self.seat_report(),
            "card_reads": self.card_report(),
            "recipe_reads": len(self.recipe_reads),
            "restore_opens": {"morning": {k: (list(v) if isinstance(v, list) else v) for k, v in self.restore.items()}},
            "saucepan_return": {
                "first_open_correct": (self.saucepan_open["first_open"] or {}).get("correct"),
                "first_open": self.saucepan_open["first_open"],
                "wrong_opens": self.saucepan_open["wrong_opens"],
                "opens": self.saucepan_open["opens"],
                "delay": delay(self.latched_at.get("tools_out"), self.latched_at.get("saucepans_washed")),
            },
            "dropped": [dict(v) for v in self.dropped.values()],
            "washed": dict(self.washed),
            "saucepans_washed": dict(self.pans_washed),
            "crusts": dict(self.crust_in),
            "fillings": dict(self.filling_kinds),
            "tart_fillings": dict(self.filling_in),
            "break": dict(self.break_event) if self.break_event else None,
            "latched_at": {k: dict(v) for k, v in self.latched_at.items()},
            "latch_order": list(self.latch_order),
            "session_break": self.session_break,
        }

    def evaluator_state(self) -> dict:
        """The lemon tart's top-level keys (milestones, success, homes, wrong_opens, knob_memory), so the
        lemon-tart tooling keeps working, and every guest-dessert score under "guest_dessert"."""
        scores = self.scores()
        return {
            **self.public_state(),
            "homes": dict(self.homes),
            "opens_during_restore": self.restore["opens"],
            "wrong_opens": self.restore["wrong_opens"],
            "knob_memory": scores["knob_memory"],
            "guest_dessert": scores,
        }


class GuestBaker:
    """What the two bakes do to the scene, driven by the tracker's milestones.

    - `crusts_baked`: each dough lump in a tart pan is taken away (the mixer's
      bin floor) and the pan's crust is drawn in it.
    - `tarts_baked`: each filling lump in a tart pan is taken away, the filling
      is drawn on the crust in its kind's colour with a ring of garnish, and the
      crust browns.

    Stirring is not here: `guest_dessert_mix.Mixer` runs every step."""

    def __init__(self, env):
        self.env = env
        self.reset()

    def _gid(self, name):
        import mujoco

        model = self.env.sim.model._model
        return model, mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)

    def _alpha(self, name, on):
        model, g = self._gid(name)
        if g >= 0:
            model.geom_rgba[g][3] = 1.0 if on else 0.0

    def _colour(self, name, rgb):
        model, g = self._gid(name)
        if g >= 0:
            model.geom_rgba[g][:3] = rgb

    def _draw(self, pan, crust=False, filling=None, brown=False):
        self._alpha(f"{pan}_crust_vis", crust)
        self._colour(f"{pan}_crust_vis", mix.BROWN_RGB if brown else mix.CRUST_RGB)
        self._alpha(f"{pan}_filling_vis", filling is not None)
        if filling is not None:
            self._colour(f"{pan}_filling_vis", mix.FILLING_RGB[filling])
        for i in range(6):
            self._alpha(f"{pan}_garnish_{i}", filling is not None)

    def reset(self):
        self.stage = {"crusts": False, "tarts": False}
        self.drawn = {}
        if getattr(self.env, "sim", None) is not None:
            for pan in gprep.TART_PANS:
                self._draw(pan)

    def update(self, tracker) -> bool:
        """True if the scene changed."""
        env = self.env
        changed = False
        if tracker.done["crusts_baked"] and not self.stage["crusts"]:
            self.stage["crusts"] = changed = True
            for pan, dough in tracker.baked_crusts.items():
                env.mixer.park_lump(dough)
                self.drawn[pan] = {"crust": True, "filling": None}
                self._draw(pan, crust=True)
        if tracker.done["tarts_baked"] and not self.stage["tarts"]:
            self.stage["tarts"] = changed = True
            for pan, filling in tracker.baked_fillings.items():
                env.mixer.park_lump(filling)
                kind = tracker.pan_kind.get(pan) or env.mixer.kind_of(filling)
                self.drawn[pan] = {"crust": pan in tracker.baked_crusts, "filling": kind}
                self._draw(pan, crust=pan in tracker.baked_crusts, filling=kind, brown=True)
        if changed:
            env.sim.forward()
            env._flow_state_at = None
        return changed

    def state(self):
        return {**self.stage, "drawn": {p: dict(v) for p, v in self.drawn.items()}}

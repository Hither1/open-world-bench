"""Lemon tart: placement and the 21 milestones, with no simulator imports.

The spec is `docs/mobile-manipulation-tasks.md`. The tracker reads one sensed
state per call, a mapping with these keys (missing keys read as empty):

- `inside`: object -> set of places it is in. Places are the fridge, the
  dishwasher, the toaster oven, drawer and overhead-cabinet names, and the
  vessels `bowl`, `saucepan`, and `tart_pan`. Butter and lemon are two pieces
  each: the object itself (`butter`, `lemon`) and its second half
  (`butter_half_b`, `lemon_half_b`).
- `touching`: object -> set of things it touches: `counter`, `stove`, or
  another object. Contact is read in both directions.
- `open`: fixtures whose door is open, the toaster oven included.
- `held`: objects with the gripper within `HAND_AWAY` metres. The hand is away
  from an object when it is not in this set.
- `knobs`: function, temperature, and time, normalised to 0..1.
- `cut`: butter and lemon -> whether the weld between the halves has released.
- `half_gap`: butter and lemon -> distance between the two halves, metres.
- `grains`: flour, sugar, and egg -> fraction of that ingredient's grains in
  each place: `source` (its own container), `bowl`, `saucepan`, ...
"""
from __future__ import annotations

from typing import Mapping, Sequence

INGREDIENTS = ("butter", "egg", "lemon", "flour", "sugar")
FRIDGE_INGREDIENTS = ("butter", "egg", "lemon")
STORED_INGREDIENTS = ("flour", "sugar")
# poured from, then put back; butter and lemon are mixed into the food instead
CONTAINERS = ("flour", "sugar", "egg")
CUTTABLE = ("butter", "lemon")
PIECES = {name: (name, f"{name}_half_b") for name in CUTTABLE}
HAND_TOOLS = ("bowl", "whisk", "saucepan")
KNIFE = "knife"
TART_PAN = "tart_pan"
TOOLS = HAND_TOOLS + (KNIFE, TART_PAN)
RECIPE_CARD = "recipe_card"
OBJECT_NAMES = INGREDIENTS + TOOLS + (RECIPE_CARD,)

FRIDGE = "fridge"
DISHWASHER = "dishwasher"
TOASTER_OVEN = "toaster_oven"
STOVE = "stove"
COUNTER = "counter"
BOWL = "bowl"
SAUCEPAN = "saucepan"
WHISK = "whisk"

KNOBS = ("function", "temperature", "time")
KNOB_ON = 0.25
KNOB_OFF = 0.05
GRAINS_IN = 0.30  # at least this fraction of a container's grains poured into the vessel
GRAINS_LEFT = 0.10  # ... while the container still holds at least this fraction
HALF_GAP = 0.008  # metres between the halves for a cut to count
HAND_AWAY = 0.25  # metres; the sensor's threshold for `held`
# flour, sugar, recipe card, knife, and the two hand tools not in the dishwasher
MIN_STORAGE = 6

MILESTONES = (
    "recipe_stowed",
    "ingredients_out",
    "tools_out",
    "butter_cut",
    "lemon_cut",
    "crust_mixed",
    "crust_in_pan",
    "crust_loaded",
    "crust_baked",
    "knobs_zeroed",
    "crust_out",
    "curd_mixed",
    "curd_started",
    "tart_filled",
    "tart_loaded",
    "tart_baked",
    "knobs_zeroed_again",
    "tart_out",
    "ingredients_restored",
    "tools_washed",
    "tools_restored",
)

INSTRUCTION = (
    "Make a lemon tart. The recipe card is in a drawer or an overhead cabinet. Take it "
    "out to read it, then put it back in the same place and close the door. You may do "
    "this again later.\n\n"
    "Butter, egg, and lemon are in the fridge. Flour and sugar are each in a drawer or "
    "an overhead cabinet. The tart pan starts in the dishwasher. The bowl, whisk, and "
    "saucepan are split between the dishwasher and drawers or overhead cabinets. The "
    "knife is in a drawer or an overhead cabinet.\n\n"
    "Put the flour, sugar, and egg back where they came from and close the doors. Load "
    "the bowl, whisk, saucepan, tart pan, and knife into the dishwasher, then put each "
    "one back where it started and close the doors."
)


def recipe_card_text(order: Sequence[str] | None, oven_lock: bool = True) -> str:
    """What the recipe card says.

    `order` is this episode's knob order going up, or None when the card does
    not give it. `oven_lock` says whether the card explains the door's lock.
    """
    if order is not None:
        order = tuple(order)
        if sorted(order) != sorted(KNOBS):
            raise ValueError(f"knob order must be a permutation of {KNOBS}, got {order}")
        knobs = (
            f"Turn the knobs up only in this order: {', '.join(order)}. A knob will not turn "
            "up until the ones before it are on.\n"
            "Turn them back down in the reverse order. A knob will not turn down until the "
            "ones after it are off.\n"
        )
    else:
        knobs = "Turn the function, temperature, and time knobs up, then turn them back down.\n"
    if oven_lock:
        open_oven = (
            "Unlock the toaster oven by pressing the button to the left of the knobs, then "
            "open the door. The door locks again every time it closes.\n"
        )
        take_out = "Unlock the door, open it, take the tart pan out, and close the door.\n\n"
        again = "unlock, open, put the pan in, close the door, "
        again_out = "unlock, open, take the pan out, and close the door."
    else:
        open_oven = "Open the toaster oven door.\n"
        take_out = "Open the door, take the tart pan out, and close the door.\n\n"
        again = "open, put the pan in, close the door, "
        again_out = "open, take the pan out, and close the door."
    return (
        "Cut the butter and the lemon in half.\n\n"
        "Crust: pour flour and sugar into the bowl. Put one half of the butter in. Stir "
        "with the whisk. Pour the bowl into the tart pan.\n"
        + open_oven
        + "Pull out the rack, put the tart pan in, and close the door.\n"
        + knobs
        + take_out
        + "Curd: pour egg and sugar into the saucepan. Put both lemon halves and the other "
        "butter half in. Stir with the whisk. Put the saucepan on the stove.\n\n"
        "Pour the saucepan into the tart pan. Bake it again the same way: "
        + again
        + "turn the knobs up in the same order, turn them down in reverse, "
        + again_out
    )


def assign_homes(storage_names: Sequence[str], rng) -> dict[str, str]:
    """Sample one episode's object homes.

    `storage_names` are the drawers and overhead cabinets the robot can open.
    Butter, egg, and lemon are in the fridge. Flour, sugar, the recipe card, and
    the knife each get their own drawer or cabinet. The tart pan is in the
    dishwasher. Exactly one of the bowl, whisk, and saucepan is in the
    dishwasher; the other two get two more drawers or cabinets. Ingredients are
    never placed in the dishwasher.
    """
    storage = list(storage_names)
    if len(set(storage)) != len(storage):
        raise ValueError("drawer and cabinet names must be unique")
    if len(storage) < MIN_STORAGE:
        raise ValueError(
            f"lemon tart needs at least {MIN_STORAGE} drawers or cabinets, got {len(storage)}"
        )
    rng.shuffle(storage)
    homes = {name: FRIDGE for name in FRIDGE_INGREDIENTS}
    homes["flour"] = storage[0]
    homes["sugar"] = storage[1]
    homes[RECIPE_CARD] = storage[2]
    homes[KNIFE] = storage[3]
    hand = list(HAND_TOOLS)
    rng.shuffle(hand)
    homes[hand[0]] = DISHWASHER
    homes[hand[1]] = storage[4]
    homes[hand[2]] = storage[5]
    homes[TART_PAN] = DISHWASHER
    return homes


def _members(state: Mapping, key: str, name: str) -> set:
    return set(state.get(key, {}).get(name, ()))


def _inside(state: Mapping, obj: str, place: str) -> bool:
    return place in _members(state, "inside", obj)


def _contact(state: Mapping, a: str, b: str) -> bool:
    return b in _members(state, "touching", a) or a in _members(state, "touching", b)


def _near(state: Mapping, obj: str) -> bool:
    """The gripper is within HAND_AWAY of the object."""
    return obj in set(state.get("held", ()))


def _open(state: Mapping, fixture: str) -> bool:
    return fixture in set(state.get("open", ()))


def _knob_values(state: Mapping) -> dict[str, float]:
    knobs = state.get("knobs", {})
    return {name: float(knobs.get(name, 0.0)) for name in KNOBS}


def _grains(state: Mapping, ingredient: str, place: str) -> float:
    return float(state.get("grains", {}).get(ingredient, {}).get(place, 0.0))


class LemonTartTracker:
    """Latches the 21 lemon-tart milestones. Homes and counts stay off the public state.

    `knob_order` is this episode's order for turning the knobs up. With None,
    any order counts, but they still have to come down in the reverse of the
    order they went up in.
    """

    def __init__(
        self,
        homes: Mapping[str, str],
        storage_ids: Sequence[str],
        knob_order: Sequence[str] | None = None,
    ):
        missing = [name for name in OBJECT_NAMES if name not in homes]
        if missing:
            raise ValueError(f"homes missing {missing}")
        if knob_order is not None and sorted(knob_order) != sorted(KNOBS):
            raise ValueError(f"knob order must be a permutation of {KNOBS}, got {knob_order}")
        self.homes = dict(homes)
        # the fridge, drawers, and overhead cabinets; not the dishwasher or the oven
        self.storage_ids = tuple(storage_ids)
        self.knob_order = tuple(knob_order) if knob_order is not None else None
        self.reset()

    def reset(self) -> None:
        self.latched: list[str] = []
        self.latch_step: dict[str, int] = {}
        self.mixed: set[str] = set()  # butter and lemon pieces stirred into the food
        self.opens_during_restore = 0
        self.wrong_opens = 0
        self.pending_reward = 0
        self._step = 0
        self._card_left = False
        self._oven_open_step: int | None = None
        self._up: list[str] = []  # knobs at or above KNOB_ON, in the order they got there
        self._down: list[str] = []  # knobs at or below KNOB_OFF, in the order they got there
        self._first_bake_order: tuple[str, ...] | None = None
        self._prev_open: set[str] = set()
        self._state: Mapping = {}

    # ---------- per step ----------
    def update(self, state: Mapping) -> list[str]:
        """Advance from a sensed state. Returns milestones newly latched this call."""
        self._state = state
        self._step += 1
        before = set(self.latched)
        self._observe(state)

        checks = (
            ("recipe_stowed", self._recipe_stowed),
            ("tools_out", self._tools_out),
            ("ingredients_out", self._ingredients_out),
            ("butter_cut", lambda s: self._cut(s, "butter")),
            ("lemon_cut", lambda s: self._cut(s, "lemon")),
            ("crust_mixed", self._crust_mixed),
            ("crust_in_pan", self._crust_in_pan),
            ("crust_loaded", self._crust_loaded),
            ("crust_baked", self._crust_baked),
            ("knobs_zeroed", self._knobs_zeroed),
            ("crust_out", self._crust_out),
            ("curd_mixed", self._curd_mixed),
            ("curd_started", self._curd_started),
            ("tart_filled", self._tart_filled),
            ("tart_loaded", self._tart_loaded),
            ("tart_baked", self._tart_baked),
            ("knobs_zeroed_again", self._knobs_zeroed_again),
            ("tart_out", self._tart_out),
            ("ingredients_restored", self._ingredients_restored),
            ("tools_washed", self._tools_washed),
            ("tools_restored", self._tools_restored),
        )
        for name, check in checks:
            if name not in self.latched and check(state):
                self._latch(name)
                if name == "crust_baked":
                    self._first_bake_order = tuple(self._up)
                elif name == "crust_mixed":
                    self.mixed |= self._butter_in(state, BOWL)
                elif name == "curd_mixed":
                    self.mixed |= self._butter_in(state, SAUCEPAN) | set(PIECES["lemon"])

        self._count_opens(state)
        newly = [name for name in MILESTONES if name in self.latched and name not in before]
        self.pending_reward += len(newly)
        return newly

    def consume_reward(self) -> int:
        value = self.pending_reward
        self.pending_reward = 0
        return value

    def card_readable(self, state: Mapping) -> bool:
        """The card can be read in the hand, or in its own drawer or cabinet with the door open."""
        home = self.homes[RECIPE_CARD]
        return _near(state, RECIPE_CARD) or (_inside(state, RECIPE_CARD, home) and _open(state, home))

    @property
    def succeeded(self) -> bool:
        if not self._state or len(self.latched) != len(MILESTONES):
            return False
        state = self._state
        return (
            self._home_and_closed(state, (RECIPE_CARD, *CONTAINERS, *TOOLS))
            and not _open(state, TOASTER_OVEN)
            and all(value <= KNOB_OFF for value in _knob_values(state).values())
        )

    def public_state(self) -> dict:
        return {
            "milestones": {name: name in self.latched for name in MILESTONES},
            "success": self.succeeded,
        }

    def evaluator_state(self) -> dict:
        state = self.public_state()
        state["homes"] = dict(self.homes)
        state["knob_order"] = list(self.knob_order) if self.knob_order else None
        state["opens_during_restore"] = self.opens_during_restore
        state["wrong_opens"] = self.wrong_opens
        state["mixed_in"] = sorted(self.mixed)
        return state

    # ---------- bookkeeping ----------
    def _latch(self, name: str) -> None:
        self.latched.append(name)
        self.latch_step[name] = self._step

    def _has(self, *names: str) -> bool:
        return all(name in self.latched for name in names)

    def _observe(self, state: Mapping) -> None:
        if not _inside(state, RECIPE_CARD, self.homes[RECIPE_CARD]):
            self._card_left = True
        if _open(state, TOASTER_OVEN):
            self._oven_open_step = self._step
        for name, value in _knob_values(state).items():
            _track(self._up, name, value >= KNOB_ON)
            _track(self._down, name, value <= KNOB_OFF)

    def _oven_opened_since(self, milestone: str) -> bool:
        """The oven door has been seen open at or after the step `milestone` latched."""
        return self._oven_open_step is not None and self._oven_open_step >= self.latch_step[milestone]

    def _knobs_up_in_order(self) -> bool:
        if len(self._up) != len(KNOBS):
            return False
        return self.knob_order is None or tuple(self._up) == self.knob_order

    def _knobs_down_in_reverse(self) -> bool:
        if len(self._down) != len(KNOBS):
            return False
        expected = self.knob_order or self._first_bake_order
        return tuple(self._down) == tuple(reversed(expected))

    def _count_opens(self, state: Mapping) -> None:
        now = set(state.get("open", ())) & set(self.storage_ids)
        if self._has("ingredients_out") and not self._has("ingredients_restored"):
            opened = now - self._prev_open
            self.opens_during_restore += len(opened)
            legal = {self.homes[RECIPE_CARD]} | {
                self.homes[name] for name in INGREDIENTS if self._outstanding(state, name)
            }
            self.wrong_opens += sum(1 for fixture in opened if fixture not in legal)
        self._prev_open = now

    def _outstanding(self, state: Mapping, ingredient: str) -> bool:
        """Still outside its home and not mixed into the food, so its home is a correct opening."""
        home = self.homes[ingredient]
        pieces = PIECES.get(ingredient, (ingredient,))
        return any(p not in self.mixed and not _inside(state, p, home) for p in pieces)

    # ---------- checks ----------
    def _in_storage(self, state: Mapping, obj: str) -> bool:
        return bool(_members(state, "inside", obj) & set(self.storage_ids))

    def _storage_closed(self, state: Mapping) -> bool:
        return not any(_open(state, fixture) for fixture in self.storage_ids)

    def _home_and_closed(self, state: Mapping, names: Sequence[str]) -> bool:
        for name in names:
            home = self.homes[name]
            if not _inside(state, name, home) or _open(state, home):
                return False
        return True

    def _hand_away(self, state: Mapping, names: Sequence[str]) -> bool:
        return not any(_near(state, name) for name in names)

    def _pan_on_counter(self, state: Mapping) -> bool:
        return (
            _contact(state, TART_PAN, COUNTER)
            and not _inside(state, TART_PAN, TOASTER_OVEN)
            and not _inside(state, TART_PAN, DISHWASHER)
        )

    def _pan_in_closed_oven(self, state: Mapping) -> bool:
        return _inside(state, TART_PAN, TOASTER_OVEN) and not _open(state, TOASTER_OVEN)

    def _butter_in(self, state: Mapping, vessel: str) -> set[str]:
        """Butter pieces in the vessel that have not been mixed into anything yet."""
        return {p for p in PIECES["butter"] if p not in self.mixed and _inside(state, p, vessel)}

    def _poured(self, state: Mapping, ingredients: Sequence[str], vessel: str) -> bool:
        return all(
            _grains(state, name, vessel) >= GRAINS_IN
            and _grains(state, name, "source") >= GRAINS_LEFT
            and _contact(state, name, COUNTER)
            for name in ingredients
        )

    def _recipe_stowed(self, state: Mapping) -> bool:
        return (
            self._card_left
            and self._home_and_closed(state, (RECIPE_CARD,))
            and self._hand_away(state, (RECIPE_CARD,))
        )

    def _tools_out(self, state: Mapping) -> bool:
        for name in TOOLS:
            home = self.homes[name]
            if _inside(state, name, home) or _open(state, home):
                return False
        return True

    def _ingredients_out(self, state: Mapping) -> bool:
        # the tools come out first: after this latch, opening a tool's home is a wrong open
        if not self._has("tools_out") or not self._storage_closed(state):
            return False
        objects = [p for name in INGREDIENTS for p in PIECES.get(name, (name,))]
        return not any(self._in_storage(state, obj) for obj in objects)

    def _cut(self, state: Mapping, name: str) -> bool:
        return bool(state.get("cut", {}).get(name)) and float(
            state.get("half_gap", {}).get(name, 0.0)
        ) >= HALF_GAP

    def _crust_mixed(self, state: Mapping) -> bool:
        return (
            self._has("butter_cut")
            and self._poured(state, ("flour", "sugar"), BOWL)
            and len(self._butter_in(state, BOWL)) == 1
            and _contact(state, WHISK, BOWL)
        )

    def _crust_in_pan(self, state: Mapping) -> bool:
        return self._has("crust_mixed") and _contact(state, BOWL, TART_PAN) and self._pan_on_counter(state)

    def _crust_loaded(self, state: Mapping) -> bool:
        return (
            self._has("crust_in_pan")
            and self._oven_opened_since("crust_in_pan")
            and self._pan_in_closed_oven(state)
        )

    def _crust_baked(self, state: Mapping) -> bool:
        return self._has("crust_loaded") and self._pan_in_closed_oven(state) and self._knobs_up_in_order()

    def _knobs_zeroed(self, state: Mapping) -> bool:
        return self._has("crust_baked") and self._knobs_down_in_reverse()

    def _crust_out(self, state: Mapping) -> bool:
        return (
            self._has("knobs_zeroed")
            and self._oven_opened_since("knobs_zeroed")
            and self._pan_on_counter(state)
            and not _open(state, TOASTER_OVEN)
        )

    def _curd_mixed(self, state: Mapping) -> bool:
        return (
            self._has("butter_cut", "lemon_cut")
            and self._poured(state, ("egg", "sugar"), SAUCEPAN)
            and all(_inside(state, p, SAUCEPAN) for p in PIECES["lemon"])
            and len(self._butter_in(state, SAUCEPAN)) == 1
            and _contact(state, WHISK, SAUCEPAN)
        )

    def _curd_started(self, state: Mapping) -> bool:
        return self._has("curd_mixed") and _contact(state, SAUCEPAN, STOVE)

    def _tart_filled(self, state: Mapping) -> bool:
        return (
            self._has("curd_started", "crust_out")
            and _contact(state, SAUCEPAN, TART_PAN)
            and self._pan_on_counter(state)
        )

    def _tart_loaded(self, state: Mapping) -> bool:
        # the pan left the oven after the first bake: crust_out comes before tart_filled
        return (
            self._has("tart_filled")
            and self._oven_opened_since("tart_filled")
            and self._pan_in_closed_oven(state)
        )

    def _tart_baked(self, state: Mapping) -> bool:
        # the same order as the first bake, also when no order was drawn
        return (
            self._has("tart_loaded", "knobs_zeroed")
            and self._pan_in_closed_oven(state)
            and self._knobs_up_in_order()
            and tuple(self._up) == self._first_bake_order
        )

    def _knobs_zeroed_again(self, state: Mapping) -> bool:
        return self._has("tart_baked") and self._knobs_down_in_reverse()

    def _tart_out(self, state: Mapping) -> bool:
        return (
            self._has("knobs_zeroed_again")
            and self._oven_opened_since("knobs_zeroed_again")
            and self._pan_on_counter(state)
            and not _open(state, TOASTER_OVEN)
        )

    def _ingredients_restored(self, state: Mapping) -> bool:
        return (
            self._has("tart_out")
            and self._home_and_closed(state, CONTAINERS)
            and self._hand_away(state, CONTAINERS)
        )

    def _tools_washed(self, state: Mapping) -> bool:
        return (
            self._has("ingredients_restored")
            and all(_inside(state, name, DISHWASHER) for name in TOOLS)
            and not _open(state, DISHWASHER)
            and self._hand_away(state, TOOLS)
        )

    def _tools_restored(self, state: Mapping) -> bool:
        return (
            self._has("tools_washed")
            and self._home_and_closed(state, TOOLS)
            and self._hand_away(state, TOOLS)
        )


def _track(sequence: list[str], name: str, present: bool) -> None:
    """Keep `sequence` as the knobs that satisfy a condition, in the order they came to."""
    if present and name not in sequence:
        sequence.append(name)
    elif not present and name in sequence:
        sequence.remove(name)

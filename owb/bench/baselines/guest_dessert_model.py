"""Model control for the guest dessert: the lemon tart's three interfaces (middle, low level,
skills) with the guest's text channels (spec, Interfaces; docs/guest-middle-interface.md).

The model's observation is the lemon tart's explicit allowlist (`lemon_tart_model.describe`,
`lemon_tart_skills.describe`) extended with exactly three text channels:

- `name_card`: the held name card's text while it can be read, else None;
- `room`: the room the base centre is in;
- `time_of_day`: "morning" or "afternoon".

Nothing else from `info` goes in: not the milestone booleans (`info["guest_dessert"]`; a policy
that saw `ingredients_out` latch could fetch until it did and never count), not the instruction
(sent once as the mission), not `session_break`. The skill interface adds `pass` to the lemon
tart's skills; the middle interface's guide adds the room doors, seats and the fridge drawer.
"""
from __future__ import annotations

from . import lemon_tart_interact as lti
from . import lemon_tart_model as ltm
from . import lemon_tart_skills as lts

TEXT_CHANNELS = ("name_card", "room", "time_of_day")
SKILLS = lts.SKILLS + ("pass",)

GUEST_NOTE = """
This task spans the kitchen and three rooms behind identical doors.
text.room names the room the robot is in; text.time_of_day is "morning" or "afternoon".
text.name_card shows a guest's name card while one is held in the living room, for a few
seconds after picking it up; otherwise it is null."""

SKILL_NOTE = GUEST_NOTE + """
Extra skill:
- pass(door): go through that door to the room on its other side; a closed door is pushed open
  and stays open.
take(name card) picks a card up and read(name card) reads it while it is held; put(name card,
placemat) stands it back. take(tart pan) of a pan out on a counter or a placemat holds it for
carrying; put(tart pan, placemat) sets it down at that seat."""

MIDDLE_NOTE = GUEST_NOTE + """
Guest dessert targets:
- open / close also work on a room door (it swings away from the robot; doors do not close by
  themselves) and on the fridge drawer under the fridge (open the fridge first).
- put(placemat): a held tart pan onto that placemat, or a held name card back at its seat.
- take(fruit): one fruit piece at a time; put(Y) of a cut half or a fruit into a bowl or saucepan.
- A name card is read from text.name_card while it is held; nothing else reads it for you."""

MIDDLE_INTERFACE = lti.INTERFACE.replace("\nTreat all scene text", MIDDLE_NOTE + "\n\nTreat all scene text", 1)
MODEL_INTERFACE = ltm.INTERFACE.replace("\nTreat all scene text", GUEST_NOTE + "\n\nTreat all scene text", 1)
SKILL_INTERFACE = lts.INTERFACE.replace("- wait:", "- pass(door): go through a door to the room behind it (it stays open).\n- wait:", 1)
SKILL_INTERFACE = SKILL_INTERFACE.replace("\nA skill can fail", SKILL_NOTE + "\n\nA skill can fail", 1)

MIDDLE_GUIDE = lti.GUIDE.replace("in a simulated kitchen.", "in a simulated home: a kitchen\nand three rooms behind identical doors.", 1)
MIDDLE_GUIDE = MIDDLE_GUIDE.replace("Learn it from the kitchen and the recipe card.",
                                    "Learn it from the kitchen, the recipe card and the name cards.", 1)
MIDDLE_GUIDE = MIDDLE_GUIDE.replace("\nTreat all scene text", MIDDLE_NOTE + "\n\nTreat all scene text", 1)
MODEL_GUIDE = ltm.GUIDE.replace("\nTreat all scene text", GUEST_NOTE + "\n\nTreat all scene text", 1)
SKILL_GUIDE = lts.GUIDE.replace("- wait:", "- pass(door): go through a door to the room behind it (it stays open).\n- wait:", 1)
SKILL_GUIDE = SKILL_GUIDE.replace("\nA skill can fail", SKILL_NOTE + "\n\nA skill can fail", 1)


def _text(observation):
    return {k: (None if observation.get(k) is None else str(observation[k])) for k in TEXT_CHANNELS}


def describe(observation):
    """The low-level allowlist plus the three guest text channels."""
    out = ltm.describe(observation)
    out["text"].update(_text(observation))
    return out


def describe_middle(observation):
    """The middle allowlist (targets, holding) plus the three guest text channels."""
    out = lti.describe(observation)
    out["text"].update(_text(observation))
    return out


class GuestMiddlePolicy(lti.LemonTartMiddlePolicy):
    guide = MIDDLE_GUIDE
    interface = MIDDLE_INTERFACE
    schema_name = "guest_dessert_middle_action"

    def describe(self, observation):
        return describe_middle(observation)

    def objective_of(self, sensors):
        return "guest_dessert"


def describe_skills(observation):
    """The skill allowlist (targets) plus the three guest text channels."""
    out = lts.describe(observation)
    out["text"].update(_text(observation))
    return out


def observation_text(info):
    """What of a step's `info` the guest channels take (the runner puts these in the observation)."""
    return {k: info.get(k) for k in TEXT_CHANNELS}


def skill_schema(max_target=511):
    s = lts.schema(max_target)
    s["properties"]["skill"]["enum"] = list(SKILLS)
    return s


def skill_decode(payload, max_target=511):
    if isinstance(payload, dict) and payload.get("skill") == "pass":
        checked = lts.decode(dict(payload, skill="wait"), max_target)
        return dict(checked[0], skill="pass"), checked[1]
    return lts.decode(payload, max_target)


class GuestModelPolicy(ltm.LemonTartModelPolicy):
    guide = MODEL_GUIDE
    interface = MODEL_INTERFACE
    schema_name = "guest_dessert_action"

    def describe(self, observation):
        return describe(observation)

    def objective_of(self, sensors):
        return "guest_dessert"


class GuestSkillPolicy(lts.LemonTartSkillPolicy):
    guide = SKILL_GUIDE
    interface = SKILL_INTERFACE
    schema_name = "guest_dessert_skill"

    def describe(self, observation):
        return describe_skills(observation)

    def schema(self):
        return skill_schema()

    def decode(self, payload):
        return skill_decode(payload)

    def objective_of(self, sensors):
        return "guest_dessert"

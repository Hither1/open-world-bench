"""SASH, Lumine 2's two-timescale context memory (LumineResearch/Lumine2 @ cebe9b4, arXiv 2612.02332).

Lumine 2 is a 9B keyboard-and-mouse model; its memory is how the server builds the context,
not a separate store. Ported here as it is released (`server/sash/protocol/reasoning_history.py`,
`server/sash/server.py`, `client/prompts/modes/reasoning.en.txt`):

    episodic history  every decision whose thought is non-empty becomes a round: the observation
                      shown (its frame and sensors), the thought and the action. The newest
                      `rounds` (15) are kept, oldest dropped first (`ReasoningHistory.append_turn`)
    recent history    every decision without a thought appends its observation and action; a new
                      round clears it ("sawtooth reset"); it slides to the newest `window` - 1
                      completed turns (`--action-window-frames 120` counts the current frame)
    adaptive thinking the model leaves the thought empty unless it needs one (the released
                      Adaptive Thinking rules, quoted in THINKING)
    forced thinking   on a decision whose `force` - 1 predecessors had no thought, a thought is
                      required (`_should_force_thinking`, `--force-thinking-steps 120`)
    instruction       the released reasoning-mode text that tells the model how to read the two
                      histories (REASONING_HISTORY), with "200 ms apart" replaced by "one per
                      decision"

Changed, and why:
    - The actor is OWB's per-decision agent on the actor's model, not Lumine 2's weights: the
      arm compares memory, not models, and every arm keeps one interface (sensors and frame
      in, one primitive action out). Lumine 2 forces thinking by sampling <|thought_start|>;
      here the forced decision is told that a thought is required, and whether it complied is
      logged (`forced`, `forced_ignored`).
    - SASH's histories replace OWB's six-step `recent_history` in the decision's JSON input
      (`recent_history`, `episodic_history`), since they are this method's memory. Each round's
      frame is attached as an image before the current frame (MDB_SASH_IMAGES=rounds, the
      default). Recent turns are text, as in OWB's history (sensors and action), because 119
      frames per call is not affordable through `codex exec`; MDB_SASH_IMAGES=all attaches
      them too, and =none attaches no memory frames.
    - A turn's sensors are the policy's `history_keys` (as in OWB's history), and its decision
      number is shown, since decisions here are not a fixed 200 ms apart.

Settings (environment): MDB_SASH_ROUNDS (15), MDB_SASH_WINDOW (120), MDB_SASH_FORCE (120;
<= 0 disables), MDB_SASH_IMAGES (rounds | all | none).
"""
from __future__ import annotations

import json
import os
import re
from collections import deque
from typing import Any

from .policy import Method, Step, Task

SOURCE = "LumineResearch/Lumine2@cebe9b4 (server/sash/protocol/reasoning_history.py)"

THINK = re.compile(r"Return your reasoning as thought, then")
THINK_ADAPTIVE = ("Return thought only when the Adaptive Thinking rules below call for it (an "
                  "empty string otherwise), then")

#: client/prompts/games/*_en.txt, "2. Adaptive Thinking mode", with "image" for the frame.
THINKING = """Operating mode: Adaptive Thinking
- Output actions only by default: leave thought empty.
- Output reasoning only when the situation changes significantly, the previous strategy no longer applies, or you need to reassess the objective or adjust your tactics.
- If the previous strategy still applies, the objective has not changed, and the image provides no significant new information, output actions directly without reasoning.
- Whenever you output reasoning, you must also output actions."""

#: client/prompts/modes/reasoning.en.txt, "**Reasoning history**", for this input.
REASONING_HISTORY = """Reasoning history (`episodic_history`)
Up to {rounds} previous reasoning rounds follow in chronological order, from oldest to newest. Each round contains the images, actions, and reasoning from that time. Intermediate frames with actions only and no reasoning are omitted, so these rounds may be separated by multiple frames and do not form a continuous history. Their information may be outdated; use it only as a reference.
The most recent reasoning round represents the current plan; continue following it by default. It is followed by consecutive execution frames (`recent_history`), one per decision. Use the latest image to assess progress: if the plan remains applicable and is unfinished, continue executing it; if it is complete or the latest observation shows it no longer applies, replan."""

IMAGES = {"rounds": "Images: one per reasoning round that has `image` set, in order (its number), then the current frame, which is always the last image.",
          "all": "Images: one per reasoning round and per recent turn that has `image` set, in order (its number), then the current frame, which is always the last image.",
          "none": ""}

FORCED = "This decision requires reasoning: write a non-empty thought."


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


class Sash(Method):
    name, source, max_steps = "sash", SOURCE, None     # no task boundaries: one context
    keeps_frames = True

    def __init__(self, model: str, *, rounds: int | None = None, window: int | None = None,
                 force: int | None = None, images: str | None = None) -> None:
        self.rounds = _int("MDB_SASH_ROUNDS", 15) if rounds is None else rounds
        self.window = _int("MDB_SASH_WINDOW", 120) if window is None else window
        self.force = _int("MDB_SASH_FORCE", 120) if force is None else force
        self.image_mode = images or os.environ.get("MDB_SASH_IMAGES", "rounds")
        if self.image_mode not in IMAGES or self.rounds < 0 or self.window < 1:
            raise ValueError(f"bad SASH settings: rounds={self.rounds} window={self.window} "
                             f"images={self.image_mode}")
        self.episodic: deque[Step] = deque(maxlen=self.rounds or None)
        self.recent: list[Step] = []
        self.since_thought = 0            # completed turns since the last thought
        self.forced_now = False
        self.counts = dict(turns=0, thoughts=0, forced=0, forced_ignored=0, dropped_rounds=0,
                           slid_turns=0)
        self.max_recent = 0

    # -- the prompt ---------------------------------------------------------------------------
    def adapt_guide(self, guide: str) -> str:
        new, n = THINK.subn(THINK_ADAPTIVE, guide)
        if n != 1:
            raise RuntimeError("SASH: the guide's thought sentence was not found")
        return new

    def context(self, task: Task, sensors: dict[str, Any]) -> tuple[str, str]:
        self.forced_now = self.force > 0 and self.since_thought >= self.force - 1
        parts = [THINKING, REASONING_HISTORY.format(rounds=self.rounds), IMAGES[self.image_mode]]
        if self.forced_now:
            parts.append(FORCED)
        return "\n\n".join(p for p in parts if p), ""

    def _turn(self, step: Step, image: int | None, thought: bool) -> dict[str, Any]:
        keys = getattr(self, "history_keys", ("text", "proprio"))
        turn: dict[str, Any] = dict(decision=step.decision,
                                    observation={k: step.observation[k] for k in keys
                                                 if k in step.observation})
        if thought:
            turn["thought"] = step.thought
        turn["action"] = step.action
        if image is not None:
            turn["image"] = image
        return turn

    def _pictured(self) -> list[Step]:
        if self.image_mode == "none":
            return []
        steps = list(self.episodic) + (self.recent if self.image_mode == "all" else [])
        return [s for s in steps if s.frame is not None]

    def payload(self, task: Task, payload: dict[str, Any]) -> dict[str, Any]:
        number = {id(s): i for i, s in enumerate(self._pictured(), 1)}
        return dict(payload,
                    episodic_history=[self._turn(s, number.get(id(s)), True) for s in self.episodic],
                    recent_history=[self._turn(s, number.get(id(s)), False) for s in self.recent])

    def images(self, task: Task) -> list[bytes]:
        return [s.frame for s in self._pictured()]

    # -- the update, once the turn is complete (ReasoningHistory.append_turn) ----------------
    def after_decision(self, task: Task, step: Step) -> None:
        thought = bool(step.thought.strip())
        self.counts["turns"] += 1
        if self.forced_now:
            self.counts["forced"] += 1
            self.counts["forced_ignored"] += int(not thought)
        if thought:
            self.counts["thoughts"] += 1
            if self.rounds:
                if len(self.episodic) == self.rounds:
                    self.counts["dropped_rounds"] += 1
                self.episodic.append(step)
            for s in self.recent:
                s.frame = None
            self.recent = []
            self.since_thought = 0
        else:
            self.recent.append(step)
            self.since_thought += 1
            excess = len(self.recent) - (self.window - 1)
            if excess > 0:                                   # _slide_action_window
                for s in self.recent[:excess]:
                    s.frame = None
                del self.recent[:excess]
                self.counts["slid_turns"] += excess
            if self.image_mode != "all":
                step.frame = None
        self.max_recent = max(self.max_recent, len(self.recent))
        with open(self.out / "sash.jsonl", "a") as f:
            f.write(json.dumps(dict(decision=step.decision, thought=thought,
                                    forced=self.forced_now, rounds=len(self.episodic),
                                    recent=len(self.recent))) + "\n")
        self.forced_now = False

    def state(self) -> dict[str, Any]:
        return dict(settings=dict(rounds=self.rounds, window=self.window, force=self.force,
                                  images=self.image_mode),
                    **self.counts, max_recent=self.max_recent,
                    rounds_kept=[dict(decision=s.decision, thought=s.thought[:500])
                                 for s in self.episodic])


METHOD = Sash

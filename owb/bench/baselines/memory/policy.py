"""Env-agnostic per-decision memory wrapper on top of OWB's memory-free :class:`ModelPolicy`.

Every published hook-based memory baseline (``none``, ``dc``, ``ace``, ``rbank``, ``amem``,
``mem0``, ``sash``, ``mirix``) subclasses :class:`Method` and runs through
:func:`native_policy` on any OWB environment policy (Redpine Patrol, Rivetcliff Freight,
Sparshoal Survey, Lemon Tart, Guest Dessert) with the exact same loop:

- Adds a ``thought`` reasoning field before the environment's action fields (no self-edited
  memory note).
- Tracks visible task boundaries from ``objective_of(sensors)``, optional ``progress_marker``,
  or ``Method.max_steps``.
- Injects memory context via ``context()``, ``payload()``, and ``images()``, and runs
  ``after_decision()`` / ``end_task()`` hooks after outcomes are observed.
- Refuses malformed actions without ending the episode (spending one decision and reporting
  ``last_action_refused`` on the next turn).
"""
from __future__ import annotations

import base64
import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..model_policy import first_sentence

THOUGHT_CHARS = 4000
THOUGHT_NOTE = "Return your reasoning as thought, then the action fields defined above."
REFUSED_NOTE = ("An action that breaks these rules is refused: nothing is executed, the decision "
                "is spent, and the next request's last_action_refused says why.")


@dataclass
class Step:
    decision: int
    objective: str
    observation: dict[str, Any]          # the allowlisted sensors the actor was shown
    thought: str
    action: dict[str, Any]               # the actor's JSON action, without thought
    result_text: str | None = None       # the observation text after the action ran
    frame: bytes | None = None           # the PNG shown, kept only for `Method.keeps_frames`

    def obs_text(self) -> str:
        o = self.observation
        p = o.get("proprio") if isinstance(o.get("proprio"), dict) else {}
        pos = ", ".join(f"{k}={p[k]}" for k in ("x", "y", "z", "yaw", "base_odometry") if k in p)
        inv = ", ".join(f"{i.get('item_name')}x{i.get('count', i.get('quantity', ''))}"
                        for i in o.get("inventory") or [])
        if "text" in o:
            raw_text = o["text"]
            text = json.dumps(raw_text, allow_nan=False) if isinstance(raw_text, dict) else str(raw_text)
        else:
            text = " ".join(str(o[k]) for k in ("instruction", "local_text") if k in o)
        return "\n".join(s for s in (text, f"position: {pos}" if pos else "",
                                     f"inventory: {inv}" if inv else "") if s)

    def action_text(self) -> str:
        a = self.action
        keep = {k: a[k] for k in ("command", "skill", "target", "destination", "direction",
                                  "option", "move", "turn", "look", "buttons", "swap", "click",
                                  "base", "gripper", "repeat") if k in a}
        for k in ("vector", "slot", "ingredients", "arm_move", "arm_rotate", "torso"):
            if k in a and (a.get("command") in ("drag", "eat", "equip", "cook") or "gripper" in a):
                keep[k] = a[k]
        return json.dumps(keep)


@dataclass
class Task:
    index: int
    mission: str
    objective: str
    steps: list[Step] = field(default_factory=list)
    next_objective: str | None = None    # set when the objective changed (the task was done)
    end: str = "open"                    # 'objective_changed' | 'progress' | 'step_limit' | 'open'

    @property
    def advanced(self) -> bool:
        return self.end in ("objective_changed", "progress")

    def query(self) -> str:
        return f"{self.mission}\nCurrent objective: {self.objective}"


class Method:
    """A published memory method on the per-decision actor.

    Subclasses set ``name``, ``source``, ``max_steps`` and override only the hooks they need.
    """
    name = "none"
    source = ""
    max_steps: int | None = None
    keeps_frames = False                 # set Step.frame (the PNG the actor saw) on each step

    def bind(self, out: Path, shim: Any) -> None:
        self.out, self.shim = Path(out), shim

    def llm_label(self, label: str) -> None:
        if getattr(self, "shim", None) is not None:
            self.shim.label = f"{self.name}.{label}"

    def start_task(self, task: Task) -> None: ...

    def context(self, task: Task, sensors: dict[str, Any]) -> tuple[str, str]:
        """(text added to the system instructions, text put before the observation)."""
        return "", ""

    def adapt_guide(self, guide: str) -> str:
        """The actor's guide as this method's agent is told to answer (default: unchanged)."""
        return guide

    def payload(self, task: Task, payload: dict[str, Any]) -> dict[str, Any]:
        """The decision's JSON input; context-memory methods (SASH) replace ``recent_history`` here."""
        return payload

    def images(self, task: Task) -> list[bytes]:
        """PNG frames from memory, attached before the current frame (default: none)."""
        return []

    def after_decision(self, task: Task, step: Step) -> None:
        """Called once the step's outcome is observed (``step.result_text``), before the next prompt."""

    def end_task(self, task: Task) -> dict[str, Any] | None:
        return None

    def state(self) -> dict[str, Any]:
        return {}


def native_policy(base: type, method: Method, out: Path) -> type:
    """Wrap any memory-free OWB :class:`ModelPolicy` subclass ``base`` with ``method``."""
    guide = method.adapt_guide(base.guide.rstrip() + "\n" + THOUGHT_NOTE + "\n" + REFUSED_NOTE)

    class NativePolicy(base):
        def __init__(self, client, **kw):
            super().__init__(client, **kw)
            self.guide = guide
            self.method = method
            method.agent_guide = guide
            method.history_keys = getattr(self, "history_keys", ("text", "proprio"))
            self.out = Path(out)
            self.task: Task | None = None
            self.tasks = 0
            self.updates: list[dict[str, Any]] = []
            self.progress_marker: Any = None
            self._marker: Any = None
            self._refused: str | None = None
            self.refused = 0

        def objective_of(self, sensors):
            if hasattr(super(), "objective_of"):
                return super().objective_of(sensors)
            return first_sentence(str(sensors.get("text", "")))[0]

        def text_of(self, sensors):
            if hasattr(super(), "text_of"):
                return super().text_of(sensors)
            text = sensors.get("text", "")
            return json.dumps(text, allow_nan=False) if isinstance(text, dict) else str(text)

        # -- the action contract: base schema + `thought` -----------------------------------
        def schema(self):
            s = super().schema()
            props = {"thought": dict(type="string", maxLength=THOUGHT_CHARS), **s["properties"]}
            return dict(s, properties=props, required=list(props))

        def decode(self, payload):
            if not isinstance(payload, dict) or "thought" not in payload or not isinstance(payload["thought"], str):
                raise ValueError("Unexpected model action fields")
            if len(payload["thought"]) > THOUGHT_CHARS:
                raise ValueError("Invalid thought")
            rest = {k: v for k, v in payload.items() if k != "thought"}
            return super().decode(rest)

        # -- tasks --------------------------------------------------------------------------
        def _log(self, kind: str, **rec: Any) -> None:
            with open(self.out / "updates.jsonl", "a") as f:
                f.write(json.dumps(dict(kind=kind, decision=self.calls, **rec), default=str) + "\n")

        def _end(self, why: str, next_objective: str | None) -> None:
            task = self.task
            task.end, task.next_objective = why, next_objective
            t = time.monotonic()
            try:
                info = self.method.end_task(task)
            except Exception as e:  # noqa: BLE001 - a failed update must not end the episode
                info = {"error": f"{type(e).__name__}: {e}"}
            if info is not None:
                rec = {k: v for k, v in info.items() if k not in ("kind", "decision")}
                rec.update(task=task.index, end=why, steps=len(task.steps),
                           seconds=round(time.monotonic() - t, 1))
                self._log("end_task", **rec)
            self._save_state()

        def _start(self, mission: str, objective: str) -> None:
            self.tasks += 1
            self.task = Task(self.tasks, mission, objective)
            t = time.monotonic()
            try:
                info = self.method.start_task(self.task)
            except Exception as e:  # noqa: BLE001
                info = {"error": f"{type(e).__name__}: {e}"}
            if info:
                rec = {k: v for k, v in info.items() if k not in ("kind", "decision")}
                rec.update(task=self.tasks, objective=objective,
                           seconds=round(time.monotonic() - t, 1))
                self._log("start_task", **rec)

        def _save_state(self) -> None:
            try:
                (self.out / "state.json").write_text(json.dumps(self.method.state(), indent=1,
                                                                default=str) + "\n")
            except Exception:  # noqa: BLE001
                pass

        def _track(self, sensors: dict[str, Any], mission: str) -> None:
            objective = self.objective_of(sensors)
            task = self.task
            if task is not None and task.steps and task.steps[-1].result_text is None:
                task.steps[-1].result_text = self.text_of(sensors)
                t = time.monotonic()
                try:
                    self.method.after_decision(task, task.steps[-1])
                except Exception as e:  # noqa: BLE001
                    self._log("after_decision_error", error=f"{type(e).__name__}: {e}")
                if time.monotonic() - t > 1:
                    self._log("after_decision", step=task.steps[-1].decision,
                              seconds=round(time.monotonic() - t, 1))
            if task is None:
                self._start(mission, objective)
            elif objective != task.objective:
                self._end("objective_changed", objective)
                self._start(mission, objective)
            elif self.progress_marker != self._marker and task.steps:
                self._end("progress", objective)
                self._start(mission, objective)
            elif self.method.max_steps and len(task.steps) >= self.method.max_steps:
                self._end("step_limit", None)
                self._start(mission, objective)
            self._marker = self.progress_marker

        # -- one decision -------------------------------------------------------------------
        def decide(self, observation, mission):
            from PIL import Image
            if self.calls >= self.max_calls:
                raise RuntimeError("Model decision budget exhausted")
            sensors = self.describe(observation)
            self._track(sensors, mission)
            payload = dict(mission=mission, decision=self.calls + 1, decision_budget=self.max_calls,
                           observation=sensors, recent_history=list(self.history))
            if getattr(self, "initial_clues", ""):
                payload["initial_clues"] = self.initial_clues
            if self._refused:
                payload["last_action_refused"], self._refused = self._refused, None
            try:
                system, prefix = self.method.context(self.task, sensors)
                payload = self.method.payload(self.task, payload)
                extra = list(self.method.images(self.task))
            except Exception as e:  # noqa: BLE001
                system, prefix, extra = "", "", []
                self._log("context_error", error=f"{type(e).__name__}: {e}")
            text = json.dumps(payload, allow_nan=False)
            if prefix:
                text = prefix + "\n\n" + text
            buffer = io.BytesIO()
            Image.fromarray(observation["rgb"]).save(buffer, format="PNG")
            self.last_request = dict(payload, method=self.method.name,
                                     method_system=system, method_prefix=prefix,
                                     **({"method_images": len(extra)} if extra else {}))
            self.last_response = None
            self.calls += 1
            start = time.monotonic()
            response = self.client.responses.create(
                model=self.model, instructions=self.guide + ("\n\n" + system if system else ""),
                input=[dict(role="user", content=[
                    dict(type="input_text", text=text),
                    *(dict(type="input_image", detail="high", image_url="data:image/png;base64,"
                           + base64.b64encode(png).decode()) for png in extra + [buffer.getvalue()])])],
                reasoning=dict(effort=self.effort),
                text=dict(format=dict(type="json_schema", name=self.schema_name, strict=True,
                                      schema=self.schema())),
                max_output_tokens=4096, store=False)
            usage = response.usage.model_dump() if response.usage else {}
            self.input_tokens += int(usage.get("total_input_tokens", usage.get("input_tokens", 0)))
            self.output_tokens += int(usage.get("output_tokens", 0))
            self.last_response = dict(response_id=response.id, model=response.model,
                                      status=response.status, usage=usage,
                                      latency_seconds=time.monotonic() - start,
                                      output_text=response.output_text)
            if response.status != "completed":
                raise RuntimeError("Model response incomplete")
            keys = getattr(self, "history_keys", ("text", "proprio"))
            try:
                result = json.loads(response.output_text)
                action, repeat = self.decode(result)
            except (ValueError, TypeError, KeyError) as e:
                # refused: no step (repeat 0), the decision is spent, the next request says why
                self.refused += 1
                self._refused = f"Invalid action, nothing executed: {e}"
                self._log("refused", reason=str(e), output=str(response.output_text)[:500])
                self.history.append(dict(observation={k: sensors[k] for k in keys if k in sensors},
                                         action={"refused": str(e)}))
                return None, 0
            act = {k: v for k, v in result.items() if k != "thought"}
            self.history.append(dict(observation={k: sensors[k] for k in keys if k in sensors},
                                     action=act))
            step = Step(self.calls, self.task.objective, sensors, str(result.get("thought", "")), act,
                        frame=buffer.getvalue() if self.method.keeps_frames else None)
            self.task.steps.append(step)
            return action, repeat

    NativePolicy.__name__ = f"Native{method.name.capitalize()}{base.__name__}"
    return NativePolicy

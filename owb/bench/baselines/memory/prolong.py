"""PRO-LONG (Fox et al. 2026; arXiv:2607.20064) as a uniform baseline across all OWB envs.

PRO-LONG is a coding-agent harness: a CLI running inside a bubblewrap sandbox with a
persistent ``/workspace``, an append-only episode log of executed plan entries and
observations, and batched plans of up to ``action_cap`` entries per agent call. Its memory
is that log plus workspace files the agent keeps.

This wrapper drives OWB's PRO-LONG port (:mod:`owb.bench.baselines.prolong`) through any
environment runner (Redpine Patrol, Rivetcliff Freight, Sparshoal Survey, Lemon Tart, Guest Dessert) under the same
decision/action/wall budgets and replay verification as every other baseline:

- One executed plan entry counts as one decision; agent calls are logged separately in
  ``native-<episode>/prolong.json``.
- Remaining queued entries are discarded with ``[PLAN STOPPED]`` when the visible objective
  or ``progress_marker`` changes.
- Works identically on any memory-free :class:`ModelPolicy` subclass via ``base.interface``,
  ``base.neutral_entry``, ``base.schema()``, and ``base.decode()``.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

from ..model_policy import first_sentence

SOURCE_PROLONG = ("PRO-LONG (github.com/alexisfox7/PRO-LONG, arXiv:2607.20064) as ported by OWB "
                  "(owb/bench/baselines/prolong.py)")
STOPPED = "were discarded (milestone completed, episode end or action budget)"
BUDGET_NOTE = ("\n\nThe episode ends after {budget} decisions. Each entry the runner executes is one "
               "decision, whatever its repeat count; the log headers show the decisions used.")
CALL_HEADROOM = 4


class EnvRef:
    """Tracks primitive steps executed on the episode environment for PRO-LONG log headers."""

    def __init__(self) -> None:
        self.env = None
        self.base: int | None = None

    def attach(self, env: Any) -> Any:
        if self.env is None:
            self.env = env
        return env

    def wrap(self, make_env: Callable) -> Callable:
        def make(*args, **kwargs):
            return self.attach(make_env(*args, **kwargs))
        return make

    def steps(self) -> int:
        if self.env is None:
            raise RuntimeError("EnvRef: no env was attached")
        raw = getattr(self.env, "steps", None)
        if raw is None:
            # RoboCasa environments count control steps on `env.timestep` or `env.sim`
            raw = int(getattr(self.env, "timestep", 0))
        if self.base is None:
            self.base = int(raw)
        return int(raw) - self.base


def _with_base_python(sandbox) -> None:
    base = Path(sys.base_prefix).resolve()
    if base != Path(sys.prefix).resolve() and base not in sandbox.read_only:
        sandbox.read_only = tuple(sandbox.read_only) + (base,)


def prolong_policy(base: type, out: Path, *, backend_factory: Callable[[], Any],
                   env_ref: EnvRef, retries: Path | None, action_cap: int = 20,
                   waits: tuple[float, ...] | None = None) -> type:
    """Wrap any memory-free OWB :class:`ModelPolicy` subclass ``base`` with PRO-LONG."""
    from ..codex_policy import CodexPolicyError
    from ..prolong import ProLongError, ProLongPolicy
    from .shim import WAITS, retrying

    waits = WAITS if waits is None else waits
    out = Path(out)

    class Inner(ProLongPolicy):
        """PRO-LONG harness with runner notes appended and prompt held across retries."""
        notes = ""

        def __init__(self, *a, **kw):
            self._held = None
            super().__init__(*a, **kw)

        def _system_prompt(self):
            return super()._system_prompt().rstrip() + (self.notes or "")

        def _prompt(self):
            if self._held is None:
                self._held = super()._prompt()
            return self._held

        def plan(self):
            entries = super().plan()
            self._held = None
            return entries

    class NativeProLong(base):
        live: list["NativeProLong"] = []

        def __init__(self, client, **kw):
            super().__init__(client, **kw)
            self.harness: Any = None
            self.queue: list[tuple[Any, int, dict[str, Any], int, int, int]] = []
            self.served: tuple[dict[str, Any], int, int, int, int] | None = None
            self.empty_plans = 0
            self._logged = False
            self.out = out
            self._objective: str | None = None
            self.progress_marker: Any = None
            self._marker: Any = None
            NativeProLong.live.append(self)

        def _start(self, mission: str) -> None:
            if not self.guide.startswith(base.guide):
                raise RuntimeError("the runner changed the guide in an unexpected way")
            Inner.notes = self.guide[len(base.guide):] + BUDGET_NOTE.format(budget=self.max_calls)
            shape = base(None)
            self.harness = Inner(
                shape, backend_factory(), out / "prolong",
                mission=mission, action_cap=action_cap, log_window=None,
                max_calls=CALL_HEADROOM * self.max_calls,
            )
            _with_base_python(self.harness.sandbox)
            (out / "prolong-guide.txt").write_text(self.harness.system_prompt)

        def objective_of(self, sensors):
            if hasattr(super(), "objective_of"):
                return super().objective_of(sensors)
            return first_sentence(str(sensors.get("text", "")))[0]

        def _observe(self, observation, sensors) -> None:
            h, steps = self.harness, env_ref.steps()
            if self.served is None:
                h.observe(observation, steps, f"Initial state | decisions 0/{self.max_calls} | "
                          "primitive actions 0")
            else:
                entry, repeat, call, index, n, begin = self.served
                h.observe(observation, steps,
                          f"Call {call} | Entry {index}/{n} | decisions {self.calls}/{self.max_calls} "
                          f"| primitive actions {steps}\n\n"
                          f"[ENTRY] {json.dumps(entry, separators=(',', ':'))}\n"
                          f"executed {steps - begin} of {repeat} repeats")
            objective = self.objective_of(sensors)
            changed = (
                (self._objective is not None and objective != self._objective)
                or (self._marker is not None and self.progress_marker != self._marker)
            )
            if changed and self.queue:
                call = self.queue[0][3]
                h.note("PLAN STOPPED", f"{len(self.queue)} remaining entries of call {call} "
                       + STOPPED)
                self.queue = []
            self._objective = objective
            self._marker = self.progress_marker

        def _plan(self) -> list[tuple[Any, int, dict[str, Any]]]:
            h = self.harness
            try:
                return retrying(h.plan, (ProLongError,), retries, "actor", waits)
            except ProLongError as e:
                self.calls += 1
                raise CodexPolicyError(f"PRO-LONG agent call failed ({e.code}): {e}") from e

        def decide(self, observation, mission):
            if self.calls >= self.max_calls:
                raise RuntimeError("Model decision budget exhausted")
            sensors = self.describe(observation)
            if self.harness is None:
                self._start(mission)
            if not self._logged:
                self._observe(observation, sensors)
                self._logged = True
            h = self.harness
            start, agent = time.monotonic(), []
            while not self.queue:
                entries = self._plan()
                agent.append(dict(request=h.last_request, response=h.last_response))
                if entries:
                    self.queue = [(a, r, e, h.calls, k, len(entries))
                                  for k, (a, r, e) in enumerate(entries, 1)]
                    break
                self.calls += 1
                self.empty_plans += 1
                if self.calls >= self.max_calls:
                    raise RuntimeError("Model decision budget exhausted")
            action, repeat, entry, call, index, n = self.queue.pop(0)
            self.served = (entry, repeat, call, index, n, env_ref.steps())
            self._logged = False
            self.calls += 1
            self.input_tokens, self.output_tokens = h.input_tokens, h.output_tokens
            self.last_request = dict(mission=mission, decision=self.calls,
                                     decision_budget=self.max_calls, observation=sensors,
                                     method="prolong", agent_call=call, entry=index,
                                     entries=n)
            self.last_response = dict(status="completed", model=h.backend.model, entry=entry,
                                      latency_seconds=time.monotonic() - start,
                                      agent_calls=agent)
            return action, repeat

        def finish(self) -> dict[str, Any]:
            if self.harness is None:
                return dict(decisions=self.calls, agent_calls=0)
            h = self.harness
            meta = h.metadata()
            return dict(meta, decisions=self.calls, agent_calls=h.calls,
                        empty_plans=self.empty_plans, unserved_entries=len(self.queue),
                        sandbox_read_only=[str(p) for p in h.sandbox.read_only])

    NativeProLong.__name__ = f"NativeProLong{base.__name__}"
    return NativeProLong

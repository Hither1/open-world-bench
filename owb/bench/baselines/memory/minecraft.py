"""Published memory methods on MFM's Minecraft chassis: the `native-<method>` arms.

    scripts/run-arm-native.sh --arm amem_diamond_s0 --memory native-amem \\
        --task mine_diamond_from_scratch --green-port 9053 --purple-port 9063 --model gpt-6.1-sol

On Redpine Patrol, Rivetcliff Freight and Sparshoal Survey each method runs on OWB's plain per-decision agent
(`mdb.native.policy`). Minecraft has no such agent: its tasks run on MFM's chassis
(`mcu_worldmodel`), whose no-memory arm is `direct`. The chassis's other arms are the other
methods already: `logbook` is PRO-LONG, `vista` is VISTA, `mfm` is MFM, `mfm-meta` is ours.
So here each method runs on the `direct` arm, unchanged, the way it runs on OWB's agent there:

  - one decision is one act turn: the state block and the current view in, one plan
    (briefing, [PLAN], one fenced actions JSON of up to `entry_cap` raw-key entries) out;
  - the step a method stores is that turn: `observation` the turn's state block (the
    prompt without its reply instruction), `thought` the reply without its JSON blocks,
    `action` the actions JSON; `result_text` is the next turn's state block, as on OWB,
    where it is the observation text that follows the action;
  - a method's system text goes into the contract (`AGENTS.md`, which the direct arm's
    one-turn sessions read afresh every turn) after the contract itself; its prefix goes
    before the turn prompt, as before the observation on OWB;
  - a task is the span between two changes of the milestone count the chassis's own
    ledger shows the agent (from the public milestone list and the game's statistics,
    `mcu_worldmodel.milestones`; nothing comes from the scorer), or the method's released
    per-task step limit, counted in turns. The instruction never changes, so this is
    Sparshoal Survey's boundary (a milestone completed), with an agent-side counter;
  - the method's own LLM calls reach the actor's model, login and effort through
    `mdb.native.shim`, started in this process before the purple agent serves. The shim
    sets OPENAI_BASE_URL for the method's libraries; the actor's Codex CLI must not see
    it, so the chassis's environment scrub drops it (`_install_scrub`).

Nothing else of the `direct` arm changes: same contract, same caps, same executor, no
feedback channel. Methods: the hook methods of `mdb.native` (`METHODS`). SASH is not
here: its guide adaptation and history payload are written for OWB's JSON decision input.

Outputs, beside the life's `episode_NNN/`: `native-<method>/` with config.json,
turns.jsonl (each turn's method context), updates.jsonl (task starts and ends),
state.json, summary.json, llm/ (every method call) and the method's own stores.
"""
from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from mcu_worldmodel import codex_backend
from mcu_worldmodel.agent import WorldModelAgent, extract_actions_block

from owb.bench.baselines import memory as native
from .policy import Method, Step, Task

PREFIX = "native-"
#: The methods that run on the chassis: OWB's hook methods (see the module docstring).
METHODS = ("rbank", "ace", "dc", "mem0", "amem", "mirix")
ARM_NAMES = tuple(PREFIX + m for m in METHODS)
_MARK = "_native_method"
THOUGHT_CHARS = 4000                         # as mdb.native.policy
SHIM_VARS = ("OPENAI_BASE_URL", "OPENAI_API_KEY")
REPLY_LINE = "The current view is attached."  # where the direct prompt's instruction starts
FENCED = re.compile(r"```.*?```", re.S)


def register() -> None:
    """Add the `native-<method>` arms: the `direct` arm's settings, mode and session length."""
    from mcu_worldmodel import arms
    for m in METHODS:
        arms.ARMS[PREFIX + m] = {**arms.ARMS["direct"], _MARK: m}
        arms.MEMORY_MODE[PREFIX + m] = arms.MEMORY_MODE["direct"]
        arms.SESSION_TURNS[PREFIX + m] = arms.SESSION_TURNS["direct"]


def _install_scrub() -> None:
    """Keep the shim's variables out of the actor's CLI. The chassis drops variables named
    like secrets (OPENAI_API_KEY goes); OPENAI_BASE_URL is not one and would send the
    actor's own turns to the shim."""
    scrub = codex_backend.scrub_env
    if getattr(scrub, "_native", False):
        return

    def scrub_env(env: dict[str, str]) -> tuple[dict[str, str], list[str]]:
        env, dropped = scrub(env)
        gone = [k for k in SHIM_VARS if k in env]
        return {k: v for k, v in env.items() if k not in gone}, sorted({*dropped, *gone})
    scrub_env._native = True                 # type: ignore[attr-defined]
    codex_backend.scrub_env = scrub_env


class MinecraftStep(Step):
    """A turn as a method stores it: the action is the whole actions JSON."""

    def action_text(self) -> str:
        return json.dumps(self.action, separators=(",", ":"))


def _commit(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


class Session:
    """One life's method: its output directory, its LLM shim and the bound method. Made
    before the purple agent serves, so a slow set-up (MIRIX's Postgres and server, about
    five minutes) is not charged to the first observation's step timeout."""

    def __init__(self, method: str | Method, out: Path, *, model: str, chat: Any,
                 config: dict[str, Any] | None = None) -> None:
        from .shim import Shim
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        chat.retry_log = self.out / "retries.jsonl"
        self.shim = Shim(chat, self.out / "llm")
        self.shim.__enter__()                # OPENAI_BASE_URL/KEY now name the shim
        self.closed = False
        atexit.register(self.close)
        self.method = native.get(method, model) if isinstance(method, str) else method
        self.method.bind(self.out, self.shim)
        here = Path(native.__file__).parent
        cfg = dict(method=self.method.name, source=self.method.source,
                   max_steps=self.method.max_steps, model=model, chassis="mcu_worldmodel direct",
                   decision="one act turn", task_boundary="ledger milestone count | step limit",
                   mdb_commit=_commit(here), mfm_commit=_commit(Path(codex_backend.__file__).parent),
                   sources={f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                            for f in sorted(here.glob("*.py"))}, **(config or {}))
        (self.out / "config.json").write_text(json.dumps(cfg, indent=1, default=str) + "\n")

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.shim.__exit__(None, None, None)


_SESSION: Session | None = None


def prepare(argv: list[str], *, chat: Any = None) -> Session:
    """Read the purple agent's own arguments and start the arm's method (once per process)."""
    global _SESSION
    p = argparse.ArgumentParser(add_help=False)
    for flag in ("--memory", "--workspace", "--codex-home", "--model", "--reasoning-effort",
                 "--cli", "--base-url", "--task"):
        p.add_argument(flag)
    a, _ = p.parse_known_args(argv)
    if a.memory not in ARM_NAMES:
        raise ValueError(f"--memory {a.memory!r} is not a native arm ({', '.join(ARM_NAMES)})")
    if (a.cli or "codex") != "codex" or a.base_url:
        raise ValueError("native arms run on the Codex CLI's own login (the shim's channel)")
    model = a.model or "gpt-6-astra"
    effort = a.reasoning_effort or "high"
    if chat is None:
        import os
        from .shim import CodexChat
        home = a.codex_home or os.path.expanduser("~/.codex-eval")
        chat = CodexChat(home, model=model, effort=effort,
                         executable=os.environ.get("CODEX_BIN", "codex"),
                         timeout=float(os.environ.get("MDB_NATIVE_TIMEOUT", 1800)))
    method = a.memory[len(PREFIX):]
    _SESSION = Session(method, Path(a.workspace or "output/workspaces") / f"native-{method}",
                       model=model, chat=chat,
                       config=dict(arm=a.memory, task=a.task, effort=effort, argv=argv))
    return _SESSION


def factory(fallback: Callable[..., WorldModelAgent]) -> Callable[..., WorldModelAgent]:
    """The purple agent's WorldModelAgent: native arms get `NativeWorldModelAgent`."""
    def make_agent(*args: Any, **kw: Any) -> WorldModelAgent:
        method = kw.pop(_MARK, None)
        if method is None:
            return fallback(*args, **kw)
        if _SESSION is None or _SESSION.method.name != method:
            raise RuntimeError(f"native-{method}: mdb.native.minecraft.prepare was not run for it")
        return NativeWorldModelAgent(*args, session=_SESSION, **kw)
    return make_agent


class NativeWorldModelAgent(WorldModelAgent):
    """The `direct` arm, with a published method's memory hooks around each act turn."""

    def __init__(self, *args: Any, session: Session, **kw: Any) -> None:
        super().__init__(*args, **kw)
        if self.memory_mode != "direct":
            raise ValueError("native arms run on the direct arm")
        _install_scrub()
        self.session = session
        self.method = session.method
        self.method.history_keys = ("text",)
        self.out = session.out
        self.task: Task | None = None
        self.tasks = 0
        self._marker: int | None = None
        self._contract = ""
        self._contract_file = "CLAUDE.md" if self.cli == "claude" else "AGENTS.md"
        self._reply: str | None = None
        self._shown: dict[str, Any] | None = None
        self._prompt_turn: int | None = None
        self._prompt: str | None = None
        self._finished = False
        self.native_stats = dict(turns=0, tasks=0, context_errors=0, update_errors=0,
                                 no_actions=0, memory_images=0)

    # -- set-up ---------------------------------------------------------------------------
    def start(self, info: dict) -> None:
        write = self.codex.write_system_prompt

        def capture(text: str) -> None:
            self._contract = text
            write(text)
        self.codex.write_system_prompt = capture
        try:
            super().start(info)
        finally:
            self.codex.write_system_prompt = write
        if self.method.adapt_guide(self._contract) != self._contract:
            raise ValueError(f"{self.method.name} rewrites its agent's guide; not supported here")
        self.method.agent_guide = self._contract       # MIRIX's agent_context
        run = self.codex.run

        def _run(*a: Any, **k: Any) -> Any:
            result = run(*a, **k)
            if isinstance(result, dict):
                self._reply = result.get("message") or ""
            return result
        self.codex.run = _run

    # -- logging --------------------------------------------------------------------------
    def _log(self, name: str, kind: str, **rec: Any) -> None:
        with open(self.out / name, "a") as f:
            f.write(json.dumps(dict(kind=kind, turn=self.turns["act"], step=self.step, **rec),
                               default=str) + "\n")

    def _save_state(self) -> None:
        try:
            (self.out / "state.json").write_text(json.dumps(self.method.state(), indent=1,
                                                            default=str) + "\n")
        except Exception:  # noqa: BLE001
            pass

    # -- tasks ----------------------------------------------------------------------------
    def _start_task(self) -> None:
        self.tasks += 1
        self.native_stats["tasks"] = self.tasks
        self.task = Task(self.tasks, self.task_text, self.task_text)
        t = time.monotonic()
        try:
            info = self.method.start_task(self.task)
        except Exception as e:  # noqa: BLE001 - a failed update must not end the life
            info = {"error": f"{type(e).__name__}: {e}"}
            self.native_stats["update_errors"] += 1
        if info:
            self._log("updates.jsonl", "start_task", task=self.tasks,
                      seconds=round(time.monotonic() - t, 1), **info)

    def _end_task(self, why: str) -> None:
        task = self.task
        task.end = why
        t = time.monotonic()
        try:
            info = self.method.end_task(task)
        except Exception as e:  # noqa: BLE001
            info = {"error": f"{type(e).__name__}: {e}"}
            self.native_stats["update_errors"] += 1
        if info is not None:
            self._log("updates.jsonl", "end_task", task=task.index, end=why,
                      steps=len(task.steps), seconds=round(time.monotonic() - t, 1), **info)
        self._save_state()

    def _track(self, obs: str) -> None:
        """mdb.native.policy's `_track`: the last step's outcome, then the task boundary."""
        task = self.task
        if task is not None and task.steps and task.steps[-1].result_text is None:
            task.steps[-1].result_text = obs
            t = time.monotonic()
            try:
                self.method.after_decision(task, task.steps[-1])
            except Exception as e:  # noqa: BLE001
                self.native_stats["update_errors"] += 1
                self._log("updates.jsonl", "after_decision_error",
                          error=f"{type(e).__name__}: {e}")
            if time.monotonic() - t > 1:
                self._log("updates.jsonl", "after_decision", decision=task.steps[-1].decision,
                          seconds=round(time.monotonic() - t, 1))
        marker = len(self.ledger.achieved)
        if task is None:
            self._start_task()
        elif marker != self._marker and task.steps:
            self._end_task("progress")
            self._start_task()
        elif self.method.max_steps and len(task.steps) >= self.method.max_steps:
            self._end_task("step_limit")
            self._start_task()
        self._marker = marker

    # -- one turn -------------------------------------------------------------------------
    def _turn_prompt(self, info: dict, sheet: bool = False) -> str:
        turn = self.turns["act"]
        if self._prompt_turn == turn and self._prompt is not None:
            return self._prompt
        text = super()._turn_prompt(info, sheet=sheet)
        at = text.rfind(REPLY_LINE)
        obs = (text[:at] if at >= 0 else text).strip()
        self._track(obs)
        try:
            system, prefix = self.method.context(self.task, {"text": obs})
        except Exception as e:  # noqa: BLE001
            system, prefix = "", ""
            self.native_stats["context_errors"] += 1
            self._log("updates.jsonl", "context_error", error=f"{type(e).__name__}: {e}")
        contract = self._contract + ("\n\n" + system if system else "")
        path = self.memory.root / self._contract_file
        if not path.exists() or path.read_text(encoding="utf-8") != contract:
            path.write_text(contract, encoding="utf-8")
        self._shown = dict(obs=obs, system=system, prefix=prefix)
        self._log("turns.jsonl", "context", task=self.task.index, system=system, prefix=prefix)
        self._prompt_turn = turn
        self._prompt = (prefix + "\n\n" + text) if prefix else text
        return self._prompt

    def _memory_images(self) -> list[Path]:
        frames = list(self.method.images(self.task)) if self.task is not None else []
        paths = []
        for i, png in enumerate(frames):
            p = self.out / "frames" / f"turn_{self.turns['act']:05d}_{i}.png"
            p.parent.mkdir(exist_ok=True)
            p.write_bytes(png)
            paths.append(p)
        self.native_stats["memory_images"] += len(paths)
        return paths

    def _direct_act_turn(self, prompt: str, images: list[Path],
                         before: dict[str, int], info: dict) -> None:
        self._reply = None
        super()._direct_act_turn(prompt, self._memory_images() + list(images), before, info)
        message = self._reply or ""
        block = extract_actions_block(message)
        try:
            action = json.loads(block) if block else {}
        except ValueError:
            action = {}
        if not action:
            self.native_stats["no_actions"] += 1
        self.native_stats["turns"] += 1
        shown = self._shown or dict(obs="")
        step = MinecraftStep(self.turns["act"], self.task.objective, {"text": shown["obs"]},
                             FENCED.sub("", message).strip()[:THOUGHT_CHARS], action)
        self.task.steps.append(step)

    # -- the end of the life ----------------------------------------------------------------
    def _finish(self) -> None:
        self._finished = True
        try:
            if hasattr(self.method, "finish"):
                self.method.finish()             # while the shim still serves
        except Exception as e:  # noqa: BLE001
            self._log("updates.jsonl", "finish_error", error=f"{type(e).__name__}: {e}")
        self._save_state()
        summary = dict(method=self.method.name, source=self.method.source,
                       llm=self.session.shim.audit(), milestones=len(self.ledger.achieved),
                       required=len(self.ledger.cfg), steps=self.step, **self.native_stats)
        (self.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
        self.session.close()

    def save_report(self, path: str | Path) -> None:
        if not self._finished and self.step >= self.max_steps - 1:
            self._finish()
        else:
            self._save_state()
        super().save_report(path)

    def report(self) -> dict[str, Any]:
        rep = super().report()
        rep["native"] = dict(method=self.method.name, source=self.method.source,
                             max_steps=self.method.max_steps, llm=self.session.shim.audit(),
                             **self.native_stats)
        return rep

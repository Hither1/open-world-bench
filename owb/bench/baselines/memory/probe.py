"""Bridge published ``owb.bench.baselines.memory`` methods into Tier-2 probes.

Allows running any hook-based published baseline (``dc``, ``ace``, ``rbank``,
``amem``, ``mem0``, ``sash``, ``mirix``, plus ``none``) in
:mod:`owb.bench.probe_runner` — including across sequential episodes with
``--carry-memory`` — while preserving each method's exact prompt placement
(``system`` / ``prefix`` / ``payload`` / ``images``), ``thought`` reasoning
contract, update schedule, and local OpenAI-compatible :class:`Shim`.

Full-harness baselines (``prolong``, ``vista``) replace the entire decision loop
and run in containers/sandboxes; they are not wrapped by :class:`MethodProbePolicy`.
"""
from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
import importlib
import io
import json
from pathlib import Path
import time
from typing import Any

from ..model_policy import first_sentence
from ..wildlands_model import WildlandsPolicy
from . import HARNESSES, METHODS, get
from .policy import Method, REFUSED_NOTE, Step, THOUGHT_CHARS, THOUGHT_NOTE, Task
from .shim import CodexChat, Shim

#: Published baseline names supported by :class:`MethodProbePolicy`.
PROBE_BASELINE_METHODS = tuple(name for name in METHODS if name not in HARNESSES)

#: Methods that make no LLM calls through the local OpenAI shim.
NO_SHIM_METHODS = frozenset({"none", "sash"})

PROBE_METHOD_NOTE = """
MEMORY PROBE: this episode starts with a guided tour. While the text begins "Guided tour", the guide
moves you and your action is ignored; return command none with repeat 1. Each such decision shows one
moment of the tour: an arrival, something read, something demonstrated, or a stretch of road.
When the text says "Your turn:", act on the instruction. Scores are not shown to you."""


def is_baseline_method(value: Any) -> bool:
    """True when ``value`` names a published baseline or is a :class:`Method` / :class:`MethodSession`."""
    if isinstance(value, (Method, MethodSession, MethodProbePolicy)):
        return True
    return isinstance(value, str) and value in METHODS


def probe_objective(text: str) -> str:
    """Extract the visible objective from allowlisted Tier-2 probe text.

    Keeps the objective constant across a guided tour (``Guided tour ...``) and
    switches cleanly on ``Your turn: ...`` transitions (including practice
    segments and multi-query semantic probes) without accessing evaluator state.
    """
    if "Your turn:" in text:
        after = text.split("Your turn:", 1)[1].strip()
        if "Primitive actions left:" in after:
            after = after.split("Primitive actions left:", 1)[0].strip()
        return f"Your turn: {after}" if after else "Your turn."
    return first_sentence(text)[0]


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


def _method_provenance(method: Method, name: str | None = None) -> dict[str, Any]:
    cls = type(method)
    module = importlib.import_module(cls.__module__)
    source_file = getattr(module, "__file__", None)
    sha = (hashlib.sha256(Path(source_file).read_bytes()).hexdigest()
           if source_file and Path(source_file).is_file() else None)
    return dict(
        spec=name or getattr(method, "name", cls.__qualname__),
        module=cls.__module__,
        source=getattr(method, "source", "") or "",
        sha256=sha,
    )


def estimate_store_volume(method: Method, state: dict[str, Any] | None = None) -> dict[str, int]:
    """Compute standardized store volume (``store_items``, ``store_chars``) from method state."""
    st = state if isinstance(state, dict) else {}
    name = getattr(method, "name", "")
    if name == "none":
        return dict(store_items=0, store_chars=0)
    if name == "dc":
        cs = str(st.get("cheatsheet", ""))
        empty = cs.strip() in ("", "(empty)")
        return dict(store_items=0 if empty else max(1, int(st.get("versions", 1))),
                    store_chars=0 if empty else len(cs))
    if name == "ace":
        pb = str(st.get("playbook", ""))
        bullets = sum(1 for ln in pb.splitlines()
                      if ln.strip().startswith(("[", "-", "*")))
        curations = st.get("curations") or []
        items = bullets if bullets else (len(curations) if pb.strip() else 0)
        return dict(store_items=items, store_chars=len(pb))
    if name == "rbank":
        bank = getattr(method, "bank", None)
        if isinstance(bank, list):
            chars = sum(len(str(x)) for r in bank for x in (r.get("memory_items") or ()))
            chunks = sum(len(r.get("memory_items") or ()) for r in bank)
            return dict(store_items=len(bank), store_chunks=chunks, store_chars=chars)
        return dict(store_items=int(st.get("records", 0)), store_chars=0)
    if name == "amem":
        mems = st.get("memories") or []
        chars = sum(len(str(m.get("content", ""))) for m in mems if isinstance(m, dict))
        return dict(store_items=int(st.get("notes", len(mems))), store_chars=chars)
    if name == "mem0":
        mems = st.get("memories") or []
        chars = sum(len(str(m)) for m in mems)
        return dict(store_items=len(mems), store_chars=chars)
    if name == "sash":
        rounds = st.get("rounds_kept") or []
        chars = sum(len(str(r.get("thought", ""))) for r in rounds if isinstance(r, dict))
        return dict(store_items=len(rounds), store_chars=chars)
    if name == "mirix":
        skills = st.get("skills") or []
        chars = sum(len(json.dumps(s, default=str)) for s in skills)
        return dict(store_items=len(skills), store_chars=chars)
    if "store_items" in st or "store_chars" in st:
        return dict(store_items=int(st.get("store_items", 0)),
                    store_chars=int(st.get("store_chars", 0)))
    return dict(store_items=0, store_chars=len(json.dumps(st, default=str)) if st else 0)


def _fast_store_volume(method: Method) -> dict[str, int]:
    """Lightweight in-memory store volume for per-decision trace logging (no DB/HTTP queries)."""
    name = getattr(method, "name", "")
    if name == "none":
        return dict(store_items=0, store_chars=0)
    if name == "dc":
        cs = str(getattr(method, "cheatsheet", ""))
        empty = cs.strip() in ("", "(empty)")
        return dict(store_items=0 if empty else max(1, int(getattr(method, "versions", 1))),
                    store_chars=0 if empty else len(cs))
    if name == "ace":
        pb = str(getattr(method, "playbook", ""))
        bullets = sum(1 for ln in pb.splitlines() if ln.strip().startswith(("[", "-", "*")))
        return dict(store_items=bullets, store_chars=len(pb))
    if name == "rbank":
        bank = getattr(method, "bank", None) or []
        chars = sum(len(str(x)) for r in bank for x in (r.get("memory_items") or ()))
        return dict(store_items=len(bank), store_chars=chars)
    if name == "amem":
        ms = getattr(getattr(method, "agent", None), "memory_system", None)
        mems = getattr(ms, "memories", {}) or {}
        chars = sum(len(str(getattr(m, "content", ""))) for m in mems.values())
        return dict(store_items=int(getattr(method, "notes", len(mems))), store_chars=chars)
    if name == "mem0":
        return dict(store_adds=int(getattr(method, "adds", 0)))
    if name == "sash":
        ep = getattr(method, "episodic", ()) or ()
        return dict(store_items=len(ep), recent_turns=len(getattr(method, "recent", ()) or ()))
    if name == "mirix":
        return dict(sessions_closed=len(getattr(method, "tasks", ()) or ()),
                    learning_runs=len(getattr(method, "runs", ()) or ()))
    return {}


class OpenAIChat:
    """``complete(messages, response_format) -> (text, usage)`` backed by an OpenAI SDK client."""

    def __init__(self, client: Any, *, model: str) -> None:
        self.client = client
        self.model = model

    def complete(self, messages: list[dict[str, Any]],
                 response_format: dict[str, Any] | None = None) -> tuple[str, dict[str, int]]:
        kwargs: dict[str, Any] = dict(model=self.model, messages=messages)
        if response_format is not None:
            kwargs["response_format"] = response_format
        resp = self.client.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        return text, {
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        }


def chat_for_transport(
    transport: str,
    *,
    client: Any = None,
    account_home: Path | None = None,
    codex_executable: str = "codex",
    model: str = "gpt-6.1-sol",
    effort: str = "medium",
    timeout: float = 1800.0,
    retry_log: Path | None = None,
) -> Any:
    """Construct the memory-LLM chat backend matching a ``probe_runner`` transport."""
    if transport == "codex":
        if account_home is None:
            raise ValueError("Codex transport requires --account-home for memory baseline LLM calls")
        chat = CodexChat(account_home, model=model, effort=effort,
                         executable=codex_executable, timeout=timeout)
        chat.retry_log = retry_log
        return chat
    if transport == "openai" or (client is not None and hasattr(getattr(client, "chat", None), "completions")):
        if client is None:
            from openai import OpenAI
            client = OpenAI(timeout=timeout, max_retries=0)
        return OpenAIChat(client, model=model)
    return None


class MethodSession:
    """Lifecycle manager for one published :class:`Method` and its local :class:`Shim`.

    Starts :class:`Shim` *before* instantiating and binding ``method`` so every
    baseline's OpenAI client picks up ``OPENAI_BASE_URL``/``OPENAI_API_KEY``,
    keeps the store alive across ``--carry-memory`` episodes, and cleanly runs
    ``method.finish()`` and stops the shim on :meth:`close`.
    """

    def __init__(
        self,
        method_or_name: str | Method,
        *,
        model: str,
        out_dir: Path,
        chat: Any = None,
        task_steps: int | None = None,
        transport: str = "codex",
        client: Any = None,
        account_home: Path | None = None,
        codex_executable: str = "codex",
        memory_effort: str = "medium",
        timeout: float = 1800.0,
    ) -> None:
        if isinstance(method_or_name, str):
            if method_or_name in HARNESSES:
                raise ValueError(
                    f"Published baseline {method_or_name!r} is a full-harness agent and is not "
                    f"supported via MethodProbePolicy yet; supported baselines: "
                    f"{', '.join(PROBE_BASELINE_METHODS)}"
                )
            if method_or_name not in METHODS:
                raise ValueError(
                    f"Unknown memory baseline {method_or_name!r}; expected one of "
                    f"{', '.join(PROBE_BASELINE_METHODS)}"
                )
            self._name = method_or_name
            self._prebuilt: Method | None = None
        elif isinstance(method_or_name, Method):
            self._name = method_or_name.name
            self._prebuilt = method_or_name
        else:
            raise TypeError(f"Expected baseline name or Method instance, got {type(method_or_name).__name__}")
        self.model = model
        self.out_dir = Path(out_dir)
        self.task_steps = task_steps
        self._chat = chat
        self._transport = transport
        self._client = client
        self._account_home = account_home
        self._codex_executable = codex_executable
        self._memory_effort = memory_effort
        self._timeout = timeout
        self.shim: Shim | None = None
        self.method: Method | None = None
        self.provenance: dict[str, Any] = {}
        self._open = False
        self._closed = False

    @property
    def name(self) -> str:
        return self._name

    def open(self) -> "MethodSession":
        if self._open:
            return self
        self.out_dir.mkdir(parents=True, exist_ok=True)
        needs_shim = self._name not in NO_SHIM_METHODS
        chat = self._chat
        if chat is None and needs_shim:
            chat = chat_for_transport(
                self._transport,
                client=self._client,
                account_home=self._account_home,
                codex_executable=self._codex_executable,
                model=self.model,
                effort=self._memory_effort,
                timeout=self._timeout,
                retry_log=self.out_dir / "retries.jsonl",
            )
            if chat is None:
                raise ValueError(
                    f"Memory baseline {self._name!r} makes LLM calls through the local OpenAI "
                    f"shim, which is not wired for transport={self._transport!r}; use "
                    f"--transport codex, --transport openai, or pass a chat backend"
                )
        if chat is not None:
            self.shim = Shim(chat, self.out_dir / "llm")
            self.shim.__enter__()
        try:
            method = self._prebuilt if self._prebuilt is not None else get(self._name, self.model)
            if self.task_steps is not None:
                method.max_steps = int(self.task_steps)
            if hasattr(method, "bind"):
                method.bind(self.out_dir, self.shim)
            self.method = method
            self.provenance = _method_provenance(method, self._name)
            self._open = True
        except Exception:
            if self.shim is not None:
                self.shim.__exit__(None, None, None)
                self.shim = None
            raise
        return self

    def audit(self) -> dict[str, Any]:
        if self.shim is None:
            return dict(calls=0, errors=0, by_label={}, prompt_tokens=0, completion_tokens=0, seconds=0.0)
        return self.shim.audit()

    def close(self) -> None:
        if self._closed or not self._open:
            return
        self._closed = True
        try:
            if self.method is not None and hasattr(self.method, "finish"):
                try:
                    self.method.finish()
                except Exception:  # noqa: BLE001
                    pass
            if self.method is not None:
                try:
                    state = self.method.state()
                    (self.out_dir / "state.json").write_text(
                        json.dumps(state, indent=1, default=str) + "\n"
                    )
                except Exception:  # noqa: BLE001
                    pass
            if self.shim is not None:
                try:
                    (self.out_dir / "shim_audit.json").write_text(
                        json.dumps(self.shim.audit(), indent=1, default=str) + "\n"
                    )
                except Exception:  # noqa: BLE001
                    pass
        finally:
            if self.shim is not None:
                self.shim.__exit__(None, None, None)
                self.shim = None

    def __enter__(self) -> "MethodSession":
        return self.open()

    def __exit__(self, *exc: Any) -> None:
        self.close()


class MethodProbePolicy(WildlandsPolicy):
    """Wrap any published :class:`Method` baseline for :mod:`owb.bench.probe_runner`.

    Keeps the exact ``native_policy`` contract (``thought`` field, method-native
    ``system``/``prefix``/``payload``/``images`` hooks, and ``after_decision`` /
    ``end_task`` lifecycle) while supporting ``--carry-memory`` across Tier-2
    probe episodes and standardized ``memory_trace.jsonl`` / ``memory_stats``
    accounting.
    """

    schema_name = "wildlands_action_baseline_memory"
    policy_name = "wildlands_baseline_memory"

    def __init__(
        self,
        client: Any,
        session: MethodSession,
        *,
        model: str = "gpt-6.1-sol",
        effort: str = "medium",
        history_steps: int = 6,
        max_calls: int = 300,
    ) -> None:
        if not session._open or session.method is None:
            session.open()
        super().__init__(client, model=model, effort=effort,
                         history_steps=history_steps, max_calls=max_calls)
        self.session = session
        self.method = session.method
        self.out = session.out_dir
        base_guide = (
            "You control an embodied character in a Redpine Patrol course. Accomplish the current\n"
            "objective using only the supplied current image and sensors.\n"
            "You cannot access the simulator, reference controller, files, or external tools.\n"
            "Return one primitive action and its repeat count.\n"
            f"Older images are unavailable; {self.history_steps} recent observations persist.\n"
            "Learn task procedures by inspecting and experimenting; they are not supplied here.\n\n"
            + self.interface
            + " Return only JSON conforming to the supplied schema."
            + PROBE_METHOD_NOTE
            + "\n"
            + THOUGHT_NOTE
            + "\n"
            + REFUSED_NOTE
        )
        self.guide = self.method.adapt_guide(base_guide)
        self.method.agent_guide = self.guide
        self.method.history_keys = getattr(self, "history_keys", ("text", "proprio"))
        self.task: Task | None = None
        self.tasks = 0
        self._episodes_started = 0
        self._episode_calls = 0
        self._last_step: Step | None = None
        self.retrieve_calls = 0
        self.update_calls = 0
        self.retrieve_seconds = 0.0
        self.update_seconds = 0.0
        self._last_retrieve_seconds = 0.0
        self._last_retrieved_chars = 0
        self._ep_start_audit: dict[str, Any] = self.session.audit()
        self._cached_state: dict[str, Any] | None = None
        self.memory_trace: list[dict[str, Any]] = []

    # -- action contract: base schema + `thought` (no self-edited `memory` note) ------------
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

    # -- logging & task boundaries ----------------------------------------------------------
    def _log(self, kind: str, **rec: Any) -> None:
        with open(self.out / "updates.jsonl", "a") as f:
            f.write(json.dumps(dict(kind=kind, decision=self.calls, **rec), default=str) + "\n")

    def _save_state(self) -> None:
        try:
            state = self.method.state()
            self._cached_state = _json_safe(state)
            (self.out / "state.json").write_text(json.dumps(state, indent=1, default=str) + "\n")
        except Exception:  # noqa: BLE001
            pass

    def _start_task(self, mission: str, objective: str) -> None:
        self.tasks += 1
        self.task = Task(self.tasks, mission, objective)
        t0 = time.monotonic()
        try:
            info = self.method.start_task(self.task)
        except Exception as exc:  # noqa: BLE001
            info = {"error": f"{type(exc).__name__}: {exc}"}
        if info:
            rec = {k: v for k, v in info.items() if k not in ("kind", "decision")}
            rec.update(task=self.tasks, objective=objective, seconds=round(time.monotonic() - t0, 3))
            self._log("start_task", **rec)

    def _end_task(self, why: str, next_objective: str | None) -> None:
        task = self.task
        if task is None:
            return
        task.end, task.next_objective = why, next_objective
        t0 = time.monotonic()
        try:
            info = self.method.end_task(task)
        except Exception as exc:  # noqa: BLE001
            info = {"error": f"{type(exc).__name__}: {exc}"}
        if info is not None:
            rec = {k: v for k, v in info.items() if k not in ("kind", "decision")}
            rec.update(task=task.index, end=why, steps=len(task.steps),
                       seconds=round(time.monotonic() - t0, 3))
            self._log("end_task", **rec)
        self._save_state()
        self.task = None

    def _ensure_task(self, sensors: dict[str, Any], mission: str) -> None:
        objective = probe_objective(str(sensors.get("text", "")))
        if self.task is None:
            self._start_task(mission, objective)
        elif objective != self.task.objective:
            self._end_task("objective_changed", objective)
            self._start_task(mission, objective)
        elif self.method.max_steps and len(self.task.steps) >= self.method.max_steps:
            self._end_task("step_limit", None)
            self._start_task(mission, objective)

    # -- probe_runner lifecycle hooks -------------------------------------------------------
    def on_episode_start(self, episode: dict[str, Any], *, carry_memory: bool = False) -> None:
        # Recent-history window never carries across episodes; only the baseline's own store does.
        self.history.clear()
        self.task = None
        self._last_step = None
        self._episode_calls = 0
        self.memory_trace = []
        self._cached_state = None
        self.retrieve_calls = 0
        self.update_calls = 0
        self.retrieve_seconds = 0.0
        self.update_seconds = 0.0
        self._ep_start_audit = self.session.audit()
        self._episodes_started += 1
        self._log("episode_start", episode_index=episode.get("episode_index"),
                  family=episode.get("family"), instance=episode.get("instance"),
                  carry_memory=bool(carry_memory))

    def decide(self, observation: dict[str, Any], mission: str, *, phase: str = "agent"):
        from PIL import Image
        if self._episode_calls >= self.max_calls:
            raise RuntimeError("Model decision budget exhausted")
        sensors = self.describe(observation)
        self._ensure_task(sensors, mission)
        assert self.task is not None
        payload = dict(
            mission=mission,
            decision=self._episode_calls + 1,
            decision_budget=self.max_calls,
            observation=sensors,
            recent_history=list(self.history),
        )
        t0 = time.monotonic()
        try:
            system, prefix = self.method.context(self.task, deepcopy(sensors))
            payload = self.method.payload(self.task, payload)
            extra = list(self.method.images(self.task))
        except Exception as exc:  # noqa: BLE001
            system, prefix, extra = "", "", []
            self._log("context_error", error=f"{type(exc).__name__}: {exc}")
        elapsed = time.monotonic() - t0
        self.retrieve_calls += 1
        self.retrieve_seconds += elapsed
        self._last_retrieve_seconds = elapsed
        self._last_retrieved_chars = len(system or "") + len(prefix or "")
        text = json.dumps(payload, allow_nan=False)
        if prefix:
            text = prefix + "\n\n" + text
        buffer = io.BytesIO()
        Image.fromarray(observation["rgb"]).save(buffer, format="PNG")
        png = buffer.getvalue()
        self.last_request = dict(
            payload,
            method=self.method.name,
            method_system=system,
            method_prefix=prefix,
            **({"method_images": len(extra)} if extra else {}),
        )
        self.last_response = None
        self.calls += 1
        self._episode_calls += 1
        start = time.monotonic()
        response = self.client.responses.create(
            model=self.model,
            instructions=self.guide + ("\n\n" + system if system else ""),
            input=[dict(role="user", content=[
                dict(type="input_text", text=text),
                *(dict(type="input_image", detail="high",
                       image_url="data:image/png;base64," + base64.b64encode(frame).decode())
                  for frame in extra + [png]),
            ])],
            reasoning=dict(effort=self.effort),
            text=dict(format=dict(type="json_schema", name=self.schema_name,
                                  strict=True, schema=self.schema())),
            max_output_tokens=4096,
            store=False,
        )
        usage = response.usage.model_dump() if response.usage else {}
        self.input_tokens += int(usage.get("total_input_tokens", usage.get("input_tokens", 0)))
        self.output_tokens += int(usage.get("output_tokens", 0))
        self.last_response = dict(
            response_id=response.id,
            model=response.model,
            status=response.status,
            usage=usage,
            latency_seconds=time.monotonic() - start,
            output_text=response.output_text,
        )
        if response.status != "completed":
            raise RuntimeError("Model response incomplete")
        result = json.loads(response.output_text)
        action, repeat = self.decode(result)
        thought = str(result.get("thought", ""))
        act = {k: v for k, v in result.items() if k != "thought"}
        keys = getattr(self, "history_keys", ("text", "proprio"))
        self.history.append(dict(observation={k: sensors[k] for k in keys if k in sensors}, action=act))
        step = Step(
            self.calls,
            self.task.objective,
            sensors,
            thought,
            act,
            frame=png if self.method.keeps_frames else None,
        )
        self.task.steps.append(step)
        self._last_step = step
        return action, repeat

    def observe_outcome(self, obs_before, action, repeat, phase, next_obs, mission) -> dict[str, Any]:
        step = self._last_step
        t0 = time.monotonic()
        if step is not None and self.task is not None:
            sensors_after = self.describe(next_obs)
            step.result_text = str(sensors_after.get("text", ""))
            try:
                self.method.after_decision(self.task, step)
            except Exception as exc:  # noqa: BLE001
                self._log("after_decision_error", error=f"{type(exc).__name__}: {exc}")
            self._cached_state = None
        elapsed = time.monotonic() - t0
        self.update_calls += 1
        self.update_seconds += elapsed
        audit = self.session.audit()
        stats = dict(
            memory_llm_calls=int(audit["calls"]) - int(self._ep_start_audit["calls"]),
            cumulative_memory_llm_calls=int(audit["calls"]),
            **_fast_store_volume(self.method),
        )
        entry = dict(
            decision=self.calls,
            episode_decision=self._episode_calls,
            task=self.task.index if self.task is not None else None,
            phase=phase,
            retrieve_seconds=round(self._last_retrieve_seconds, 6),
            retrieved_chars=self._last_retrieved_chars,
            update_seconds=round(elapsed, 6),
            stats=stats,
        )
        self.memory_trace.append(entry)
        return entry

    def on_episode_end(self, outcome: dict[str, Any]) -> None:
        if self.task is not None and self.task.steps:
            why = "progress" if outcome.get("stop_reason") == "probe_complete" else "episode_end"
            self._end_task(why, None)
        else:
            self._save_state()
        self._log("episode_end", stop_reason=outcome.get("stop_reason"),
                  decisions=outcome.get("model_decisions"))

    def _state(self) -> dict[str, Any]:
        if self._cached_state is None:
            try:
                self._cached_state = _json_safe(self.method.state())
            except Exception as exc:  # noqa: BLE001
                self._cached_state = {"error": f"{type(exc).__name__}: {exc}"}
        return self._cached_state

    def memory_stats(self) -> dict[str, Any]:
        audit = self.session.audit()
        state = self._state()
        vol = estimate_store_volume(self.method, state)
        return dict(
            method=self.method.name,
            source=self.method.source,
            retrieve_calls=self.retrieve_calls,
            update_calls=self.update_calls,
            retrieve_seconds=round(self.retrieve_seconds, 6),
            update_seconds=round(self.update_seconds, 6),
            memory_llm_calls=int(audit["calls"]) - int(self._ep_start_audit["calls"]),
            memory_input_tokens=int(audit["prompt_tokens"]) - int(self._ep_start_audit["prompt_tokens"]),
            memory_output_tokens=int(audit["completion_tokens"]) - int(self._ep_start_audit["completion_tokens"]),
            memory_llm_seconds=round(float(audit["seconds"]) - float(self._ep_start_audit["seconds"]), 3),
            cumulative_memory_llm_calls=int(audit["calls"]),
            cumulative_memory_input_tokens=int(audit["prompt_tokens"]),
            cumulative_memory_output_tokens=int(audit["completion_tokens"]),
            cumulative_memory_llm_errors=int(audit["errors"]),
            tasks_completed=self.tasks,
            **vol,
        )

    def memory_snapshot(self) -> dict[str, Any]:
        return deepcopy(self._state())

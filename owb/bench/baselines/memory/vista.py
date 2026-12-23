"""VISTA (Han et al. 2026; arXiv:2610.02200) as a uniform baseline across all OWB envs.

VISTA is a visual harness: one long Codex/Claude thread acts through a ``play`` tool and
retains retrievable visual evidence (``inspect``, ``read_pixels``), action ``history``, and
model-authored ``GUIDE.md`` / ``WORKING.md`` notes.

This wrapper bridges VISTA's agent-driven ``play`` tool to any environment-driven OWB runner
(Redpine Patrol, Rivetcliff Freight, Sparshoal Survey, Lemon Tart, Guest Dessert) through a blocking :class:`Channel`,
using each environment's memory-free :class:`ModelPolicy` (``base.interface``, ``base.schema()``,
``base.decode()``) with the exact same core VISTA method on every environment.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

SOURCE = 'VISTA @30542e9 (github.com/joshhhhhan/VISTA), arXiv:2610.02200'
EVENT = 'The action ran and the world is paused.'
DEFAULT_SOURCE = Path('.cache/vista')
JOIN_SECONDS = 180


def native_codex(executable: str | Path) -> Path:
    """The native binary of an npm Codex install, given its ``bin/codex.js`` launcher."""
    path = Path(executable).resolve()
    if path.name != 'codex.js':
        return path
    rel = Path('codex-linux-x64') / 'vendor' / 'x86_64-unknown-linux-musl' / 'bin' / 'codex'
    for base in (path.parents[1] / 'node_modules' / '@openai', path.parents[1].parent):
        candidate = base / rel
        if candidate.is_file():
            return candidate
    return path.parents[1].parent / rel


class Channel:
    """One action at a time between the VISTA player thread and the OWB runner."""

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._action: Any = None
        self._has_action = self._taken = self._has_reply = self._closed = False
        self._reply: Any = None
        self._final: Any = None
        self.plays = 0

    def play(self, action: Any) -> Any:          # player thread
        with self._cv:
            if self._closed:
                return self._final
            self._action, self._has_action, self._has_reply = action, True, False
            self.plays += 1
            self._cv.notify_all()
            while not self._has_reply and not self._closed:
                self._cv.wait()
            if self._has_reply:
                self._has_reply = False
                reply, self._reply = self._reply, None
                return reply
            return self._final

    def take(self, timeout: float) -> Any:       # runner thread
        with self._cv:
            if self._closed or self._taken:
                return None
            if not self._has_action:
                self._cv.wait(timeout)
            if not self._has_action:
                return None
            self._has_action, self._taken = False, True
            action, self._action = self._action, None
            return action

    def owed(self) -> bool:
        with self._cv:
            return self._taken

    def deliver(self, reply: Any) -> bool:
        with self._cv:
            if not self._taken:
                return False
            self._taken, self._reply, self._has_reply = False, reply, True
            self._cv.notify_all()
            return True

    def close(self, final: Any) -> None:
        with self._cv:
            self._closed, self._final = True, final
            self._has_action = self._taken = False
            self._cv.notify_all()


def import_vista(owb_root: Path, source: Path | None = None) -> dict[str, Any]:
    """Put OWB's VISTA checkout on ``sys.path`` and return its provenance."""
    from owb.scripts.vista_model import import_vista as owb_import
    source = Path(source) if source else Path(owb_root) / DEFAULT_SOURCE
    return owb_import(source)


def check_transport(binary: Path) -> tuple[Path, dict[str, Any]]:
    """VISTA's preflight (through OWB's Podman shim), tolerating a newer Codex CLI version."""
    from owb.scripts import vista_model
    import vista.backends.codex.runner as codex_runner
    found = subprocess.run([str(binary), '--version'], capture_output=True, text=True,
                           timeout=60).stdout.strip()
    pinned = codex_runner.PINNED_CODEX_CLI_VERSION
    codex_runner.PINNED_CODEX_CLI_VERSION = found
    try:
        executable, provenance = vista_model.check_transport('codex', binary)
    finally:
        codex_runner.PINNED_CODEX_CLI_VERSION = pinned
    return executable, dict(provenance, pinned_version=pinned, version_override=found != pinned)


def vista_policy(base: type, out: Path, *, world: str, task: str, seed: int, model: str,
                 effort: str, auth_file: Path | None, binary: Path | None, timeout: float,
                 vista_info: dict[str, Any], backend_factory=None) -> type:
    """Wrap any memory-free OWB :class:`ModelPolicy` subclass ``base`` with VISTA."""
    from vista.core.contracts import (Effect, Observation, ObservationBundle, PublicTask,
                                      SubmissionSpec, ToolBinding, ToolReply, Visual,
                                      EvidenceKind)
    from vista.core.prompts import vista_method
    from vista.core.runtime import TaskRuntime
    from vista.backends.launch import prepare_backend
    from .. import vista_course as vc
    from ..codex_policy import CodexPolicyError
    from owb.scripts import vista_model

    out = Path(out)
    transport: dict[str, Any] = {}

    def check(_backend, bin_):
        executable, provenance = check_transport(bin_)
        transport.update(provenance, container_adaptation=container)
        return executable, provenance

    if backend_factory is not None:
        factory = backend_factory
        transport.update(backend='injected (test)')
    else:
        container = vista_model.adapt_container_runtime()
        args = SimpleNamespace(backend='codex', auth_file=Path(auth_file), binary=Path(binary),
                               ca_bundle=None, task_timeout=None)
        factory, _ = prepare_backend(args, lambda msg: (_ for _ in ()).throw(SystemExit(msg)),
                                     check=check)

    class Session:
        """A VISTA TaskSession whose ``play`` is answered by the OWB runner."""

        def __init__(self, owner: 'NativeVista', mission: str, bundle, text: str) -> None:
            self.owner = owner
            self.policy = owner
            self.current, self.current_text = bundle, text
            self.decisions = 0
            self.finished = self.closed = False
            self.task = PublicTask(f'owb/{world}/{task}', mission,
                                   {'world': world, 'task': task,
                                    'decision_budget': owner.max_calls}, bundle)
            self.submission = SubmissionSpec(Effect.SUBMISSION)
            self.tools = (ToolBinding(vc.CourseSession.play_spec(self), self._play),)

        def _play(self, arguments):
            if self.finished:
                return ToolReply('The episode has ended.', success=False, finished=True)
            self.decisions += 1
            return self.owner.channel.play(dict(arguments or {}))

        def submit(self, answer):
            return vc.CourseSession.submit(self, answer)

        def close(self):
            self.closed = True

    class NativeVista(base):
        live: list['NativeVista'] = []

        def __init__(self, client, **kw):
            super().__init__(client, **kw)
            self.channel = Channel()
            self.session = self.runtime = self.backend = self.thread = None
            self.rejected = 0
            self.out = out
            self.progress_marker: Any = None
            NativeVista.live.append(self)

        def _evidence(self, observation, sensors):
            moment = f'decision-{self.calls:04}'
            rgb = observation['rgb']
            height, width = rgb.shape[:2]
            bundle = ObservationBundle((Observation(
                moment, (Visual(vc.VIEW, moment, vc.png(rgb), width, height),),
                EvidenceKind.CURRENT),))
            text = json.dumps(dict(decision=self.calls, decision_budget=self.max_calls,
                                   observation=sensors), allow_nan=False)
            return bundle, text, [width, height]

        def _start(self, mission, bundle, text, resolution):
            if not self.guide.startswith(base.guide):
                raise RuntimeError('the runner changed the guide in an unexpected way')
            notes = self.guide[len(base.guide):]
            course = SimpleNamespace(world=world, condition='observation_only', policy=base)
            profile = vc.make_profile(course, backend='codex')
            system = '\n\n'.join((vc.vista_guide(base) + notes, vista_method('codex')))
            profile = replace(profile, prompts=replace(profile.prompts, system=system))
            (out / 'vista-guide.txt').write_text(system)
            here = Path(__file__).resolve()
            owb_adapter = Path(vc.__file__).resolve()
            revision = hashlib.sha256(here.read_bytes() + owb_adapter.read_bytes()).hexdigest()[:16]
            experiment = vc.make_experiment(profile, course, task, backend='codex', model=model,
                                            effort=effort, seed=seed, revision=revision,
                                            resolution=resolution, max_decisions=self.max_calls)
            self.session = Session(self, mission, bundle, text)
            self.runtime = TaskRuntime(self.session, experiment,
                                       artifact_dir=out / 'vista' / 'artifacts')
            self.backend = factory(self.runtime, out / 'vista' / 'transport')
            self.player_error = None

            def run_player():
                try:
                    vista_model.play_loop(self.session, self.runtime, self.backend)
                except Exception as exc:  # noqa: BLE001
                    self.player_error = f'{type(exc).__name__}: {exc}'
                finally:
                    self.channel.close(ToolReply('VISTA player ended.', success=False, finished=True))

            self.thread = threading.Thread(target=run_player, name='vista-player', daemon=True)
            self.thread.start()

        def _why(self) -> str:
            return (getattr(self, 'player_error', None) or self.runtime.failure
                    or f'runtime status {self.runtime.status.value}')

        def decide(self, observation, mission):
            if self.calls >= self.max_calls:
                raise RuntimeError('Model decision budget exhausted')
            sensors = self.describe(observation)
            bundle, text, resolution = self._evidence(observation, sensors)
            if self.session is None:
                self._start(mission, bundle, text, resolution)
            else:
                self.session.current, self.session.current_text = bundle, text
                if self.channel.owed():
                    self.channel.deliver(ToolReply(EVENT + '\n' + text, observation=bundle,
                                                   event_text=EVENT))
            self.last_request = dict(mission=mission, decision=self.calls + 1,
                                     decision_budget=self.max_calls, observation=sensors,
                                     method='vista')
            self.last_response = None
            start = time.monotonic()
            while True:
                arguments = self.channel.take(15)
                if arguments is None:
                    if not self.thread.is_alive():
                        raise RuntimeError(f'VISTA player stopped: {self._why()}')
                    if time.monotonic() - start > timeout:
                        self.calls += 1
                        raise CodexPolicyError('VISTA play timed out')
                    continue
                try:
                    action, repeat = self.decode(dict(arguments))
                except (ValueError, TypeError, KeyError) as e:
                    self.calls += 1
                    self.rejected += 1
                    self.channel.deliver(ToolReply(f'Invalid action, nothing executed: {e}',
                                                   success=False))
                    if self.calls >= self.max_calls:
                        raise RuntimeError('Model decision budget exhausted') from e
                    continue
                self.calls += 1
                self.last_response = dict(status='completed', model=model,
                                          latency_seconds=time.monotonic() - start,
                                          output_text=json.dumps(arguments),
                                          rejected_so_far=self.rejected)
                keys = getattr(self, 'history_keys', ('text', 'proprio'))
                self.history.append(dict(observation={k: sensors[k] for k in keys if k in sensors},
                                         action=arguments))
                return action, repeat

        def finish(self) -> dict[str, Any]:
            audit: dict[str, Any] = dict(vista=vista_info, transport=transport,
                                         decisions=self.calls, rejected=self.rejected,
                                         plays=self.channel.plays)
            if self.session is None:
                return audit
            self.session.finished = True
            if self.channel.owed():
                self.channel.deliver(ToolReply(EVENT + ' The episode has ended.', finished=True,
                                               event_text=EVENT + ' The episode has ended.'))
            self.channel.close(ToolReply('The episode has ended.', success=False, finished=True))
            self.thread.join(JOIN_SECONDS)
            closer = threading.Thread(target=self.runtime.close, daemon=True)
            closer.start()
            closer.join(JOIN_SECONDS)
            usage = [r for r in self.backend.usage_reports if r]
            audit.update(player_alive=self.thread.is_alive(), runtime_closed=not closer.is_alive(),
                         status=self.runtime.status.value, failure=self._why()
                         if self.runtime.failure or getattr(self, 'player_error', None) else None,
                         vista_usage=self.runtime.usage, backend_segments=len(self.backend.usage_reports),
                         tokens={k: sum(int(r.get(k) or 0) for r in usage if isinstance(r, dict))
                                 for k in ('input_tokens', 'cached_input_tokens', 'output_tokens',
                                           'reasoning_output_tokens')})
            return audit

    NativeVista.__name__ = f'NativeVista{base.__name__}'
    return NativeVista

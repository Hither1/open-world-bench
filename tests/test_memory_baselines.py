"""Tests for the unified memory-free ModelPolicy interface and migrated memory baselines."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from owb.bench.baselines import guest_dessert_model as gdm
from owb.bench.baselines import lemon_tart_interact as lti
from owb.bench.baselines import lemon_tart_model as ltm
from owb.bench.baselines import lemon_tart_skills as lts
from owb.bench.baselines import memory as mem_pkg
from owb.bench.baselines import prolong as owb_prolong
from owb.bench.baselines import skylands_model as sm
from owb.bench.baselines import teyvat_model as tm
from owb.bench.baselines import wildlands_model as wm
from owb.bench.baselines.memory.policy import Method, Step, Task, native_policy
from owb.bench.baselines.memory.prolong import EnvRef, prolong_policy
from owb.bench.baselines.memory.sash import FORCED, Sash
from owb.bench.baselines.memory.shim import Shim, _strict, flatten
from owb.bench.baselines.model_policy import ModelPolicy

ALL_ENV_POLICIES = (
    wm.WildlandsPolicy,
    sm.SkylandsModelPolicy,
    tm.TeyvatPolicy,
    ltm.LemonTartModelPolicy,
    lts.LemonTartSkillPolicy,
    lti.LemonTartMiddlePolicy,
    gdm.GuestModelPolicy,
    gdm.GuestSkillPolicy,
    gdm.GuestMiddlePolicy,
)

BASELINE_MODULES = ("dc", "ace", "rbank", "amem", "mem0", "sash", "mirix", "prolong", "vista")


def test_wildlands_model_policy_is_dropped():
    assert not hasattr(wm, "WildlandsModelPolicy")


@pytest.mark.parametrize("policy_cls", ALL_ENV_POLICIES)
def test_every_env_policy_is_memory_free_and_self_describing(policy_cls):
    assert issubclass(policy_cls, ModelPolicy)
    pol = policy_cls(None)
    s = pol.schema()
    assert "memory" not in s["properties"] and "memory" not in s["required"]
    assert pol.interface.strip()
    assert "replacement memory" not in pol.guide.lower()
    assert set(pol.neutral_entry) == set(s["properties"])
    action, repeat = pol.decode(dict(pol.neutral_entry))
    assert action is not None and repeat == 1


def test_baselines_have_zero_cross_baseline_imports():
    root = Path(mem_pkg.__file__).parent
    for mod_name in BASELINE_MODULES:
        tree = ast.parse((root / f"{mod_name}.py").read_text())
        others = set(BASELINE_MODULES) - {mod_name}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                target = (node.module or "").split(".")[-1]
                assert target not in others, f"{mod_name}.py imports {target}"
                for alias in node.names:
                    assert alias.name not in others, f"{mod_name}.py imports {alias.name}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[-1] not in others


@pytest.mark.parametrize("policy_cls", ALL_ENV_POLICIES)
def test_native_policy_and_sash_work_uniformly_across_all_envs(policy_cls, tmp_path):
    # No-memory control via native_policy
    wrapped = native_policy(policy_cls, Method(), tmp_path)
    pol = wrapped(None)
    s = pol.schema()
    assert "thought" in s["properties"] and "memory" not in s["properties"]
    assert _strict(s)
    payload = dict(pol.neutral_entry, thought="check state")
    action, repeat = pol.decode(payload)
    assert action is not None and repeat == 1
    with pytest.raises(ValueError):
        pol.decode(dict(payload, memory="forbidden"))

    # SASH guide adaptation works cleanly on every env
    sash = Sash("fake", rounds=2, window=4, force=4, images="rounds")
    sash.out = tmp_path
    sash_wrapped = native_policy(policy_cls, sash, tmp_path)
    assert "Operating mode: Adaptive Thinking" not in sash_wrapped(None).guide  # injected via context()
    assert "Adaptive Thinking rules below" in sash_wrapped(None).guide


@pytest.mark.parametrize("policy_cls", ALL_ENV_POLICIES)
def test_prolong_prompt_and_parsing_work_uniformly_across_all_envs(policy_cls, tmp_path):
    class DummyBackend:
        name, model, effort, timeout, auth = "fake", "fake-model", "high", 60, "none"
        tools_line, view_hint = "shell", "View frames"
        session_id = None

        def mounts(self, private):
            return (), (private,), {}

    pol = owb_prolong.ProLongPolicy(policy_cls(None), DummyBackend(), tmp_path / policy_cls.__name__,
                                    mission="Complete the task.", action_cap=5)
    assert "memory note" not in pol.system_prompt.lower()
    entries, error = pol._parse(json.dumps({"actions": [{}]}))
    assert error is None and len(entries) == 1
    assert entries[0][2] == dict(policy_cls.neutral_entry)


@pytest.mark.parametrize("policy_cls", ALL_ENV_POLICIES)
def test_vista_guide_and_play_schema_work_uniformly_across_all_envs(policy_cls):
    from owb.scripts.vista_model import DEFAULT_VISTA, import_vista
    if not (DEFAULT_VISTA / "src" / "vista").is_dir():
        pytest.skip("VISTA checkout not present in .cache/vista")
    import_vista()
    from owb.bench.baselines.vista_course import play_schema, vista_guide

    guide = vista_guide(policy_cls)
    assert "`play` tool" in guide
    assert "Return only JSON" not in guide
    assert "memory note" not in guide.lower()
    s = play_schema(policy_cls(None))
    assert "memory" not in s["properties"] and set(s["properties"]) == set(policy_cls.neutral_entry)


def test_sash_rounds_sawtooth_and_forcing(tmp_path):
    m = Sash("x", rounds=2, window=4, force=4, images="rounds")
    m.out = tmp_path
    task, forced = Task(1, "m", "obj"), []
    for i, th in enumerate(["a", "", "", "b", "", "", "", "c"], 1):
        system, _ = m.context(task, {})
        forced.append(FORCED in system)
        step = Step(i, "obj", {"text": f"t{i}", "proprio": {"x": i}}, th,
                    {"command": "none", "repeat": 1}, frame=b"png%d" % i)
        m.after_decision(task, step)
    assert forced == [False, False, False, False, False, False, False, True]
    assert [s.decision for s in m.episodic] == [4, 8]
    assert m.recent == []
    assert m.counts["dropped_rounds"] == 1 and m.counts["forced"] == 1


def test_shim_roundtrip(tmp_path):
    openai = pytest.importorskip("openai")

    class FakeChat:
        model = "fake"

        def complete(self, messages, response_format=None):
            return json.dumps({"echo": flatten(messages)[0][:40]}), {"prompt_tokens": 3, "completion_tokens": 2}

    with Shim(FakeChat(), tmp_path / "llm") as shim:
        shim.label = "t.x"
        client = openai.OpenAI()
        r = client.chat.completions.create(
            model="m",
            messages=[{"role": "system", "content": "SYS"}, {"role": "user", "content": "hello"}],
            response_format={"type": "json_object"},
        )
        assert json.loads(r.choices[0].message.content)["echo"].startswith("SYS")
        assert shim.audit()["by_label"] == {"t.x": 1}


@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap unavailable")
def test_native_prolong_runs_on_wildlands_campaign_runner(tmp_path, monkeypatch):
    from dataclasses import replace
    from owb.bench import campaign_runner as cr
    from owb.env.wildlands_reference import WildlandsReferenceEnv

    monkeypatch.setattr(WildlandsReferenceEnv, "render", lambda _: np.zeros((180, 320, 3), np.uint8))

    class ScriptedBackend:
        name, model, effort, timeout, auth = "fake", "fake-model", "high", 60, "none"
        executable, account_home = "/bin/true", Path("/nonexistent")
        view_hint, tools_line = "View frames", "shell"

        def __init__(self):
            self.session_id = "s1"

        def mounts(self, private):
            return (), (private,), {}

        def call(self, sandbox, prompt, system_prompt, transcript):
            Path(transcript).write_text("")
            (sandbox.workspace / "actions.json").write_text(json.dumps({
                "actions": [{"command": "inspect", "target": 1}, {"move": [1, 0], "repeat": 2}]
            }))
            return owb_prolong.AgentResult(text="plan", session_id="s1", usage={},
                                           tools=["shell"], duration_seconds=0.1)

    ref = EnvRef()
    ndir = tmp_path / "prolong-meta"
    ndir.mkdir()
    pol_cls = prolong_policy(cr.WILDLANDS.policy, ndir, backend_factory=ScriptedBackend,
                             env_ref=ref, retries=None, action_cap=5)
    course = replace(cr.WILDLANDS, policy=pol_cls, make_env=ref.wrap(cr.WILDLANDS.make_env))
    summary = cr.run("a", tmp_path / "ep", None, max_calls=1, max_actions=10,
                     transport="test", course=course)
    assert summary["milestones_completed"] == 1
    assert json.loads((tmp_path / "ep" / "verification.json").read_text())["replay_verified"]
    audit = pol_cls.live[-1].finish()
    assert audit["agent_calls"] == 1 and audit["decisions"] == 1

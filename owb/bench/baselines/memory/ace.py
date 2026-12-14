"""ACE (Zhang et al. 2025) as its released agent path runs it: ace-appworld, online, no ground truth.

Released code: github.com/ace-agent/ace @ 82709de, whose agent experiments are the
`ace-appworld` submodule @ 9f3e921 (`$MDB_ACE_APPWORLD`, default
`/n/netscratch/sham_lab/Lab/chloe00/mdb-vendor/ace-appworld`). The paper's online agent
configuration is `experiments/configs/ACE_online_no_GT.jsonnet`: agent `ace_adaptation_react`,
`max_steps` 40, the no-GT reflector. Followed as released (`experiments/code/ace/`):
    generator   the playbook is shown in the task's first user turn under the generator
                prompt's own words ("**Playbook**: - Read the **Playbook** first, ...",
                `### PLAYBOOK BEGIN` / `### PLAYBOOK END`); it is fixed for the task, as
                `initialize()` renders it once per task
    after task  only when the task was completed (`adaptation_agent.solve_task_wo_gt`: a task
                that runs out of steps is not curated): `reflector_call()` with
                `appworld_react_reflector_no_gt_prompt.txt` filled as released, then
                `curator_call()` with `appworld_react_curator_prompt.txt`, both followed by the
                "=== FULL CONVERSATION HISTORY ===" listing; the curator reply is parsed with
                the released `playbook.extract_json_from_text`, validated as released (ADD only,
                the eight allowed sections) and applied with `playbook.apply_curator_operations`
    step limit  40 decisions per task

Changed, and why:
    - The actor is OWB's per-decision agent, not the AppWorld ReAct code agent: AppWorld's
      Python REPL, API docs and few-shot demonstrations do not exist in OWB. The conversation
      the reflector and curator read is the task as the actor lived it: the task instruction,
      then per decision the actor's reasoning and action (ASSISTANT) and the observation that
      followed ("Output:" with the observation text, as AppWorld's execution output) (USER).
    - The initial playbook is `appworld_initial_playbook.txt`'s section headers without its
      bullets (they are AppWorld API advice); the curator's sections are unchanged.
    - LLM calls go through the OpenAI client to the actor's model (`mdb.native.shim`) instead of
      `lite_llm_generator.py` (which hard-codes a SambaNova endpoint); the messages are the same.
    - The reflector and curator prompts are AppWorld's, verbatim, examples included.
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
import types
from pathlib import Path
from typing import Any

from .policy import Method, Task

APPWORLD = Path(os.environ.get("MDB_ACE_APPWORLD",
                               "/n/netscratch/sham_lab/Lab/chloe00/mdb-vendor/ace-appworld"))
PKG = "_ace_appworld_9f3e921"
ALLOWED = {"strategies_and_hard_rules", "apis_to_use_for_specific_information",
           "useful_code_snippets_and_templates", "common_mistakes_and_correct_strategies",
           "problem_solving_heuristics_and_workflows", "verification_checklist",
           "troubleshooting_and_pitfalls", "others"}       # adaptation_react.py:322-331
PLAYBOOK_INTRO = ("You are also provided with a curated playbook of strategies, API-specific "
                  "information, common mistakes, and proven solutions to help you solve the task "
                  "effectively.\n\n**Playbook**: - Read the **Playbook** first, then execute the "
                  "task by explicitly leveraging each relevant section:\n### PLAYBOOK BEGIN\n"
                  "{playbook}\n### PLAYBOOK END")    # appworld_react_generator_prompt.txt


def _released(name: str) -> types.ModuleType:
    """Load `experiments/code/ace/<name>.py` under a private package, without the package's
    `__init__` (which imports the appworld runtime)."""
    code = APPWORLD / "experiments" / "code" / "ace"
    if PKG not in sys.modules:
        pkg = types.ModuleType(PKG)
        pkg.__path__ = [str(code)]
        sys.modules[PKG] = pkg
    full = f"{PKG}.{name}"
    if full not in sys.modules:
        spec = importlib.util.spec_from_file_location(full, code / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
    return sys.modules[full]


def _headers_only(playbook: str) -> str:
    return "\n".join(line for line in playbook.splitlines()
                     if not re.match(r"\s*\[[^\]]+\]", line)).strip() + "\n"


class ACE(Method):
    name, source, max_steps = "ace", "ace-agent/ace@82709de + ace-appworld@9f3e921", 40

    def __init__(self, model: str) -> None:
        if not (APPWORLD / "experiments" / "prompts").is_dir():
            raise FileNotFoundError(f"{APPWORLD}: clone ace-appworld @9f3e921 there")
        self.pb = _released("playbook")
        prompts = APPWORLD / "experiments" / "prompts"
        self.reflector_prompt = (prompts / "appworld_react_reflector_no_gt_prompt.txt").read_text()
        self.curator_prompt = (prompts / "appworld_react_curator_prompt.txt").read_text()
        initial = (APPWORLD / "experiments" / "playbooks" / "appworld_initial_playbook.txt").read_text()
        self.playbook = _headers_only(initial)
        self.next_global_id = self.pb.get_next_global_id(self.playbook)
        self.model = model
        self.task_playbook = self.playbook
        self.curations: list[dict[str, Any]] = []
        from openai import OpenAI
        self.client = OpenAI()

    def _generate(self, content: str) -> str:
        r = self.client.chat.completions.create(model=self.model,
                                                messages=[{"role": "user", "content": content}])
        return r.choices[0].message.content or ""

    def start_task(self, task: Task) -> None:
        self.task_playbook = self.playbook          # rendered once per task

    def context(self, task: Task, sensors: dict[str, Any]) -> tuple[str, str]:
        return "", PLAYBOOK_INTRO.format(playbook=self.task_playbook) + f"\n\nTask: {task.query()}"

    @staticmethod
    def history(task: Task) -> str:
        msgs = [("user", task.query() + "\n\n")]
        for s in task.steps:
            msgs.append(("assistant", f"{s.thought}\n\nAction:\n```json\n{s.action_text()}\n```\n\n"))
            if s.result_text is not None:
                msgs.append(("user", f"Output:\n```\n{s.result_text[:20000]}```\n\n"))
        out = "\n\n=== FULL CONVERSATION HISTORY ===\n"
        for i, (role, content) in enumerate(msgs):
            out += f"[{i}] {role.upper()}: {content}\n\n"
        return out

    def end_task(self, task: Task) -> dict[str, Any]:
        if not task.advanced:
            return {"curated": False, "why": "task not completed (no curation, as released)"}
        history = self.history(task)
        reflector = (self.reflector_prompt
                     .replace("{{ground_truth_code}}", "")
                     .replace("{{test_report}}", "")
                     .replace("{{generated_code}}", "See full conversation history below")
                     .replace("{{generated_rationale}}", "See full conversation history below")
                     .replace("{{spec_or_api_docs}}", "See full conversation history below")
                     .replace("{{execution_error}}", "See full conversation history below")
                     .replace("{{playbook}}", self.playbook or "N/A")
                     .replace("{{previous_reflection}}", "N/A")) + history
        self.llm_label("reflector")
        reasoning = self._generate(reflector)
        content = self.curator_prompt.format(
            initial_generated_code="See full conversation history below",
            final_generated_code="See full conversation history below",
            guidebook=reasoning, current_playbook=self.playbook,
            question_context=task.query(), gt=None) + history
        self.llm_label("curator")
        raw = self._generate(content)
        info: dict[str, Any] = {"curated": True}
        try:
            ops = self.pb.extract_json_from_text(raw, "operations")
            if not ops or not isinstance(ops.get("reasoning"), str) \
                    or not isinstance(ops.get("operations"), list):
                raise ValueError("curator JSON missing reasoning/operations")
            kept = []
            for op in ops["operations"]:
                if not isinstance(op, dict) or op.get("type") != "ADD" \
                        or not {"type", "section", "content"} <= set(op):
                    raise ValueError(f"invalid operation {op!r}"[:200])
                sec = str(op["section"]).strip().lower().replace(" ", "_").replace("&", "and").rstrip(":")
                if sec in ALLOWED:
                    kept.append(op)
            self.playbook, self.next_global_id = self.pb.apply_curator_operations(
                self.playbook, kept, self.next_global_id)
            info.update(added=len(kept), proposed=len(ops["operations"]))
        except Exception as e:  # noqa: BLE001 - released code skips the curation and continues
            info.update(added=0, error=f"{type(e).__name__}: {e}"[:300])
        self.curations.append(dict(task=task.index, **info))
        (self.out / "playbook.txt").write_text(self.playbook)
        return info

    def state(self) -> dict[str, Any]:
        return {"playbook": self.playbook, "curations": self.curations}


METHOD = ACE

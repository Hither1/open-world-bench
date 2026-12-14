"""Dynamic Cheatsheet, cumulative (DC-Cu; Suzgun et al. 2025), as `run_benchmark.py` runs it.

Released code: github.com/suzgunmirac/dynamic-cheatsheet @ 5cfe3c3 (`$MDB_BASELINES/
dynamic-cheatsheet`). Called as released, imported from the clone:
    model       `dynamic_cheatsheet.language_model.LanguageModel("openai/<model>")`, whose
                `UnifiedLLMClient` builds the official OpenAI client (it honours
                OPENAI_BASE_URL, which points at the actor's model through `mdb.native.shim`)
    generator   the cheatsheet is shown with the generator prompt's own block
                (`prompts/generator_prompt.txt`: "CHEATSHEET:\\n'''\\n...\\n'''"), fixed for the
                query; it starts as "(empty)" (`run_benchmark.py:171`)
    curator     after every query, the curator step of `advanced_generate`'s
                `DynamicCheatsheet_Cumulative` branch (`language_model.py:423-431`): the
                released curator prompt (`prompts/curator_prompt_for_dc_cumulative.txt`) with
                [[QUESTION]], [[MODEL_ANSWER]], [[PREVIOUS_CHEATSHEET]], sent through
                `LanguageModel.generate(..., max_tokens=2*2048, allow_code_execution=False)`,
                then `utils.extractor.extract_cheatsheet` (keeps the old one if the tag is missing)
    question    "Question #k:\\n<input>" (`run_benchmark.py:239`)

Changed, and why:
    - A "query" is an OWB task: the span in which one objective is pursued, capped at 30
      decisions (DC's benchmarks are single-answer problems with no step limit; 30 is
      ReasoningBank's per-task limit, used here so the cheatsheet is curated at a comparable
      rate). Its [[MODEL_ANSWER]] is what the actor produced over the task: per decision its
      reasoning, its action and the observation that followed.
    - The generator is OWB's per-decision agent, not DC's single-shot solver prompt: the rest
      of `generator_prompt.txt` (Python execution with "EXECUTE CODE!", "FINAL ANSWER" in
      <answer> tags) has no counterpart in an embodied episode.
"""
from __future__ import annotations

from typing import Any

from .policy import Method, Task
from .vendor import on_path, vendor

REPO = "dynamic-cheatsheet"
MAX_TOKENS = 2048                           # run_benchmark.py default; the curator gets 2x


class DynamicCheatsheet(Method):
    name, source, max_steps = "dc", "suzgunmirac/dynamic-cheatsheet@5cfe3c3", 30

    def __init__(self, model: str) -> None:
        root = vendor(REPO)
        on_path(root)
        from dynamic_cheatsheet.language_model import LanguageModel
        from dynamic_cheatsheet.utils.extractor import extract_cheatsheet
        self.lm = LanguageModel(model_name=f"openai/{model}")
        self.extract = extract_cheatsheet
        self.template = (root / "prompts" / "curator_prompt_for_dc_cumulative.txt").read_text()
        self.cheatsheet = "(empty)"
        self.task_cheatsheet = self.cheatsheet
        self.versions = 0
        self.queries = 0

    def start_task(self, task: Task) -> None:
        self.task_cheatsheet = self.cheatsheet

    def context(self, task: Task, sensors: dict[str, Any]) -> tuple[str, str]:
        return "", f"CHEATSHEET:\n'''\n{self.task_cheatsheet}\n'''"

    @staticmethod
    def answer(task: Task) -> str:
        parts = []
        for s in task.steps:
            parts.append(f"Decision {s.decision}\nReasoning: {s.thought}\nAction: {s.action_text()}")
            if s.result_text is not None:
                parts.append(f"Observation after the action:\n{s.result_text}")
        return "\n\n".join(parts)

    def end_task(self, task: Task) -> dict[str, Any]:
        if not task.steps:
            return {"skipped": "no steps"}
        self.queries += 1
        question = f"Question #{self.queries}:\n{task.query()}"
        prompt = (self.template.replace("[[QUESTION]]", question)
                  .replace("[[MODEL_ANSWER]]", self.answer(task))
                  .replace("[[PREVIOUS_CHEATSHEET]]", self.cheatsheet))
        self.llm_label("curator")
        out = self.lm.generate(history=[{"role": "user", "content": prompt}], temperature=0.0,
                               max_tokens=2 * MAX_TOKENS, allow_code_execution=False)
        new = self.extract(out, self.cheatsheet)
        changed = new != self.cheatsheet
        self.cheatsheet = new
        self.versions += int(changed)
        (self.out / "cheatsheet.txt").write_text(self.cheatsheet)
        return {"changed": changed, "chars": len(new)}

    def state(self) -> dict[str, Any]:
        return {"cheatsheet": self.cheatsheet, "versions": self.versions, "queries": self.queries}


METHOD = DynamicCheatsheet

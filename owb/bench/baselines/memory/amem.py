"""A-MEM (Xu et al. 2025) as its released evaluation agent runs it.

Released code: github.com/WujiangXu/A-mem @ f9a173d (`$MDB_BASELINES/A-mem`). The agent is the
released `test_advanced.advancedMemAgent` (with `memory_layer.AgenticMemorySystem` underneath,
all-MiniLM-L6-v2 embeddings, backend `openai`, `retrieve_k` 10, the defaults of
`evaluate_dataset`), imported from the clone and used through its own methods:
    store       `add_memory(content, time)` = `AgenticMemorySystem.add_note`: note analysis
                (keywords, context, tags), the k=5 neighbour search and the evolution decision
                (strengthen links, update neighbours), consolidation every 100 evolutions
    use         per question, `generate_query_llm(question)` (keywords), then
                `retrieve_memory(keywords, k=10)` = `find_related_memories_raw` (each hit plus its
                linked notes), given to the model as "Context:\\n<memories>" (`answer_question`)
LLM calls go through the released `OpenAIController` (the official OpenAI client, which
honours OPENAI_BASE_URL and reaches the actor's model through `mdb.native.shim`).

Mapping onto OWB: a conversation turn ("Speaker X says : ...", added with its session time)
becomes one decision: the observation the agent was shown, its reasoning and action, and the
observation that followed, added once that outcome is seen, with "decision N" as its time.
The question before each decision is the mission, the current objective and the observation
text; its context is put before the observation. While the store is empty, retrieval is
skipped (it would return nothing; the keyword call is not made). `test_advanced.py` imports
the evaluation metrics (`rouge_score`, `bert_score`) at its top; they are inert stubs, since
no answer is scored here.
"""
from __future__ import annotations

import json
from typing import Any

from .policy import Method, Step, Task
from .vendor import on_path, stub, vendor

REPO = "A-mem"
RETRIEVE_K = 10                    # test_advanced.evaluate_dataset default


class AMem(Method):
    name, source, max_steps = "amem", "WujiangXu/A-mem@f9a173d", None

    def __init__(self, model: str) -> None:
        on_path(vendor(REPO))
        stub("rouge_score", "rouge_score.rouge_scorer", "bert_score")
        from test_advanced import advancedMemAgent
        self.agent = advancedMemAgent(model, "openai", RETRIEVE_K, 0.5)
        self.notes = 0
        self.last_keywords = ""

    def context(self, task: Task, sensors: dict[str, Any]) -> tuple[str, str]:
        if not self.agent.memory_system.memories:
            return "", ""
        raw_text = sensors.get("text", "")
        obs_text = json.dumps(raw_text, allow_nan=False) if isinstance(raw_text, dict) else str(raw_text)
        question = f"{task.query()}\nObservation: {obs_text}"
        self.llm_label("keywords")
        self.last_keywords = self.agent.generate_query_llm(question)
        context = self.agent.retrieve_memory(self.last_keywords, k=RETRIEVE_K)
        return "", f"Context:\n{context}" if context else ""

    def after_decision(self, task: Task, step: Step) -> None:
        content = (f"Speaker environment says : {step.obs_text()}\n"
                   f"Speaker agent says : {step.thought} Action: {step.action_text()}")
        if step.result_text is not None:
            content += f"\nSpeaker environment says : {step.result_text}"
        self.llm_label("add_note")
        self.agent.add_memory(content, time=f"decision {step.decision}")
        self.notes += 1

    def state(self) -> dict[str, Any]:
        ms = self.agent.memory_system
        return {"notes": self.notes, "evolutions": ms.evo_cnt, "last_keywords": self.last_keywords,
                "memories": [{"id": m.id, "time": m.timestamp, "keywords": m.keywords,
                              "context": m.context, "tags": m.tags, "links": m.links,
                              "content": m.content[:500]} for m in ms.memories.values()]}


METHOD = AMem

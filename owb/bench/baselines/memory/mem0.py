"""Mem0 (Chhikara et al. 2025) as its library runs: `Memory.search` before a turn, `Memory.add`
after it.

Released code: github.com/mem0ai/mem0 @ a330119, package `mem0ai` 2.2.1, imported from the
clone (`$MDB_BASELINES/mem0`) and run unmodified. The agent loop is the README's
`chat_with_memories` (README.md:205-224):
    before a turn   `memory.search(query=<message>, filters={"user_id": ...}, top_k=3)`, listed
                    as "- <memory>" lines under "User Memories:" in the system prompt
    after a turn    `memory.add([user message, assistant reply], user_id=...)`, which runs the
                    library's own extraction (the v2 additive pipeline at this commit)
Configuration, all through `Memory.from_config`:
    llm             provider `openai`, the actor's model, reached through OPENAI_BASE_URL
                    (`mdb.native.shim`)
    embedder        provider `huggingface` with its default model (multi-qa-MiniLM-L6-cos-v1)
                    instead of the default OpenAI `text-embedding-3-small`, which needs an API key
    vector store    `qdrant` in local on-disk mode under the run folder; history in SQLite there

Mapping onto OWB: a turn is one decision. The user message is what the agent was shown (the
observation text, position and inventory); the assistant reply is the actor's reasoning and
action. `add` runs once the action's outcome is observed, with the observation that followed
appended to the reply, so the stored exchange carries its result. The search query is the
current observation text, the message the README searches with. Telemetry is off.
"""
from __future__ import annotations

import json
import os
from typing import Any

from .policy import Method, Step, Task
from .vendor import on_path, vendor

REPO = "mem0"
TOP_K = 3                      # README.md:209
USER = "owb-agent"


class Mem0(Method):
    name, source, max_steps = "mem0", "mem0ai/mem0@a330119", None

    def __init__(self, model: str) -> None:
        os.environ.setdefault("MEM0_TELEMETRY", "False")
        on_path(vendor(REPO))
        from mem0 import Memory
        self.Memory, self.model = Memory, model
        self.adds = 0
        self.last_hits: list[str] = []

    def bind(self, out, shim) -> None:
        super().bind(out, shim)
        store = self.out / "store"
        store.mkdir(parents=True, exist_ok=True)
        self.memory = self.Memory.from_config({
            "llm": {"provider": "openai", "config": {"model": self.model,
                                                     "openai_base_url": os.environ["OPENAI_BASE_URL"]}},
            "embedder": {"provider": "huggingface", "config": {}},
            "vector_store": {"provider": "qdrant", "config": {
                "collection_name": "owb", "path": str(store / "qdrant"), "on_disk": True,
                "embedding_model_dims": 384}},
            "history_db_path": str(store / "history.db"),
        })

    def context(self, task: Task, sensors: dict[str, Any]) -> tuple[str, str]:
        self.llm_label("search")
        raw_text = sensors.get("text", "")
        query = json.dumps(raw_text, allow_nan=False) if isinstance(raw_text, dict) else str(raw_text)
        hits = self.memory.search(query=query, filters={"user_id": USER},
                                  top_k=TOP_K)
        self.last_hits = [h["memory"] for h in (hits or {}).get("results", [])]
        if not self.last_hits:
            return "", ""
        return "User Memories:\n" + "\n".join(f"- {m}" for m in self.last_hits), ""

    def after_decision(self, task: Task, step: Step) -> None:
        reply = f"{step.thought}\nAction: {step.action_text()}"
        if step.result_text is not None:
            reply += f"\nObservation after the action: {step.result_text}"
        self.llm_label("add")
        self.memory.add([{"role": "user", "content": step.obs_text()},
                         {"role": "assistant", "content": reply}], user_id=USER)
        self.adds += 1

    def state(self) -> dict[str, Any]:
        try:
            listed = self.memory.get_all(filters={"user_id": USER}, top_k=1000)
            memories = [m["memory"] for m in (listed or {}).get("results", [])]
        except Exception as e:  # noqa: BLE001
            memories = [f"get_all failed: {e}"]
        return {"adds": self.adds, "memories": memories, "last_hits": self.last_hits}


METHOD = Mem0

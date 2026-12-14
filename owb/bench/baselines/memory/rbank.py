"""ReasoningBank (Ouyang et al. 2025) as its released WebArena pipeline runs it.

Released code: github.com/google-research/reasoning-bank @ ed80611 (`$MDB_BASELINES/
reasoning-bank/WebArena`). Called as released, imported from the clone:
    retrieval   `memory_management.select_memory(n=1, ...)` and its `screening` (the query
                cache, the instruction prefix, top-1 by score), at the start of every task
                (`run.py:166-193`); the items of the selected record are joined by blank lines
    agent       the memory sentence of `agents/legacy/agent.py:132-137`, followed by the items,
                appended to the system prompt for the whole task
    judge       `autoeval.evaluator.Evaluator(...)(info, version="text")` with its prompt and
                parser (`autoeval/prompts.py`), after every task (`pipeline_memory.py`)
    extraction  `induce_memory.format_trajectory`, the trajectory framing and the judge's
                thoughts (`induce_memory.py:139-163`), `SUCCESSFUL_SI` / `FAILED_SI` at
                temperature 1.0 through the released `utils.clients.GPT_Client.one_step_chat`;
                one record per task, `memory_items = output.split("\\n\\n")`
    step limit  30 decisions per task (`run.py --max_steps` default)

Changed, and why:
    - Embeddings: `embed_query_with_gemini` (Vertex `gemini-embedding-001`) is replaced by a
      local sentence-transformers model, Qwen3-Embedding-0.6B by default, the smallest model
      of the family the repository's own `Qwen` path loads (Qwen3-Embedding-8B); it reads the
      same `Instruct: ...\\nQuery: ...` prefix. No Vertex account is used here.
    - The cloud SDKs imported at the top of `memory_management.py` and `utils/clients.py`
      (vertexai, google-genai, anthropic) are inert stubs; only the OpenAI client is used,
      and it reaches the actor's model through the local endpoint (`mdb.native.shim`).
    - Task, query, trajectory and page states come from OWB: a task is an objective (or 30
      decisions of it), the query is the mission plus the objective, a step's <think> is the
      actor's `thought` and its <action> the JSON action, a "page state" is the observation
      text shown to the agent (the judge reads the last five), and the bot response is
      "None", as OWB has no answer to return.
    - The task-search instruction says "web navigation queries" in the released code; it is
      kept verbatim.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .policy import Method, Step, Task
from .vendor import on_path, stub, vendor

REPO = "reasoning-bank"
EMBEDDER = os.environ.get("MDB_RBANK_EMBEDDER", "Qwen/Qwen3-Embedding-0.6B")
# agents/legacy/agent.py:135-137
INTRO = ("Below are some memory items that I accumulated from past interaction from the "
         "environment that may be helpful to solve the task. You can use it when you feel it's "
         "relevant. In each step, please first explicitly discuss if you want to use each memory "
         "item or not, and then take action.")


class ReasoningBank(Method):
    name, source, max_steps = "rbank", "google-research/reasoning-bank@ed80611", 30

    def __init__(self, model: str) -> None:
        root = vendor(REPO) / "WebArena"
        on_path(root)
        stub("vertexai", "vertexai.language_models", "google.genai", "google.genai.types",
             "anthropic")
        import torch
        from sentence_transformers import SentenceTransformer

        import memory_management as mm
        from autoeval.evaluator import Evaluator
        from induce_memory import format_trajectory
        from prompts.memory_instruction import FAILED_SI, SUCCESSFUL_SI
        from utils.clients import GPT_Client

        encoder = SentenceTransformer(EMBEDDER, device="cpu")

        def embed(query: str, dimensionality: int = 3072):     # replaces the Vertex call
            return torch.tensor(encoder.encode([query], normalize_embeddings=False),
                                dtype=torch.float32)

        mm.embed_query_with_gemini = embed
        self.mm, self.format_trajectory = mm, format_trajectory
        self.si = {"success": SUCCESSFUL_SI, "fail": FAILED_SI}
        self.client = GPT_Client(model_name=model)
        self.evaluator_cls = Evaluator
        self.bank: list[dict[str, Any]] = []
        self.items = ""

    def bind(self, out: Path, shim: Any) -> None:
        super().bind(out, shim)
        (self.out / "judge").mkdir(parents=True, exist_ok=True)
        self.bank_path = self.out / "memory.jsonl"
        self.cache_path = self.out / "embeddings.jsonl"
        self.cache_path.touch()
        self.evaluator = self.evaluator_cls({"model": self.client},
                                            log_save_path=str(self.out / "judge"))

    def start_task(self, task: Task) -> dict[str, Any]:
        self.llm_label("retrieve")
        picked = self.mm.select_memory(n=1, reasoning_bank=self.bank, cur_query=task.query(),
                                       task_id=str(task.index), cache_path=str(self.cache_path),
                                       prefer_model="gemini")
        self.items = "\n\n".join(i for r in picked or [] for i in r["memory_items"])
        return {"retrieved": [r["task_id"] for r in picked or []]}

    def context(self, task: Task, sensors: dict[str, Any]) -> tuple[str, str]:
        return (f"{INTRO}\n\n{self.items}" if self.items.strip() else ""), ""

    def end_task(self, task: Task) -> dict[str, Any]:
        if not task.steps:
            return {"skipped": "no steps"}
        thinks = [s.thought for s in task.steps]
        actions = [s.action_text() for s in task.steps]
        captions = [s.obs_text() for s in task.steps] + [task.steps[-1].result_text or ""]
        info = {"intent": task.query(), "response": "", "captions": captions, "thinks": thinks,
                "actions": actions, "traj_name": f"task-{task.index:04d}", "image_paths": []}
        self.llm_label("judge")
        verdict, _ = self.evaluator(info, "model", version="text")
        status = "success" if verdict.get("status", "").strip().lower() == "success" else "fail"
        trajectory = (f"**Query:** {task.query()}\n\n**Trajectory:**\n"
                      + self.format_trajectory(thinks, actions))
        if verdict.get("thoughts"):
            label = "succeeded" if status == "success" else "failed"
            trajectory += f"\n\nThe task {label} because: {verdict['thoughts']}"
        self.llm_label("extract")
        generated, _ = self.client.one_step_chat(trajectory, system_msg=self.si[status],
                                                 temperature=1.0)
        record = {"task_id": str(task.index), "query": task.query(), "think_list": thinks,
                  "action_list": actions, "status": status,
                  "memory_items": generated.split("\n\n"), "end": task.end}
        self.bank.append(record)
        with open(self.bank_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        return {"status": status, "chunks": len(record["memory_items"])}

    def state(self) -> dict[str, Any]:
        return {"records": len(self.bank), "embedder": EMBEDDER,
                "statuses": [r["status"] for r in self.bank]}


METHOD = ReasoningBank

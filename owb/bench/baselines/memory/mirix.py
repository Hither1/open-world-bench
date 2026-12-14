"""MIRIX-2.0 (Wang & Chen 2025, arXiv 2507.07957) in its agent-centric mode, as its server runs it:
task sessions are stored, every fifth ended session fires a skill learning run (distiller ->
experiences -> curator -> versioned skills), and each task starts with a gated hybrid
retrieval of skills, rendered by MIRIX's own renderer into the agent's prompt.

Released code: github.com/Mirix-AI/MIRIX @ 9077e4b (the commit that reports the MIRIX-2.0
ALFWorld / WebShop results), cloned at `$MDB_MIRIX`, run unmodified as its own process
(`scripts/start_server.py`, uvicorn and the real FastAPI lifespan) in its own venv
(`$MDB_MIRIX_PY`), on a Postgres 16 + pgvector started for the run (`$MDB_PG_BIN`) under the
run folder. Redis and graph memory are off (the defaults).

The agent-centric harness (`evals/skill_bench`) is not public: it stays on the unpublished
branch `skill-bench-public-repro` (commit 09bcca5). What it does is read from the released
end-to-end test that checks MIRIX against it (`tests/test_skill_learning_e2e_pg.py`, "MIRIX runs
the way the eval harness runs it"), and this adapter makes the same calls:
    set-up        a client with an API key (since 8025a1a every route needs one: the first
                  `/admin/auth/register` bootstraps an admin client, its token makes the key),
                  `/agents/meta/initialize` with `llm_config` and `embedding_config` only
                  (`update_agents: false`), `/users/create_or_get`
    task start    `/memory/retrieve/conversation` with the task's first message,
                  `memory_types=['procedural']`, `limit=10`, the task's `session_id`; the reply is
                  rendered by `mirix.client.render.render_retrieved_memories` ("the harness's
                  injection") and put in the system instructions, fixed for the task
    each message  `/memory/add`, one message per call, `session_tag: "task"`, the task's
                  `session_id`, `chaining: true`; the first carries `agent_context` (the agent's
                  guide: "how the agent's prompt was built", shown to the distiller)
    task end      `/memory/sessions/{id}/close`; the server fires a learning run when five
                  ended sessions are pending (`SKILL_TRIGGER_SESSION_THRESHOLD`, released 5)
A task session is stored for skill learning only: the six memory agents (core, episodic,
semantic, resource, knowledge vault) are not run on it (`rest_api.add_memory`).

Mapping onto OWB: a message pair is one decision. The user message is what the agent was shown
(observation text, position, inventory; the frame is not sent, as for every other arm); the
assistant message is the actor's reasoning and action. When a task ends, the observation that
followed its last action is added as a last user message, so the transcript carries the
outcome the distiller grades (MIRIX grounds success/failure in the environment's own words; no
evaluator signal is sent).

What had to change:
  - LLM: MIRIX's `openai` endpoint type pointed at `mdb.native.shim` (the actor's model, login
    and effort). Its curator and topic extraction use forced function calls, which `codex exec`
    lacks; the shim answers them as structured output and returns OpenAI `tool_calls`
    (`Shim.tools`). MIRIX's own retries are off (`MIRIX_LLM_MAX_RETRIES=0`): the shim already
    retries transient Codex failures.
  - Embeddings: the harness's `google/gemini-embedding-001` (3072-d) through OpenRouter is
    replaced by local Qwen3-Embedding-0.6B (1024-d, ReasoningBank's arm's substitute), served
    by the shim at `/v1/embeddings` for MIRIX's `openrouter` embedding type.
  - Step limit: the harness's is not released. A task ends after 50 decisions, ALFWorld's
    standard episode budget (one of the two agent-centric benchmarks MIRIX-2.0 reports).
  - `context_window` 200k, `max_output_tokens` 32k (the harness's values are not released;
    they size MIRIX's distiller chunks and curator batches).
"""
from __future__ import annotations

import atexit
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from .policy import Method, Step, Task

SCRATCH = Path("/n/netscratch/sham_lab/Lab/chloe00")
REPO = Path(os.environ.get("MDB_MIRIX", SCRATCH / "mdb-vendor" / "mirix"))
PY = os.environ.get("MDB_MIRIX_PY", str(SCRATCH / "envs" / "mirix" / "bin" / "python"))
PG_BIN = Path(os.environ.get("MDB_PG_BIN", SCRATCH / "envs" / "pg16" / "bin"))
TIKTOKEN = os.environ.get("MDB_TIKTOKEN_CACHE", str(SCRATCH / "tiktoken-cache"))
EMBEDDER = os.environ.get("MDB_MIRIX_EMBEDDER", "Qwen/Qwen3-Embedding-0.6B")
COMMIT = "9077e4b"
LIMIT = 10                      # the harness's retrieve limit (e2e test `_check_retrieval`)
CONTEXT_WINDOW, MAX_OUTPUT = 200_000, 32_000
CLIENT, USER = "owb-client", "owb-agent"
HTTP_TIMEOUT = 7200.0           # a retrieval waits for a topic-extraction call (and its retries)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def label_of(body: dict[str, Any]) -> str:
    """Which MIRIX component sent a model request (they run on the server's own schedule)."""
    names = {(t.get("function") or t).get("name", "") for t in body.get("tools") or []}
    if "update_topic_and_time" in names:
        return "mirix.extract"
    if names & {"finish_memory_update", "experience_triage"} or any(
            n.startswith("skill_") for n in names):
        return "mirix.curate"
    first = (body.get("messages") or [{}])[0].get("content")
    text = first if isinstance(first, str) else " ".join(
        p.get("text", "") for p in first or [] if isinstance(p, dict))
    if "Experience Distiller" in text[:500]:
        return "mirix.distill"
    return "mirix.other"


class Services:
    """Postgres and the MIRIX server for one run, stopped at exit."""

    def __init__(self, root: Path, shim_url: str) -> None:
        self.root, self.shim_url = root, shim_url
        self.data, self.sock = root / "pg" / "data", Path(tempfile.mkdtemp(prefix="mdb-pg-",
                                                                           dir="/tmp"))
        self.pg_port, self.port = _free_port(), _free_port()
        self.server: subprocess.Popen | None = None
        self.pg_up = False

    def _pg(self, *args: str) -> None:
        subprocess.run([str(PG_BIN / args[0]), *args[1:]], check=True, capture_output=True,
                       text=True, timeout=300)

    def start(self) -> str:
        (self.root / "pg").mkdir(parents=True, exist_ok=True)
        self._pg("initdb", "-D", str(self.data), "-U", "mirix", "--auth=trust", "-E", "UTF8")
        self._pg("pg_ctl", "-D", str(self.data), "-l", str(self.root / "pg" / "postgres.log"),
                 "-o", f"-p {self.pg_port} -k {self.sock} -c listen_addresses=127.0.0.1", "-w",
                 "start")
        self.pg_up = True
        atexit.register(self.stop)
        psql = ("psql", "-h", "127.0.0.1", "-p", str(self.pg_port), "-U", "mirix", "-v",
                "ON_ERROR_STOP=1", "-q")
        self._pg(*psql, "-d", "postgres", "-c", "CREATE DATABASE mirix")
        self._pg(*psql, "-d", "mirix", "-c", "CREATE EXTENSION IF NOT EXISTS vector; "
                 "CREATE EXTENSION IF NOT EXISTS pg_trgm; "
                 'CREATE EXTENSION IF NOT EXISTS "uuid-ossp";')
        home = self.root / "home"
        home.mkdir(exist_ok=True)
        env = {k: os.environ[k] for k in ("PATH", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE")
               if k in os.environ}
        env.update(HOME=str(home), MIRIX_PG_URI=(
            f"postgresql+pg8000://mirix:mirix@127.0.0.1:{self.pg_port}/mirix"),
            MIRIX_REDIS_ENABLED="false", MIRIX_LLM_MAX_RETRIES="0",
            MIRIX_LLM_TIMEOUT_SECONDS=str(int(HTTP_TIMEOUT)), NO_PROXY="127.0.0.1,localhost",
            no_proxy="127.0.0.1,localhost", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
            TIKTOKEN_CACHE_DIR=TIKTOKEN)
        log = open(self.root / "server.log", "ab")
        self.server = subprocess.Popen(
            [PY, str(REPO / "scripts" / "start_server.py"), "--host", "127.0.0.1", "--port",
             str(self.port), "--log-level", "warning"], cwd=REPO, env=env, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True)
        url = f"http://127.0.0.1:{self.port}"
        import httpx
        deadline = time.monotonic() + 900
        while True:
            if self.server.poll() is not None:
                raise RuntimeError(f"MIRIX server exited {self.server.returncode}; see "
                                   f"{self.root / 'server.log'}")
            try:
                if httpx.get(url + "/openapi.json", timeout=10, trust_env=False).status_code == 200:
                    return url
            except httpx.HTTPError:
                pass
            if time.monotonic() > deadline:
                raise RuntimeError("MIRIX server did not come up in 15 minutes")
            time.sleep(2)

    def stop(self) -> None:
        if self.server is not None and self.server.poll() is None:
            try:
                os.killpg(self.server.pid, signal.SIGTERM)
                self.server.wait(30)
            except Exception:  # noqa: BLE001
                try:
                    os.killpg(self.server.pid, signal.SIGKILL)
                except Exception:  # noqa: BLE001
                    pass
        if self.pg_up:
            self.pg_up = False
            try:
                self._pg("pg_ctl", "-D", str(self.data), "-m", "fast", "-w", "stop")
            except Exception:  # noqa: BLE001
                pass
        shutil.rmtree(self.sock, ignore_errors=True)


class Mirix(Method):
    name, source, max_steps = "mirix", f"Mirix-AI/MIRIX@{COMMIT}", 50

    def __init__(self, model: str) -> None:
        if not (REPO / "scripts" / "start_server.py").is_file():
            raise FileNotFoundError(f"{REPO}: clone Mirix-AI/MIRIX @ {COMMIT} there")
        from .vendor import load_file
        self.render = load_file(REPO / "mirix" / "client" / "render.py",
                                "mirix_render").render_retrieved_memories
        self.model = model
        self.agent_guide = ""
        self.session: str | None = None
        self.rendered: str | None = None
        self.added = 0
        self.tasks: list[dict[str, Any]] = []
        self.runs: list[str] = []

    # -- set-up ---------------------------------------------------------------------------
    def bind(self, out, shim) -> None:
        super().bind(out, shim)
        from sentence_transformers import SentenceTransformer
        import httpx
        encoder = SentenceTransformer(EMBEDDER, device="cpu")
        self.dim = int(encoder.get_sentence_embedding_dimension())
        shim.tools, shim.label_of = True, label_of
        shim.embedding_model = EMBEDDER
        shim.embedder = lambda text: encoder.encode([text])[0].tolist()
        self.services = Services(self.out / "mirix", shim.url)
        url = self.services.start()
        self.http = httpx.Client(base_url=url, trust_env=False,
                                 timeout=httpx.Timeout(HTTP_TIMEOUT, connect=30.0))
        # The README's set-up, done over HTTP: the first dashboard registration bootstraps an
        # admin client (and its organization); its dashboard token creates the API key that
        # every later call carries (routing headers establish no identity at this commit).
        reg = self.call("POST", "/admin/auth/register", {
            "name": CLIENT, "email": "owb-agent@localhost.invalid",
            "password": uuid.uuid4().hex})
        self.client_id = reg["client"]["id"]
        key = self.call("POST", f"/clients/{self.client_id}/api-keys", {"name": "owb"},
                        headers={"Authorization": f"Bearer {reg['access_token']}"})
        self.http.headers["X-API-Key"] = key["api_key"]
        agent = self.call("POST", "/agents/meta/initialize", {"config": {
            "llm_config": {"model_endpoint_type": "openai", "model": self.model,
                           "model_endpoint": shim.url, "context_window": CONTEXT_WINDOW,
                           "max_output_tokens": MAX_OUTPUT, "api_key": "local-shim"},
            "embedding_config": {"embedding_endpoint_type": "openrouter",
                                 "embedding_model": EMBEDDER, "embedding_dim": self.dim,
                                 "embedding_endpoint": shim.url, "api_key": "local-shim"}},
            "update_agents": False})
        self.agent_id = agent["id"]
        self.call("POST", "/users/create_or_get", {"user_id": USER, "name": USER})

    def finish(self) -> None:
        """After the episode, while the shim still serves (it changes nothing in the episode):
        with MDB_MIRIX_DRAIN=<seconds>, wait for learning runs still in flight, then write
        `mirix/final_state.json`."""
        wait = float(os.environ.get("MDB_MIRIX_DRAIN", 0) or 0)
        deadline = time.monotonic() + wait
        while wait and time.monotonic() < deadline:
            try:
                active = self.call("GET", "/memory/learning_runs", params={
                    "user_id": USER, "status": "active"})["learning_runs"]
            except Exception:  # noqa: BLE001
                break
            if not active:
                break
            time.sleep(10)
        try:
            import json
            (self.out / "mirix" / "final_state.json").write_text(
                json.dumps(self.state(), indent=1, default=str) + "\n")
        except Exception:  # noqa: BLE001
            pass

    def call(self, method: str, path: str, body: Any = None, params: Any = None,
             expect: tuple[int, ...] = (200,), headers: Any = None) -> Any:
        r = self.http.request(method, path, json=body, params=params, headers=headers)
        if r.status_code not in expect:
            raise RuntimeError(f"{method} {path} -> {r.status_code}: {r.text[:1000]}")
        return r.json()

    # -- hooks ----------------------------------------------------------------------------
    def start_task(self, task: Task) -> None:
        self.session = f"owb-{task.index:04d}-{uuid.uuid4().hex[:6]}"
        self.rendered, self.added = None, 0

    def context(self, task: Task, sensors: dict[str, Any]) -> tuple[str, str]:
        if self.rendered is None:                 # once, with the task's first message
            self.rendered = ""
            self.llm_label("retrieve")
            first = Step(0, task.objective, sensors, "", {}).obs_text()
            response = self.call("POST", "/memory/retrieve/conversation", {
                "user_id": USER, "messages": [{"role": "user", "content": [
                    {"type": "text", "text": first}]}],
                "limit": LIMIT, "local_model_for_retrieval": None,
                "memory_types": ["procedural"], "session_id": self.session})
            self.rendered = self.render(response) or ""
            items = (((response.get("memories") or {}).get("procedural") or {})
                     .get("items") or [])
            self.served = [i.get("name") for i in items]
        return self.rendered, ""

    def _add(self, role: str, text: str) -> None:
        body = {"user_id": USER, "meta_agent_id": self.agent_id,
                "messages": [{"role": role, "content": [{"type": "text", "text": text}]}],
                "chaining": True, "verbose": False, "session_id": self.session,
                "session_tag": "task"}
        if self.added == 0 and self.agent_guide:
            body["agent_context"] = self.agent_guide
        r = self.call("POST", "/memory/add", body)
        if r.get("learning_run_id"):
            self.runs.append(r["learning_run_id"])
        self.added += 1

    def after_decision(self, task: Task, step: Step) -> None:
        self._add("user", step.obs_text())
        self._add("assistant", f"{step.thought}\nAction: {step.action_text()}")

    def end_task(self, task: Task) -> dict[str, Any] | None:
        if not self.added:
            return None
        last = task.steps[-1].result_text if task.steps else None
        if last:
            self._add("user", last)
        closed = self.call("POST", f"/memory/sessions/{self.session}/close",
                           {"user_id": USER})
        run = closed.get("learning_run_id")
        if run:
            self.runs.append(run)
        info = {"session": self.session, "messages": self.added,
                "served": getattr(self, "served", []), "learning_run": run}
        self.tasks.append(dict(info, task=task.index, end=task.end))
        return info

    def state(self) -> dict[str, Any]:
        out: dict[str, Any] = {"embedder": EMBEDDER, "tasks": self.tasks,
                               "learning_runs_fired": self.runs}
        try:
            listing = self.call("GET", "/memory/components", params={
                "user_id": USER, "memory_type": "procedural", "limit": 1000})
            out["skills"] = [{k: s.get(k) for k in ("name", "description", "triggers",
                                                    "instructions", "examples")}
                             for s in listing["memories"]["procedural"]["items"]]
            runs = self.call("GET", "/memory/learning_runs",
                             params={"user_id": USER, "limit": 500})["learning_runs"]
            out["learning_runs"] = [{k: r.get(k) for k in (
                "id", "status", "trigger", "session_ids", "error", "started_at",
                "finished_at")} for r in runs]
        except Exception as e:  # noqa: BLE001
            out["error"] = f"{type(e).__name__}: {e}"
        return out


METHOD = Mirix

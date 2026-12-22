"""An OpenAI-compatible Chat Completions endpoint backed by the actor's Codex CLI login.

The released memory libraries (mem0, A-MEM, Dynamic Cheatsheet, ReasoningBank's clients, ACE)
all talk to an OpenAI-style `/v1/chat/completions`. Rather than edit them, each native run
starts this server on 127.0.0.1 and sets `OPENAI_BASE_URL` to it, so their own client code
runs unchanged and every call reaches the same model, account and effort as the actor.

Each request becomes one `codex exec` in an empty temporary directory, with the flags of
OWB's `CodexClient` (no user config, no tools, ephemeral, read-only sandbox). The messages
are flattened into one prompt; `response_format` `json_schema` becomes `--output-schema`
when the schema is strict-compatible, otherwise its schema is stated in the prompt. Sampling
parameters (temperature, max tokens) cannot be passed to `codex exec` and are recorded only.

Every call is written to `<log_dir>/NNNN.json` with the label the caller set (`Shim.label`).
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from owb.bench.baselines.codex_policy import _run_cli

DISABLED = ("shell_tool", "shell_snapshot", "multi_agent", "apps", "plugins", "remote_plugin",
            "browser_use", "computer_use", "image_generation", "view_image", "memories",
            "skill_search", "hooks")


class ShimError(RuntimeError):
    pass


# Transient Codex failures (429 bursts, dropped connections, timeouts) are retried with backoff
# before they reach the caller, about 30 minutes in all. OWB's runner otherwise counts a failed
# call as a spent decision and ends the episode after three in a row, so a short outage would cut
# one arm's budget and not another's. Errors that waiting cannot fix are raised at once.
WAITS = (30, 60, 120, 240, 480, 900)
FATAL = ("usage limit", "unavailable to this Codex", "newer Codex CLI", "tool activity",
         "No saved Codex login")


def retrying(call, errors: tuple[type[BaseException], ...], log: Path | None, what: str,
             waits: tuple[float, ...] = WAITS):
    """`call()`, retried on `errors` after each wait in `waits`; every retry is logged."""
    for attempt, wait in enumerate((*waits, None), 1):
        try:
            return call()
        except errors as e:
            if wait is None or any(f in str(e) for f in FATAL):
                raise
            if log is not None:
                with open(log, "a") as f:
                    f.write(json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                        "what": what, "attempt": attempt, "wait": wait,
                                        "error": f"{type(e).__name__}: {e}"[:500]}) + "\n")
            time.sleep(wait)


class RetryingClient:
    """The actor's `CodexClient` with transient failures retried (see `retrying`)."""

    def __init__(self, client: Any, log: Path) -> None:
        from owb.bench.baselines.codex_policy import CodexPolicyError
        self._client, self._log, self._errors = client, log, (CodexPolicyError,)
        self.responses = self

    def create(self, **request):
        return retrying(lambda: self._client.responses.create(**request), self._errors,
                        self._log, "actor")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


class MultiImageClient:
    """OWB's `CodexClient` with the frames a method keeps in memory attached too.

    `CodexClient.create` sends exactly one image (the first `input_image`). A request with
    several (SASH's episode frames, then the current frame) is passed on with only the last
    one, and while it runs OWB's `_run_cli` is wrapped so the others are written into the
    call's own temporary directory and added as `--image` before it, in order. A request with
    one image goes through unchanged, so every other arm's call is byte-identical.
    """

    def __init__(self, client: Any) -> None:
        self._client = client
        self.responses = self

    def create(self, **request):
        content = request["input"][0]["content"]
        images = [c for c in content if c["type"] == "input_image"]
        if len(images) <= 1:
            return self._client.responses.create(**request)
        extra = [base64.b64decode(c["image_url"].split(",", 1)[1]) for c in images[:-1]]
        keep = [c for c in content if c["type"] != "input_image"] + images[-1:]
        request = dict(request, input=[dict(request["input"][0], content=keep)])
        from owb.bench.baselines import codex_policy
        run = codex_policy._run_cli

        def with_frames(command, *, cwd, **kw):
            at = command.index("--image")
            paths = []
            for i, png in enumerate(extra, 1):
                path = Path(cwd) / f"memory-{i:03d}.png"
                path.write_bytes(png)
                paths += ["--image", str(path)]
            return run(command[:at] + paths + command[at:], cwd=cwd, **kw)
        codex_policy._run_cli = with_frames
        try:
            return self._client.responses.create(**request)
        finally:
            codex_policy._run_cli = run

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def _strict(schema: Any) -> bool:
    """True when `schema` already satisfies OpenAI strict structured output (codex needs it)."""
    if isinstance(schema, dict):
        if schema.get("type") == "object" or "properties" in schema:
            props = schema.get("properties") or {}
            if schema.get("additionalProperties", True) is not False:
                return False
            if set(schema.get("required") or []) != set(props):
                return False
        return all(_strict(v) for k, v in schema.items() if k not in ("enum", "const", "default"))
    if isinstance(schema, list):
        return all(_strict(v) for v in schema)
    return True


def _text(content: Any) -> tuple[str, list[str]]:
    """The text of one message's content and the data URLs of its images."""
    if isinstance(content, str):
        return content, []
    texts, images = [], []
    for part in content or []:
        kind = part.get("type")
        if kind in ("text", "input_text"):
            texts.append(part.get("text", ""))
        elif kind in ("image_url", "input_image"):
            url = part.get("image_url")
            images.append(url["url"] if isinstance(url, dict) else url)
    return "\n".join(texts), images


def flatten(messages: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """One prompt for a single-turn CLI. A lone user message is passed as is; a system message
    is put first; longer conversations keep their role labels in order."""
    parts, images = [], []
    convo = [m for m in messages if m.get("role") != "system"]
    for m in messages:
        text, imgs = _text(m.get("content"))
        images += imgs
        if m.get("role") == "system":
            parts.append(text)
    if len(convo) == 1 and convo[0].get("role") == "user":
        parts.append(_text(convo[0].get("content"))[0])
    else:
        for m in convo:
            parts.append(f"{str(m.get('role', 'user')).upper()}:\n{_text(m.get('content'))[0]}")
    return "\n\n".join(p for p in parts if p), images


# -- tool calls (opt-in: `Shim.tools`; only MIRIX's server sends `tools`) ---------------------
# `codex exec` has no function calling, so a request with `tools` is answered as structured
# output: the tools and the caller's `tool_choice` are stated in the prompt, the reply is the
# envelope {"content", "tool_calls": [{"name", "arguments"}]} (`arguments` a JSON-encoded
# object, so the envelope is strict whatever the tools' own parameter schemas are), and it is
# returned in the OpenAI shape (`message.tool_calls`, finish_reason "tool_calls").

def tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`messages` with assistant tool calls and tool results written out as text, so `flatten`
    keeps them (it reads only `content`)."""
    out = []
    for m in messages:
        role = m.get("role")
        text, images = _text(m.get("content"))
        parts = [{"type": "text", "text": text}] if text else []
        parts += [{"type": "image_url", "image_url": {"url": u}} for u in images]
        if role == "assistant" and m.get("tool_calls"):
            for c in m["tool_calls"]:
                f = c.get("function") or {}
                parts.append({"type": "text", "text": f"[tool call {f.get('name')} "
                              f"(id {c.get('id')}): {f.get('arguments')}]"})
        elif role in ("tool", "function"):
            role = "tool"
            parts.insert(0, {"type": "text", "text": f"[result of tool {m.get('name') or ''} "
                             f"(id {m.get('tool_call_id', '')})]"})
        out.append({"role": role, "content": parts})
    return out


def tool_request(body: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    """(messages, response_format, tool names) for one chat request that carries `tools`."""
    tools = [t.get("function", t) for t in body.get("tools") or []]
    names = [t["name"] for t in tools]
    choice = body.get("tool_choice", "auto")
    if isinstance(choice, dict):
        forced = (choice.get("function") or {}).get("name") or choice.get("name")
        rule = f"You must call the tool `{forced}`."
    elif choice == "required":
        rule = "You must call at least one tool."
    elif choice == "none":
        rule = "Do not call a tool; answer in `content` with an empty `tool_calls` list."
    else:
        rule = ("Call the tools you need, or answer in `content` with an empty `tool_calls` "
                "list.")
    if body.get("parallel_tool_calls") is False and choice != "none":
        rule += " Call at most one tool."
    spec = [{"name": t["name"], "description": t.get("description", ""),
             "parameters": t.get("parameters", {})} for t in tools]
    note = ("You can call these tools:\n" + json.dumps(spec, indent=1) + "\n\n" + rule +
            " Reply with a JSON object: `content` (your text, may be empty) and `tool_calls`, a "
            "list of {`name`, `arguments`}, where `arguments` is a JSON-encoded object that "
            "matches the tool's parameters.")
    schema = {"type": "object", "additionalProperties": False,
              "required": ["content", "tool_calls"],
              "properties": {"content": {"type": "string"}, "tool_calls": {
                  "type": "array", "items": {
                      "type": "object", "additionalProperties": False,
                      "required": ["name", "arguments"],
                      "properties": {"name": {"type": "string", "enum": names},
                                     "arguments": {"type": "string"}}}}}}
    messages = tool_messages(body.get("messages") or [])
    messages.append({"role": "user", "content": note})
    return messages, {"type": "json_schema", "json_schema": {"name": "tool_calls",
                                                              "schema": schema}}, names


def tool_reply(text: str) -> dict[str, Any]:
    """The OpenAI assistant message for an envelope reply."""
    try:
        reply = json.loads(text)
    except json.JSONDecodeError:
        return {"role": "assistant", "content": text}
    calls = []
    for c in reply.get("tool_calls") or []:
        args = c.get("arguments", "{}")
        if isinstance(args, str):
            try:                                 # normalise; a malformed string is passed on
                args = json.dumps(json.loads(args))   # for the caller's own validators
            except json.JSONDecodeError:
                pass
        else:
            args = json.dumps(args)
        calls.append({"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                      "function": {"name": c.get("name"), "arguments": args}})
    message: dict[str, Any] = {"role": "assistant", "content": reply.get("content") or None}
    if calls:
        message["tool_calls"] = calls
    return message


class CodexChat:
    """`complete(messages, response_format) -> (text, usage)` through `codex exec`."""

    def __init__(self, account_home: str | Path, *, model: str, effort: str,
                 executable: str = "codex", timeout: float = 1800.0,
                 retries: Path | None = None) -> None:
        import shutil
        self.account_home = Path(account_home).expanduser().resolve()
        if not (self.account_home / "auth.json").is_file():
            raise ValueError(f"No saved Codex login in {self.account_home}")
        exe = shutil.which(str(executable))
        if exe is None:
            raise ValueError(f"Codex executable not found: {executable}")
        self.executable = str(Path(exe).resolve())
        self.model, self.effort, self.timeout = model, effort, timeout
        self.retry_log: Path | None = Path(retries) if retries is not None else None

    def complete(self, messages: list[dict[str, Any]],
                 response_format: dict[str, Any] | None = None) -> tuple[str, dict[str, int]]:
        return retrying(lambda: self._complete(messages, response_format), (ShimError,),
                        self.retry_log, "memory")

    def _complete(self, messages: list[dict[str, Any]],
                  response_format: dict[str, Any] | None) -> tuple[str, dict[str, int]]:
        prompt, images = flatten(messages)
        env = os.environ.copy()
        env["CODEX_HOME"] = str(self.account_home)
        for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "CODEX_API_KEY", "OPENAI_ORG_ID",
                     "OPENAI_PROJECT_ID"):
            env.pop(name, None)
        with tempfile.TemporaryDirectory(prefix="mdb-native-llm-", dir="/tmp",
                                         ignore_cleanup_errors=True) as d:
            root = Path(d)
            out = root / "answer.txt"
            cmd = [self.executable, "exec", "--ignore-user-config", "--ephemeral",
                   "--skip-git-repo-check", "--sandbox", "read-only", "--json",
                   "--model", self.model, "--cd", d, "--output-last-message", str(out)]
            for i, url in enumerate(images):
                if url.startswith("data:"):
                    p = root / f"image-{i}.png"
                    p.write_bytes(base64.b64decode(url.split(",", 1)[1]))
                    cmd += ["--image", str(p)]
            fmt = (response_format or {}).get("type")
            if fmt == "json_schema":
                schema = response_format["json_schema"].get("schema") or {}
                if _strict(schema):
                    (root / "schema.json").write_text(json.dumps(schema))
                    cmd += ["--output-schema", str(root / "schema.json")]
                else:
                    prompt += ("\n\nReturn only a JSON object conforming to this JSON schema:\n"
                               + json.dumps(schema))
            elif fmt == "json_object":
                prompt += "\n\nReturn only a valid JSON object."
            settings = {"model_reasoning_effort": self.effort, "web_search": "disabled",
                        "project_doc_max_bytes": 0, "forced_login_method": "chatgpt",
                        "approval_policy": "never"}
            settings.update({f"features.{f}": False for f in DISABLED})
            for k, v in settings.items():
                cmd += ["-c", f"{k}={json.dumps(v)}"]
            cmd.append("-")
            try:
                res = _run_cli(cmd, input="Use no tools. Answer in text only.\n\n" + prompt,
                               env=env, cwd=d, timeout=self.timeout)
            except subprocess.TimeoutExpired as e:
                raise ShimError("codex call timed out") from e
            events = []
            for line in res.stdout.splitlines():
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
            done = [e for e in events if e.get("type") == "turn.completed"]
            fails = [e for e in events if e.get("type") in ("error", "turn.failed")
                     and not (done and _reconnect_notice(e))]
            if res.returncode or fails or not out.is_file():
                detail = " ".join(str(e.get("message", e.get("error", ""))) for e in fails)
                if "usage limit" in detail or "quota" in detail:
                    raise ShimError("Codex account usage limit reached")
                raise ShimError(f"codex exec failed (exit {res.returncode}): {detail[:300]}")
            usage = (done[-1].get("usage") if done else {}) or {}
            return out.read_text(), {
                "prompt_tokens": int(usage.get("input_tokens", 0))
                + int(usage.get("cached_input_tokens", 0) or 0),
                "completion_tokens": int(usage.get("output_tokens", 0))}


def _reconnect_notice(event: dict) -> bool:
    """Codex's own "Reconnecting... n/m" notice, which it recovers from: an `error` event in
    a turn that still completed (OWB patch 05 does the same in CodexBackend/CodexClient)."""
    return event.get("type") == "error" and str(
        event.get("message", event.get("error", ""))).lstrip().startswith("Reconnecting")


class Shim:
    """The server. `with Shim(chat, log_dir) as shim:` sets OPENAI_BASE_URL/OPENAI_API_KEY."""

    def __init__(self, chat: Any, log_dir: Path) -> None:
        self.chat, self.log_dir = chat, Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.label = "unlabelled"
        self.calls = self.errors = 0
        self.prompt_tokens = self.completion_tokens = 0
        self.seconds = 0.0
        self.by_label: dict[str, int] = {}
        self._lock = threading.Lock()
        # Opt-in extras, off unless a method turns them on (MIRIX): chat requests with `tools`
        # answered as tool calls; `/embeddings` served by `embedder(text) -> list[float]`;
        # `label_of(body)` labelling requests a server makes on its own schedule.
        self.tools = False
        self.embedder: Any = None
        self.embedding_model = ""
        self.embeddings = 0
        self.label_of: Any = None
        self._embed_lock = threading.Lock()
        shim = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # quiet
                pass

            def _send(self, code: int, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send(200, {"object": "list", "data": [
                    {"id": getattr(shim.chat, "model", "model"), "object": "model"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                if shim.embedder is not None and self.path.rstrip("/").endswith("/embeddings"):
                    try:
                        self._send(200, shim.embed(body))
                    except Exception as e:  # noqa: BLE001
                        self._send(500, {"error": {"message": f"{type(e).__name__}: {e}",
                                                   "type": "server_error"}})
                    return
                if not self.path.rstrip("/").endswith("chat/completions"):
                    self._send(404, {"error": {"message": f"unsupported path {self.path}"}})
                    return
                try:
                    self._send(200, shim.handle(body))
                except Exception as e:  # noqa: BLE001 - reported to the client as a 500
                    self._send(500, {"error": {"message": f"{type(e).__name__}: {e}",
                                               "type": "server_error"}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def handle(self, body: dict[str, Any]) -> dict[str, Any]:
        label = self.label_of(body) if self.label_of is not None else None
        with self._lock:
            self.calls += 1
            n, label = self.calls, label or self.label
            self.by_label[label] = self.by_label.get(label, 0) + 1
        t = time.monotonic()
        record: dict[str, Any] = {"n": n, "label": label, "requested_model": body.get("model"),
                                  "sampling": {k: body.get(k) for k in (
                                      "temperature", "max_tokens", "max_completion_tokens")
                                      if k in body},
                                  "response_format": body.get("response_format"),
                                  "messages": body.get("messages")}
        tooled = bool(self.tools and body.get("tools"))
        try:
            if tooled:
                messages, fmt, names = tool_request(body)
                record.update(tools=names, tool_choice=body.get("tool_choice"))
                text, usage = self.chat.complete(messages, fmt)
                message = tool_reply(text)
                if body.get("tool_choice") not in (None, "auto", "none") and \
                        not message.get("tool_calls"):           # asked to call: ask once more
                    record["reasked"] = text
                    text, again = self.chat.complete(messages + [
                        {"role": "assistant", "content": text},
                        {"role": "user", "content": "You must call a tool. Reply again."}], fmt)
                    usage = {k: usage[k] + again[k] for k in usage}
                    message = tool_reply(text)
            else:
                text, usage = self.chat.complete(body.get("messages") or [],
                                                 body.get("response_format"))
        except Exception as e:
            with self._lock:
                self.errors += 1
            record["error"] = f"{type(e).__name__}: {e}"
            (self.log_dir / f"{n:05d}.json").write_text(json.dumps(record, indent=1, default=str))
            raise
        dt = time.monotonic() - t
        with self._lock:
            self.seconds += dt
            self.prompt_tokens += usage["prompt_tokens"]
            self.completion_tokens += usage["completion_tokens"]
        record.update(response=text, usage=usage, seconds=round(dt, 1))
        (self.log_dir / f"{n:05d}.json").write_text(json.dumps(record, indent=1, default=str))
        if tooled:
            finish = "tool_calls" if message.get("tool_calls") else "stop"
        else:
            finish, message = "stop", {"role": "assistant", "content": text}
        return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion",
                "created": int(time.time()), "model": body.get("model") or "model",
                "choices": [{"index": 0, "finish_reason": finish, "message": message}],
                "usage": dict(usage, total_tokens=usage["prompt_tokens"] + usage["completion_tokens"])}

    def embed(self, body: dict[str, Any]) -> dict[str, Any]:
        """OpenAI `/embeddings` from the local `embedder` (one vector per input)."""
        inputs = body.get("input")
        inputs = [inputs] if isinstance(inputs, str) else list(inputs or [])
        with self._embed_lock:
            vectors = [list(map(float, self.embedder(str(x)))) for x in inputs]
            self.embeddings += len(vectors)
        return {"object": "list", "model": self.embedding_model or body.get("model"),
                "data": [{"object": "embedding", "index": i, "embedding": v}
                         for i, v in enumerate(vectors)],
                "usage": {"prompt_tokens": 0, "total_tokens": 0}}

    def audit(self) -> dict[str, Any]:
        out = {"calls": self.calls, "errors": self.errors, "by_label": dict(self.by_label),
               "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
               "seconds": round(self.seconds, 1)}
        if self.embedder is not None:
            out["embeddings"] = self.embeddings
        return out

    def __enter__(self) -> "Shim":
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self._env = {k: os.environ.get(k) for k in ("OPENAI_BASE_URL", "OPENAI_API_KEY")}
        os.environ["OPENAI_BASE_URL"] = self.url
        os.environ["OPENAI_API_KEY"] = "local-shim"      # the libraries insist on a key
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

"""Shared memory-free base policy for per-decision VLM agents across OWB environments.

Every environment policy inherits from :class:`ModelPolicy` and defines only its
environment-specific contract:

- ``interface``: neutral control and sensor documentation (no memory-note or JSON framing);
- ``guide``: full per-decision system prompt built from ``interface``;
- ``schema_name``: strict JSON schema name;
- ``neutral_entry``: default neutral values for every action field (used by batch harnesses);
- ``describe(observation)``, ``schema()``, ``decode(payload)``.

There is no built-in self-edited memory note. Long-term memory is supplied exclusively by
pluggable memory baselines (``owb.bench.baselines.memory`` or ``owb.bench.probe_memory``).
"""
from __future__ import annotations

import base64
from collections import deque
import io
import json
import re
import time
from typing import Any


def first_sentence(text: str) -> tuple[str, str]:
    """Return ``(first_sentence, remainder)`` for plain course observation texts."""
    m = re.match(r"\s*(.*?)\.(?:\s+|$)", str(text or ""))
    if not m:
        return str(text or "").strip(), ""
    return m.group(1).strip(), str(text or "")[m.end():]


class ModelPolicy:
    """One-image, allowlisted-sensor, memory-free per-decision VLM policy."""

    guide: str = ""
    interface: str = ""
    schema_name: str = "owb_action"
    neutral_entry: dict[str, Any] = {}
    history_keys: tuple[str, ...] = ("text", "proprio")

    def describe(self, observation: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def schema(self) -> dict[str, Any]:
        raise NotImplementedError

    def decode(self, payload: dict[str, Any]) -> tuple[Any, int]:
        raise NotImplementedError

    def objective_of(self, sensors: dict[str, Any]) -> str:
        """Visible objective string used by memory baselines to detect task boundaries."""
        return first_sentence(str(sensors.get("text", "")))[0]

    def text_of(self, sensors: dict[str, Any]) -> str:
        """Readable text summary of the observation for memory baselines."""
        text = sensors.get("text", "")
        if isinstance(text, dict):
            return json.dumps(text, allow_nan=False)
        return str(text)

    def __init__(self, client: Any, *, model: str = "gpt-6.1-sol", effort: str = "medium",
                 history_steps: int = 6, max_calls: int = 200):
        self.client = client
        self.model = model
        self.effort = effort
        self.history_steps = int(history_steps)
        self.max_calls = int(max_calls)
        self.history: deque[dict[str, Any]] = deque(maxlen=self.history_steps)
        self.initial_clues: str = ""
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.last_request: dict[str, Any] | None = None
        self.last_response: dict[str, Any] | None = None

    def _build_payload(self, sensors: dict[str, Any], mission: str) -> dict[str, Any]:
        payload: dict[str, Any] = dict(
            mission=mission,
            decision=self.calls + 1,
            decision_budget=self.max_calls,
            observation=sensors,
            recent_history=list(self.history),
        )
        if self.initial_clues:
            payload["initial_clues"] = self.initial_clues
        return payload

    def decide(self, observation: dict[str, Any], mission: str) -> tuple[Any, int]:
        from PIL import Image

        if self.calls >= self.max_calls:
            raise RuntimeError("Model decision budget exhausted")
        sensors = self.describe(observation)
        payload = self._build_payload(sensors, mission)
        buffer = io.BytesIO()
        Image.fromarray(observation["rgb"]).save(buffer, format="PNG")
        self.last_request = payload
        self.last_response = None
        self.calls += 1
        start = time.monotonic()
        response = self.client.responses.create(
            model=self.model,
            instructions=self.guide,
            input=[dict(role="user", content=[
                dict(type="input_text", text=json.dumps(payload, allow_nan=False)),
                dict(type="input_image",
                     image_url="data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode(),
                     detail="high"),
            ])],
            reasoning=dict(effort=self.effort),
            text=dict(format=dict(type="json_schema", name=self.schema_name, strict=True, schema=self.schema())),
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
            latency_seconds=time.monotonic() - start,
            usage=usage,
            output_text=response.output_text,
        )
        if response.status != "completed":
            raise RuntimeError("Model response incomplete")
        result = json.loads(response.output_text)
        action, repeat = self.decode(result)
        self.history.append(dict(
            observation={k: sensors[k] for k in self.history_keys if k in sensors},
            action=result,
        ))
        return action, repeat

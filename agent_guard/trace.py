"""Redaction helpers and an append-only, JSONL-serialisable audit trace."""

from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SECRET_KEY = re.compile(r"(api[_-]?key|authorization|passwd|password|secret|token|cookie|credential)", re.I)
_SECRET_VALUE = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]+")
_MAX_STRING = 500


def redact(value: Any, *, max_string: int = _MAX_STRING) -> Any:
    """Recursively mask secret-looking keys and truncate long strings."""
    if isinstance(value, dict):
        redacted: dict[str, Any] = {}
        for key, item in value.items():
            key_text = str(key)
            if _SECRET_KEY.search(key_text):
                redacted[key_text] = "***"
            else:
                redacted[key_text] = redact(item, max_string=max_string)
        return redacted
    if isinstance(value, (list, tuple)):
        return [redact(item, max_string=max_string) for item in value]
    if isinstance(value, str):
        text = _SECRET_VALUE.sub(r"\1***", value)
        if len(text) > max_string:
            return text[:max_string] + f"…(+{len(text) - max_string} chars)"
        return text
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return redact(str(value), max_string=max_string)


class TraceRecorder:
    """In-memory audit events that can be exported as JSONL."""

    def __init__(self, run_id: str | None = None, *, wall_clock: Any = None) -> None:
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.events: list[dict[str, Any]] = []
        self._wall_clock = wall_clock or time.time

    def record(self, kind: str, **data: Any) -> dict[str, Any]:
        event: dict[str, Any] = {
            "seq": len(self.events) + 1,
            "ts": datetime.fromtimestamp(self._wall_clock(), tz=timezone.utc).isoformat(),
            "run_id": self.run_id,
            "kind": kind,
        }
        event.update(data)
        self.events.append(event)
        return event

    def to_dicts(self) -> list[dict[str, Any]]:
        return [dict(event) for event in self.events]

    def write_jsonl(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            for event in self.events:
                handle.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        return target

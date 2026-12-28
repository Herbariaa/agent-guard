"""Idempotency key storage for explicitly retryable write tools.

Write tools are never retried by default.  A tool that opts in to retries can
also declare an idempotency key parameter with
``Tool(..., idempotency_key_param="idempotency_key")``.  The runtimes then
consult an :class:`IdempotencyStore` before executing the tool:

* first call with a key: reserve the key, execute the tool, store the result;
* another call with the same key and the same tool + arguments: return the
  stored result without executing the tool again (``replayed=True``);
* same key with a different tool or different arguments: fail with
  ``idempotency_conflict`` and do not execute the tool;
* same key while another call is still running: fail with
  ``idempotency_in_progress`` and do not execute the tool;
* a failed call releases its reservation, so a later call may try again with
  the same key.

The key is passed through to the tool function unchanged, so the tool can
forward it to the downstream service for a second layer of protection.  The
runtime never retries a write tool unless the tool explicitly sets
``retryable=True``; declaring an idempotency key does not change that.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Iterable

Clock = Callable[[], float]


@dataclass(frozen=True, slots=True)
class IdempotencyRecord:
    """A completed call stored under an idempotency key."""

    key: str
    fingerprint: str
    result: Any = None
    created_at: float = 0.0
    expires_at: float | None = None


@dataclass(frozen=True, slots=True)
class IdempotencyReservation:
    """Outcome of :meth:`IdempotencyStore.acquire`.

    ``status`` is one of:

    * ``"acquired"``: the key was free; the caller now owns the reservation
      and must call :meth:`IdempotencyStore.complete` or
      :meth:`IdempotencyStore.release`;
    * ``"replay"``: a completed call with the same fingerprint exists and is in
      ``record``; the caller should reuse ``record.result``;
    * ``"conflict"``: the key belongs to a different tool/argument payload;
    * ``"in_progress"``: the same call is currently being executed elsewhere.
    """

    status: str
    record: IdempotencyRecord | None = None


class IdempotencyStore(ABC):
    """Storage contract for idempotency keys.

    Implementations must make :meth:`acquire` atomic: exactly one concurrent
    caller may receive ``"acquired"`` for a free key.  The interface is
    synchronous; a Redis/SQL/HTTP-backed implementation can wrap its client
    calls directly.  Completed records are what make a later duplicate call a
    replay; only successful results should be stored.
    """

    @abstractmethod
    def acquire(self, key: str, fingerprint: str) -> IdempotencyReservation:
        """Reserve ``key`` for ``fingerprint`` or report an existing state."""

    @abstractmethod
    def complete(self, key: str, result: Any) -> None:
        """Store ``result`` for a previously acquired key."""

    @abstractmethod
    def release(self, key: str) -> None:
        """Drop an in-flight reservation after a failed call.

        Completed records must not be removed by this method.
        """


@dataclass(slots=True)
class _Entry:
    fingerprint: str
    in_flight: bool
    result: Any
    created_at: float
    expires_at: float | None


class InMemoryIdempotencyStore(IdempotencyStore):
    """Thread-safe, process-local idempotency store.

    The store is bounded by ``max_entries`` (least-recently completed entries
    are evicted first; in-flight reservations are never evicted) and completed
    records can expire after ``ttl_s`` seconds.  Expiry uses an injectable
    ``clock`` (monotonic by default) so tests do not need to sleep.

    A per-agent instance is created automatically when no store is passed to
    :class:`GuardedAgent` / :class:`AsyncGuardedAgent`.  Pass the same store to
    several agents (or implement :class:`IdempotencyStore` on top of your
    database) when duplicate calls can arrive in different runs or processes.
    """

    def __init__(
        self,
        *,
        ttl_s: float | None = None,
        max_entries: int | None = None,
        clock: Clock = time.monotonic,
    ) -> None:
        if ttl_s is not None and ttl_s <= 0:
            raise ValueError("ttl_s must be positive when set")
        if max_entries is not None and max_entries <= 0:
            raise ValueError("max_entries must be positive when set")
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self.clock = clock
        self._lock = threading.Lock()
        self._entries: "OrderedDict[str, _Entry]" = OrderedDict()

    def acquire(self, key: str, fingerprint: str) -> IdempotencyReservation:
        _check_key(key)
        with self._lock:
            now = self.clock()
            self._purge_expired(now)
            entry = self._entries.get(key)
            if entry is not None:
                if entry.fingerprint != fingerprint:
                    return IdempotencyReservation("conflict")
                if entry.in_flight:
                    return IdempotencyReservation("in_progress")
                self._entries.move_to_end(key)
                return IdempotencyReservation("replay", self._record(key, entry))
            self._evict_if_full()
            self._entries[key] = _Entry(
                fingerprint=fingerprint,
                in_flight=True,
                result=None,
                created_at=now,
                expires_at=None,
            )
            return IdempotencyReservation("acquired")

    def complete(self, key: str, result: Any) -> None:
        _check_key(key)
        with self._lock:
            entry = self._entries.get(key)
            if entry is None or not entry.in_flight:
                raise KeyError(f"no in-flight idempotency reservation for key: {key!r}")
            entry.in_flight = False
            entry.result = result
            entry.expires_at = None if self.ttl_s is None else self.clock() + self.ttl_s
            self._entries.move_to_end(key)

    def release(self, key: str) -> None:
        _check_key(key)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry.in_flight:
                del self._entries[key]

    # ----------------------------------------------------------------- internal
    def _purge_expired(self, now: float) -> None:
        expired = [
            key
            for key, entry in self._entries.items()
            if entry.expires_at is not None and entry.expires_at <= now
        ]
        for key in expired:
            del self._entries[key]

    def _evict_if_full(self) -> None:
        if self.max_entries is None:
            return
        while len(self._entries) >= self.max_entries:
            victim = next(
                (key for key, entry in self._entries.items() if not entry.in_flight), None
            )
            if victim is None:
                # Everything is in flight; exceeding the soft bound is safer
                # than dropping a reservation that is still executing.
                return
            del self._entries[victim]

    @staticmethod
    def _record(key: str, entry: _Entry) -> IdempotencyRecord:
        return IdempotencyRecord(
            key=key,
            fingerprint=entry.fingerprint,
            result=entry.result,
            created_at=entry.created_at,
            expires_at=entry.expires_at,
        )


def _check_key(key: Any) -> None:
    if not isinstance(key, str) or not key.strip():
        raise ValueError("idempotency key must be a non-empty string")


def fingerprint_call(
    tool: str, args: Any, *, exclude: Iterable[str] = ()
) -> str:
    """Return a stable fingerprint of a tool name and its arguments.

    ``exclude`` names arguments that are not part of the payload (the
    idempotency key itself).  Arguments are serialised as sorted JSON with a
    fallback to ``str`` for values JSON does not understand.
    """
    excluded = set(exclude)
    payload = {key: value for key, value in args.items() if key not in excluded}
    canonical = json.dumps(
        {"tool": tool, "args": payload},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

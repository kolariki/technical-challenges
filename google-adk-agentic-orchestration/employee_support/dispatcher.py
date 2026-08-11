"""Deterministic dispatcher — the boundary where model autonomy stops.

The model proposes a tool call with arguments. It never executes one. Between
the proposal and the side effect sit four checks that are plain code, not
prompting:

    1. schema validation   — arguments must satisfy a typed contract
    2. permission check    — scoped to the calling employee, pre-filtered
    3. exactly-once        — an idempotency key collapses retries
    4. audit trail         — who / what / when, recorded before returning

Read tools skip step 3: re-reading is free. Write tools never do. A wrong
answer is recoverable; a duplicated write in an enterprise system is not.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from .identity import Identity


class ToolError(Exception):
    """Raised when a call is rejected before execution.

    Surfaced back to the model as a structured result, never as a silent
    failure — the agent has to be able to tell "the tool refused" apart from
    "the tool timed out", or it will retry a request that was denied.
    """


@dataclass
class AuditEntry:
    ts: str
    employee_id: str
    tool: str
    arguments: dict[str, Any]
    idempotency_key: str | None
    replayed: bool


@dataclass
class Tool:
    name: str
    schema: type[BaseModel]
    handler: Callable[..., Any]
    permission: str
    mutates_state: bool = False


@dataclass
class Dispatcher:
    """Registry plus the execution gate around it."""

    tools: dict[str, Tool] = field(default_factory=dict)
    audit_log: list[AuditEntry] = field(default_factory=list)
    _results: dict[str, Any] = field(default_factory=dict)

    def register(self, tool: Tool) -> None:
        if tool.name in self.tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self.tools[tool.name] = tool

    def idempotency_key(self, identity: Identity, name: str, args: dict[str, Any]) -> str:
        """Stable fingerprint of (caller, tool, arguments).

        sort_keys matters: without it, two semantically identical calls whose
        dicts happen to iterate in a different order hash differently, and the
        deduplication silently stops working.
        """
        payload = json.dumps(
            {"employee": identity.employee_id, "tool": name, "args": args},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def call(self, identity: Identity, name: str, arguments: dict[str, Any]) -> Any:
        tool = self.tools.get(name)
        if tool is None:
            raise ToolError(f"unknown tool: {name}")

        # 1. Schema — the model's arguments are untrusted input.
        try:
            validated = tool.schema(**arguments)
        except ValidationError as exc:
            raise ToolError(f"invalid arguments for {name}: {exc.error_count()} error(s)") from exc

        # 2. Permission — the agent inherits the employee's scope, nothing more.
        if not identity.can(tool.permission):
            raise ToolError(
                f"{identity.employee_id} lacks '{tool.permission}' required by {name}"
            )

        # 3. Exactly-once, writes only.
        key = None
        if tool.mutates_state:
            key = self.idempotency_key(identity, name, validated.model_dump())
            if key in self._results:
                self._record(identity, tool, validated, key, replayed=True)
                return self._results[key]

        result = tool.handler(identity=identity, **validated.model_dump())

        if key is not None:
            self._results[key] = result

        # 4. Audit — written after execution so the record reflects what ran.
        self._record(identity, tool, validated, key, replayed=False)
        return result

    def _record(
        self,
        identity: Identity,
        tool: Tool,
        validated: BaseModel,
        key: str | None,
        replayed: bool,
    ) -> None:
        self.audit_log.append(
            AuditEntry(
                ts=datetime.now(timezone.utc).isoformat(),
                employee_id=identity.employee_id,
                tool=tool.name,
                arguments=validated.model_dump(),
                idempotency_key=key,
                replayed=replayed,
            )
        )

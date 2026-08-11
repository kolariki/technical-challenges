"""Identity propagation.

The agent runs *as the employee who asked*, never with global privileges.
Scope is resolved once, up front, and every tool receives it — so filtering
happens before the query runs, not after the data is already in the model's
context. Post-filtering is not a security control: by the time you drop a row,
the model has already seen it.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Identity:
    """The caller a tool executes on behalf of."""

    employee_id: str
    email: str
    department: str
    roles: frozenset[str] = field(default_factory=frozenset)

    def can(self, permission: str) -> bool:
        return permission in self.roles


# Stand-in for the enterprise directory. In a real deployment this is resolved
# from the authenticated session (SSO/Entra ID), never from model output — an
# agent that can name its own caller can escalate its own privileges.
_DIRECTORY: dict[str, Identity] = {
    "e-1042": Identity(
        employee_id="e-1042",
        email="dana.reyes@example.com",
        department="claims",
        roles=frozenset({"policy.read", "ticket.create"}),
    ),
    "e-2087": Identity(
        employee_id="e-2087",
        email="sam.okafor@example.com",
        department="engineering",
        roles=frozenset({"policy.read"}),  # deliberately cannot open tickets
    ),
}


def resolve(employee_id: str) -> Identity:
    try:
        return _DIRECTORY[employee_id]
    except KeyError:
        raise PermissionError(f"unknown employee: {employee_id}") from None

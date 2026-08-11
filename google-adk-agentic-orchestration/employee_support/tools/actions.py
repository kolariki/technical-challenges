"""Write tools — the ones that change something in an enterprise system.

Everything here goes through the dispatcher's exactly-once wrapper. The agent
can retry as often as it likes; the side effect happens once. That guarantee
lives in the dispatcher rather than in the prompt, because a retry loop is
exactly the situation where prompt-level instructions are least reliable.
"""

from __future__ import annotations

import itertools
from typing import Literal

from pydantic import BaseModel, Field

from ..identity import Identity

_ticket_seq = itertools.count(4001)

# Stand-in for the ticketing system (ServiceNow, Jira Service Management, …).
TICKETS: dict[str, dict] = {}


class CreateTicketArgs(BaseModel):
    """Closed enums keep the model inside values the downstream system accepts.

    A free-text `category` would let the model invent a queue that does not
    exist, and the failure would surface deep inside the ticketing system
    rather than here at the boundary.
    """

    subject: str = Field(min_length=5, max_length=120)
    body: str = Field(min_length=10)
    category: Literal["it", "hr", "facilities", "claims"]
    urgency: Literal["low", "normal", "high"] = "normal"


def create_ticket(
    identity: Identity,
    subject: str,
    body: str,
    category: str,
    urgency: str = "normal",
) -> dict:
    """Open a ticket on behalf of the calling employee."""
    ticket_id = f"INC-{next(_ticket_seq)}"
    TICKETS[ticket_id] = {
        "ticket_id": ticket_id,
        "opened_by": identity.employee_id,
        "subject": subject,
        "body": body,
        "category": category,
        "urgency": urgency,
        "status": "open",
    }
    return {"ticket_id": ticket_id, "status": "open", "subject": subject}

"""Employee support orchestrator, built on Google ADK.

Shape of the system:

    coordinator (LlmAgent)
      ├── knowledge_agent  — reads policy docs, answers with citations
      └── action_agent     — opens tickets, one side effect per request

The coordinator classifies intent and hands off; the sub-agents own one
capability each and carry only the instructions for it. Every tool call —
whichever agent makes it — funnels through the deterministic dispatcher in
`dispatcher.py`, so schema validation, permission scoping, exactly-once
execution and the audit trail apply uniformly.

The identity is read from session state, which is seeded server-side when the
session opens. It is never taken from model output: an agent that can name its
own caller can grant itself permissions.
"""

from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.tools import ToolContext

from .dispatcher import Dispatcher, Tool, ToolError
from .identity import resolve
from .tools.actions import CreateTicketArgs, create_ticket
from .tools.knowledge import PolicySearchArgs, search_policies

MODEL = "gemini-2.5-flash"

dispatcher = Dispatcher()
dispatcher.register(
    Tool(
        name="search_policies",
        schema=PolicySearchArgs,
        handler=search_policies,
        permission="policy.read",
        mutates_state=False,
    )
)
dispatcher.register(
    Tool(
        name="create_ticket",
        schema=CreateTicketArgs,
        handler=create_ticket,
        permission="ticket.create",
        mutates_state=True,
    )
)


def _identity_from(tool_context: ToolContext):
    employee_id = tool_context.state.get("employee_id")
    if not employee_id:
        raise ToolError("no authenticated employee on this session")
    return resolve(employee_id)


# ─── ADK-facing tools ────────────────────────────────────────────────
# ADK builds each tool's schema from the signature and docstring, so these stay
# thin: resolve the caller, delegate to the dispatcher, and return the tool
# error as a value rather than raising. A raised exception ends the turn; a
# returned error lets the agent read what went wrong and adjust.


def policy_lookup(query: str, tool_context: ToolContext) -> dict:
    """Search internal policy documents for the answer to an employee question.

    Args:
        query: What the employee wants to know, in their own words.
    """
    try:
        return dispatcher.call(
            _identity_from(tool_context), "search_policies", {"query": query}
        )
    except ToolError as exc:
        return {"error": str(exc)}


def open_ticket(
    subject: str,
    body: str,
    category: str,
    tool_context: ToolContext,
    urgency: str = "normal",
) -> dict:
    """Open a support ticket for the employee.

    Args:
        subject: One-line summary of the request.
        body: What the employee needs, with any detail they gave.
        category: One of "it", "hr", "facilities", "claims".
        urgency: One of "low", "normal", "high". Defaults to "normal".
    """
    try:
        return dispatcher.call(
            _identity_from(tool_context),
            "create_ticket",
            {"subject": subject, "body": body, "category": category, "urgency": urgency},
        )
    except ToolError as exc:
        return {"error": str(exc)}


# ─── Agents ──────────────────────────────────────────────────────────

knowledge_agent = LlmAgent(
    name="knowledge_agent",
    model=MODEL,
    description="Answers questions about internal policies, citing the source document.",
    instruction=(
        "You answer employee questions from internal policy documents.\n"
        "Always call policy_lookup first. Answer only from what it returns, and "
        "cite the doc_id you used.\n"
        "If it returns found=false, say the policy is not covered internally and "
        "offer to open a ticket. Never fill the gap from general knowledge — a "
        "confident wrong answer about company policy is worse than no answer."
    ),
    tools=[policy_lookup],
)

action_agent = LlmAgent(
    name="action_agent",
    model=MODEL,
    description="Opens support tickets on the employee's behalf.",
    instruction=(
        "You open support tickets.\n"
        "Before calling open_ticket, confirm the subject and category with the "
        "employee in one short sentence and wait for their reply. Opening the "
        "wrong ticket is cheap to create and expensive to withdraw.\n"
        "Call open_ticket exactly once per confirmed request. If the tool returns "
        "an error about permissions, tell the employee plainly that their account "
        "cannot open tickets — do not try another category to get around it."
    ),
    tools=[open_ticket],
)

root_agent = LlmAgent(
    name="coordinator",
    model=MODEL,
    description="Front door for employee support requests.",
    instruction=(
        "You route employee requests to the right specialist.\n"
        "- Questions about policy, benefits, process, or 'am I allowed to…' "
        "→ transfer to knowledge_agent.\n"
        "- Requests to create, file, raise or open something → transfer to "
        "action_agent.\n"
        "- If a request needs both, answer the question first, then hand off.\n"
        "Greetings and small talk you handle yourself, in one line. Do not answer "
        "policy questions directly — you do not have the documents; the knowledge "
        "agent does."
    ),
    sub_agents=[knowledge_agent, action_agent],
)

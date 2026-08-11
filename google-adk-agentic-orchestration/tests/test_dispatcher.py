"""The guarantees the prompt cannot make.

Each test here corresponds to a failure mode that showed up in production
somewhere: duplicate side effects under retry, a tool call with arguments the
downstream system rejects, and data reaching a caller who should not see it.
"""

from __future__ import annotations

import pytest

from employee_support.dispatcher import Dispatcher, Tool, ToolError
from employee_support.identity import resolve
from employee_support.tools.actions import TICKETS, CreateTicketArgs, create_ticket
from employee_support.tools.knowledge import PolicySearchArgs, search_policies


@pytest.fixture
def dispatcher() -> Dispatcher:
    d = Dispatcher()
    d.register(
        Tool(
            name="search_policies",
            schema=PolicySearchArgs,
            handler=search_policies,
            permission="policy.read",
        )
    )
    d.register(
        Tool(
            name="create_ticket",
            schema=CreateTicketArgs,
            handler=create_ticket,
            permission="ticket.create",
            mutates_state=True,
        )
    )
    return d


@pytest.fixture
def claims_user():
    return resolve("e-1042")  # policy.read + ticket.create


@pytest.fixture
def engineer():
    return resolve("e-2087")  # policy.read only


TICKET_ARGS = {
    "subject": "Laptop will not boot",
    "body": "Blue screen on startup since this morning.",
    "category": "it",
}


# ─── Exactly-once ────────────────────────────────────────────────────


def test_identical_write_executes_once(dispatcher, claims_user):
    before = len(TICKETS)
    first = dispatcher.call(claims_user, "create_ticket", TICKET_ARGS)
    second = dispatcher.call(claims_user, "create_ticket", TICKET_ARGS)

    assert first == second, "a retry must return the original result"
    assert len(TICKETS) == before + 1, "the side effect must happen once"
    assert dispatcher.audit_log[-1].replayed is True


def test_argument_order_does_not_defeat_deduplication(dispatcher, claims_user):
    """The idempotency key is order-independent by construction.

    Worth pinning down: if the key were built from an unsorted dict, two
    identical calls could hash differently and both would execute.
    """
    reordered = {
        "category": TICKET_ARGS["category"],
        "body": TICKET_ARGS["body"],
        "subject": TICKET_ARGS["subject"],
    }
    before = len(TICKETS)
    dispatcher.call(claims_user, "create_ticket", TICKET_ARGS)
    dispatcher.call(claims_user, "create_ticket", reordered)
    assert len(TICKETS) == before + 1


def test_different_employees_do_not_share_results(dispatcher, claims_user):
    """Deduplication is scoped to the caller, not global."""
    other = resolve("e-1042")
    key_a = dispatcher.idempotency_key(claims_user, "create_ticket", TICKET_ARGS)
    key_b = dispatcher.idempotency_key(other, "create_ticket", TICKET_ARGS)
    assert key_a == key_b  # same person, same request

    engineer_key = dispatcher.idempotency_key(
        resolve("e-2087"), "create_ticket", TICKET_ARGS
    )
    assert key_a != engineer_key


def test_reads_are_not_deduplicated(dispatcher, claims_user):
    dispatcher.call(claims_user, "search_policies", {"query": "remote work policy"})
    dispatcher.call(claims_user, "search_policies", {"query": "remote work policy"})
    assert all(e.idempotency_key is None for e in dispatcher.audit_log)


# ─── Schema validation ───────────────────────────────────────────────


def test_invalid_enum_is_rejected_before_execution(dispatcher, claims_user):
    before = len(TICKETS)
    with pytest.raises(ToolError, match="invalid arguments"):
        dispatcher.call(
            claims_user, "create_ticket", {**TICKET_ARGS, "category": "marketing"}
        )
    assert len(TICKETS) == before, "nothing may execute on a rejected call"


def test_missing_required_field_is_rejected(dispatcher, claims_user):
    with pytest.raises(ToolError, match="invalid arguments"):
        dispatcher.call(claims_user, "create_ticket", {"subject": "Too short"})


def test_unknown_tool_is_rejected(dispatcher, claims_user):
    with pytest.raises(ToolError, match="unknown tool"):
        dispatcher.call(claims_user, "delete_everything", {})


# ─── Permission scoping ──────────────────────────────────────────────


def test_employee_without_permission_cannot_write(dispatcher, engineer):
    before = len(TICKETS)
    with pytest.raises(ToolError, match="lacks 'ticket.create'"):
        dispatcher.call(engineer, "create_ticket", TICKET_ARGS)
    assert len(TICKETS) == before


def test_scope_is_applied_before_retrieval(engineer, claims_user):
    """Out-of-department documents are never candidates.

    The distinction matters: filtering after retrieval would mean the model had
    already seen the text. Here it never enters the context at all.
    """
    engineer_hits = search_policies(engineer, "claims escalation senior adjuster")
    assert engineer_hits["found"] is False

    claims_hits = search_policies(claims_user, "claims escalation senior adjuster")
    assert claims_hits["found"] is True
    assert claims_hits["results"][0]["doc_id"] == "CLM-088"


# ─── Abstention ──────────────────────────────────────────────────────


def test_no_match_returns_abstention_not_a_guess(claims_user):
    result = search_policies(claims_user, "cryptocurrency bonus scheme")
    assert result["found"] is False
    assert result["results"] == []


# ─── Audit trail ─────────────────────────────────────────────────────


def test_every_call_is_recorded_with_its_caller(dispatcher, claims_user):
    dispatcher.call(claims_user, "search_policies", {"query": "expense receipts"})
    entry = dispatcher.audit_log[-1]
    assert entry.employee_id == claims_user.employee_id
    assert entry.tool == "search_policies"
    assert entry.ts.endswith("+00:00"), "timestamps are UTC and unambiguous"

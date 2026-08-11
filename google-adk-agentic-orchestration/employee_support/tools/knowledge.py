"""Read tools — grounded retrieval over internal policy documents.

Two properties matter more than recall here:

  * every answer carries its source, so a human can verify it;
  * when nothing matches, the tool says so instead of returning the
    closest-looking chunk. Abstention is a feature. A visible gap is usable;
    a plausible fabrication is not.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..identity import Identity

# Stand-in for the document store. In a real deployment: hybrid retrieval
# (BM25 + vector) with reranking. The interface is what matters for the demo —
# results carry a citation, and "no match" is a first-class outcome.
_POLICIES: list[dict[str, str]] = [
    {
        "doc_id": "HR-114",
        "title": "Remote work eligibility",
        "department": "all",
        "text": (
            "Employees may work remotely up to three days per week with manager "
            "approval. Fully remote arrangements require director sign-off and a "
            "review every six months."
        ),
    },
    {
        "doc_id": "HR-207",
        "title": "Expense reimbursement",
        "department": "all",
        "text": (
            "Submit expenses within thirty days. Receipts are required above "
            "twenty-five dollars. Travel booked outside the corporate tool is "
            "reimbursed only with prior written approval."
        ),
    },
    {
        "doc_id": "CLM-088",
        "title": "Claims escalation path",
        "department": "claims",
        "text": (
            "Claims above one hundred thousand dollars escalate to a senior "
            "adjuster within one business day. Disputed claims route to legal "
            "review before any settlement offer."
        ),
    },
]


class PolicySearchArgs(BaseModel):
    query: str = Field(min_length=3, description="What the employee wants to know")
    max_results: int = Field(default=3, ge=1, le=10)


def search_policies(identity: Identity, query: str, max_results: int = 3) -> dict:
    """Search internal policy docs the caller is allowed to see.

    The department filter is applied to the corpus *before* matching, so
    out-of-scope documents are never candidates — they cannot leak through a
    ranking quirk, and they never reach the model's context.
    """
    visible = [
        doc
        for doc in _POLICIES
        if doc["department"] in ("all", identity.department)
    ]

    terms = {t for t in query.lower().split() if len(t) > 3}
    scored: list[tuple[int, dict[str, str]]] = []
    for doc in visible:
        haystack = f"{doc['title']} {doc['text']}".lower()
        overlap = sum(1 for t in terms if t in haystack)
        if overlap:
            scored.append((overlap, doc))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    hits = [doc for _, doc in scored[:max_results]]

    if not hits:
        # The abstention path. The agent is instructed to relay this verbatim
        # rather than answer from the model's own knowledge.
        return {
            "found": False,
            "message": "No internal policy covers this. Do not answer from general knowledge.",
            "results": [],
        }

    return {
        "found": True,
        "results": [
            {"doc_id": d["doc_id"], "title": d["title"], "excerpt": d["text"]}
            for d in hits
        ],
    }

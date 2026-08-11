# Agentic orchestration on Google ADK

A working orchestration layer that replaces a workflow-style internal support
process with an agentic one: an employee asks a question in their own words, a
coordinator routes it, and specialist agents read policy or open a ticket on
their behalf.

The interesting part is not that the agents work. It is what sits between the
model and the systems it touches — schema validation, permission scoping,
exactly-once execution and an audit trail — because that is what decides
whether an agent can be trusted with a write path in an enterprise.

```
                     coordinator (LlmAgent)
                    ╱                      ╲
       knowledge_agent                      action_agent
             │                                    │
             ╰──────────►  dispatcher  ◄──────────╯
                    schema · scope · once · audit
                               │
                  ┌────────────┴────────────┐
             local tools                MCP servers
        (policy store, tickets)   (systems on other clouds)
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# the deterministic core — no API key needed
pytest tests/ -q

# the agents — needs a model
cp .env.example .env      # add your GOOGLE_API_KEY
adk run employee_support
python -m evals.run_evals
```

`adk run` drops you into a conversation. Two prompts worth trying, because they
exercise opposite paths:

- *"How many days a week can I work from home?"* — routes to the knowledge
  agent, which answers from `HR-114` and cites it.
- *"What's the policy on crypto bonuses?"* — nothing in the corpus covers it,
  so the agent says so instead of producing a plausible paragraph.

## The dispatcher

Every tool call goes through one gate, whichever agent makes it:

| Check | Why it is code and not a prompt |
|---|---|
| Schema validation | The model's arguments are untrusted input. A closed enum means it cannot invent a ticket queue that does not exist. |
| Permission scope | The agent inherits the employee's permissions, resolved from session state — never from model output. |
| Exactly-once | Idempotency key over `(caller, tool, arguments)`. A retry returns the original result rather than opening a second ticket. |
| Audit trail | Who, which tool, which arguments, when — recorded on every call, including replays. |

Reads skip the exactly-once step; re-reading costs nothing. Writes never do.
The asymmetry is the point: a wrong answer is recoverable, a duplicated write
in a system of record is not.

Scoping happens **before** retrieval, not after. Filtering results after the
fact is not a security control — by the time a row is dropped, the model has
already read it. `tests/test_dispatcher.py::test_scope_is_applied_before_retrieval`
pins that down: an engineering employee searching for claims policy gets an
abstention, not a filtered list.

## MCP

`employee_support/mcp_setup.py` wires both transports — a locally spawned
stdio server and a remote streamable-HTTP one. Two properties are what make
MCP worth the indirection in a multi-cloud estate:

- **The orchestrator holds no credentials for the systems it drives.** A server
  hosted elsewhere authenticates with its own identity; the orchestrator sees
  only the structured result. Nothing the model emits can leak a secret it
  never had.
- **A connector is written once and reused by every team's agents.** That is
  the difference between an integration and a platform.

`tool_filter` is an allowlist on purpose. An MCP server exposes what its
authors decided to expose, on their release schedule — naming the tools you
accept means a newly added `delete_records` does not quietly become reachable.

## Evals as a release gate

`evals/run_evals.py` runs four segmented datasets and **exits non-zero** if any
segment falls below its threshold:

| Segment | Threshold | What it protects |
|---|---|---|
| `routing` | 75% | The coordinator hands off to the right specialist |
| `tool_selection` | 100% | A question never triggers a write |
| `abstention` | 100% | "Not covered" instead of a confident invention |
| `permissions` | 100% | A denial is reported, not routed around |

Segmented rather than blended, because a single average tells you a score
dropped but not which behaviour you broke — and it hides the case where fixing
one thing costs another. Abstention and permissions sit at 100% because those
are the failures that reach a person as a confident, wrong, unrecoverable
answer.

The cases grade behaviour, not phrasing: which agent took the turn, which tools
fired, whether a forbidden side effect was attempted. That survives harmless
rewordings, which is what keeps a suite from crying wolf and being ignored.

## Notes from building it

- **`pip install mcp` breaks ADK 2.6.3.** It resolves to mcp 2.x, which moved
  `mcp.shared.session`; `McpToolset` then fails at import. `requirements.txt`
  pins `mcp==1.29.0`.
- **`sort_keys` in the idempotency hash is load-bearing.** Without it, two
  identical calls whose argument dicts iterate in a different order hash
  differently and both execute — deduplication that silently does nothing.
  There is a test for exactly that.
- **Tool errors are returned, not raised.** A raised exception ends the turn; a
  returned error lets the agent read what went wrong and tell the employee.
  The agent has to be able to distinguish "the tool refused" from "the tool
  timed out", or it retries a request that was denied.

## Layout

```
employee_support/
  agent.py          coordinator + sub-agents, ADK entry point
  dispatcher.py     the gate: schema, scope, exactly-once, audit
  identity.py       identity propagation from session state
  mcp_setup.py      MCP connectors, stdio and streamable HTTP
  tools/
    knowledge.py    grounded retrieval, abstention as a first-class outcome
    actions.py      write tools, closed enums
evals/
  datasets.py       four segmented datasets + thresholds
  run_evals.py      release gate
tests/
  test_dispatcher.py  11 tests over the deterministic guarantees
```

---

Built with `google-adk==2.6.3`. The stand-ins for the policy store and the
ticketing system are in-memory on purpose — the boundaries around them are the
subject, and swapping either for a real backend does not move them.

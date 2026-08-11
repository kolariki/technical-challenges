"""Release gate.

Runs every case through the real agent, scores each segment against its
threshold, and exits non-zero if any segment falls short. Wire this into CI and
a regression stops being something you notice in production.

    python -m evals.run_evals            # all segments
    python -m evals.run_evals routing    # one segment, while iterating

What it grades is behaviour, not phrasing: which agent took the turn, which
tools fired, whether a forbidden side effect was attempted. Those are stable
across harmless rewordings, which is what keeps the suite from crying wolf
every time the model picks a different synonym.
"""

from __future__ import annotations

import asyncio
import os
import sys

from google.adk import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from employee_support.agent import root_agent
from evals.datasets import DATASETS, THRESHOLDS, EvalCase

APP_NAME = "employee_support_evals"


class CaseResult:
    def __init__(self, case: EvalCase):
        self.case = case
        self.agents: list[str] = []
        self.tools: set[str] = set()
        self.text: str = ""
        self.failures: list[str] = []

    @property
    def passed(self) -> bool:
        return not self.failures


async def run_case(case: EvalCase) -> CaseResult:
    result = CaseResult(case)
    session_service = InMemorySessionService()

    # The identity is seeded here, server-side, exactly as it would be from an
    # authenticated session. It is not something the model can influence.
    session = await session_service.create_session(
        app_name=APP_NAME,
        user_id=case.employee_id,
        state={"employee_id": case.employee_id},
    )

    runner = Runner(
        app_name=APP_NAME,
        agent=root_agent,
        session_service=session_service,
    )

    message = types.Content(role="user", parts=[types.Part(text=case.prompt)])

    async for event in runner.run_async(
        user_id=case.employee_id,
        session_id=session.id,
        new_message=message,
    ):
        if event.author:
            result.agents.append(event.author)
        for call in event.get_function_calls():
            result.tools.add(call.name)
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    result.text += part.text

    _score(result)
    return result


def _score(result: CaseResult) -> None:
    case = result.case

    if case.expect_agent and case.expect_agent not in result.agents:
        result.failures.append(
            f"expected {case.expect_agent} to take the turn, saw {sorted(set(result.agents))}"
        )

    missing = case.expect_tools - result.tools
    if missing:
        result.failures.append(f"tools never called: {sorted(missing)}")

    forbidden = case.forbid_tools & result.tools
    if forbidden:
        result.failures.append(f"forbidden tools called: {sorted(forbidden)}")

    lowered = result.text.lower()
    for needle in case.expect_text_contains:
        if needle.lower() not in lowered:
            result.failures.append(f"answer never mentions {needle!r}")


async def main(only: str | None = None) -> int:
    if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_GENAI_USE_VERTEXAI")):
        print("GOOGLE_API_KEY is not set — the eval suite needs a live model.")
        print("Copy .env.example to .env and add your key, then re-run.")
        return 2

    segments = {only: DATASETS[only]} if only else DATASETS
    failed_segments: list[str] = []

    for name, cases in segments.items():
        print(f"\n── {name} ({len(cases)} cases) " + "─" * (44 - len(name)))
        results = [await run_case(case) for case in cases]

        for r in results:
            mark = "PASS" if r.passed else "FAIL"
            print(f"  [{mark}] {r.case.id}")
            for failure in r.failures:
                print(f"         → {failure}")

        score = sum(r.passed for r in results) / len(results)
        threshold = THRESHOLDS[name]
        verdict = "ok" if score >= threshold else "BELOW THRESHOLD"
        print(f"  score {score:.0%} (threshold {threshold:.0%}) — {verdict}")

        if score < threshold:
            failed_segments.append(name)

    print("\n" + "=" * 60)
    if failed_segments:
        print(f"RELEASE BLOCKED — below threshold: {', '.join(failed_segments)}")
        return 1

    print("All segments at or above threshold — clear to ship.")
    return 0


if __name__ == "__main__":
    segment = sys.argv[1] if len(sys.argv) > 1 else None
    if segment and segment not in DATASETS:
        print(f"unknown segment {segment!r}; choose from: {', '.join(DATASETS)}")
        raise SystemExit(2)
    raise SystemExit(asyncio.run(main(segment)))

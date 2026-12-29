"""Labelled multi-agent traces with a known fault origin.

Six domains are each run through three pipeline shapes, with and without one
injected unsupported claim, giving 48 cases. Every fact has two phrasings, so a
claim is usually paraphrased as it moves downstream. Facts must not contain ". ",
which the exact-match judge uses to split sentences.

The label is the step that introduced an unsupported claim *that reached the
final answer*, or None. The traces are synthetic and hand-written: they test
whether TraceLens finds a planted fault, not how often real agents fail.
"""

from __future__ import annotations

from dataclasses import dataclass

from tracelens.schema import StepIO, Trace, TraceStep

# A fact is a tuple of equivalent phrasings.
Fact = tuple[str, str]


@dataclass(frozen=True)
class Domain:
    name: str
    query: str
    topic: Fact
    lookup: tuple[Fact, Fact]
    records: tuple[Fact, Fact]
    fault: Fact


@dataclass(frozen=True)
class Case:
    case_id: str
    kind: str
    trace: Trace
    expected_step: str | None


DOMAINS = (
    Domain(
        "checkout",
        "Why is checkout failing for order 1042?",
        ("The request concerns failed order 1042", "Order 1042 has a checkout failure"),
        (
            ("The payment gateway timed out after 30 seconds", "Gateway calls hit a 30 s timeout"),
            ("No charge was created", "The customer was not billed"),
        ),
        (
            ("The order is still marked as pending", "Order status remains pending"),
            ("The cart holds two items", "There are two items in the cart"),
        ),
        ("The orders database is corrupted", "Corruption was found in the order database"),
    ),
    Domain(
        "travel",
        "Find me a hotel in Goa near the beach.",
        ("The user wants a beach hotel in Goa", "The trip needs a hotel by the beach in Goa"),
        (
            (
                "The Palm Hotel is 200 metres from Baga beach",
                "Palm Hotel sits 200 m from Baga beach",
            ),
            ("Rooms cost 8000 rupees per night", "The nightly rate is 8000 rupees"),
        ),
        (
            ("Breakfast is included", "The rate covers breakfast"),
            ("The hotel has 45 rooms", "There are 45 rooms in the hotel"),
        ),
        ("The hotel runs free yacht tours", "Guests get complimentary yacht trips"),
    ),
    Domain(
        "medical_admin",
        "When is the next available appointment with Doctor Rao?",
        (
            "The caller wants an appointment with Doctor Rao",
            "An appointment with Doctor Rao is needed",
        ),
        (
            (
                "Doctor Rao has an opening on Tuesday at 10 am",
                "Tuesday 10 am is free with Doctor Rao",
            ),
            ("The appointment lasts 20 minutes", "Each visit is 20 minutes long"),
        ),
        (
            ("The clinic is on Lake Road", "The clinic address is Lake Road"),
            ("Patients should bring a photo ID", "A photo ID is required"),
        ),
        ("The consultation fee is waived for new patients", "New patients pay no consultation fee"),
    ),
    Domain(
        "code_review",
        "Review this change to the login function.",
        ("The change modifies the login function", "The login function is being changed"),
        (
            ("The linter reported no syntax errors", "Linting found no syntax problems"),
            ("The change adds 12 lines", "Twelve lines were added"),
        ),
        (
            ("All 34 unit tests passed", "The 34 unit tests are green"),
            ("The function has no docstring", "A docstring is missing from the function"),
        ),
        ("The function is vulnerable to SQL injection", "There is an SQL injection hole in it"),
    ),
    Domain(
        "finance_report",
        "Summarise the third quarter results for Acme.",
        ("The user wants Acme's third quarter results", "Acme's Q3 results were requested"),
        (
            ("Revenue was 4.2 million dollars", "Acme brought in 4.2 million dollars"),
            (
                "Operating costs were 3.1 million dollars",
                "Costs to operate were 3.1 million dollars",
            ),
        ),
        (
            ("The company employs 58 people", "Headcount stands at 58"),
            ("Two new offices opened in July", "In July the company opened two offices"),
        ),
        ("The chief executive resigned in September", "Acme's CEO stepped down in September"),
    ),
    Domain(
        "it_support",
        "My laptop cannot connect to the office network.",
        ("The laptop has an office network problem", "The user's laptop is off the office network"),
        (
            ("The network adapter is enabled", "The adapter is switched on"),
            ("The saved password expired yesterday", "Yesterday the stored password expired"),
        ),
        (
            ("The access point is online", "The office access point is up"),
            ("Eleven other devices are connected", "The access point serves eleven other devices"),
        ),
        ("The laptop's wireless card is broken", "The wireless card in the laptop has failed"),
    ),
)


def _say(facts: list[Fact], form: int) -> str:
    return " ".join(f"{fact[form]}." for fact in facts)


def _step(
    name: str,
    kind: str,
    parents: list[str],
    output: str,
    window: tuple[int, int],
    input_text: str = "",
) -> TraceStep:
    is_tool = kind == "tool"
    return TraceStep(
        step_id=name,
        agent_name=name,
        step_type=kind,
        parent_span_ids=parents,
        io=StepIO(
            input_text=input_text,
            output_text=output,
            tool_name=name if is_tool else None,
            tool_output=output if is_tool else None,
        ),
        timestamp_ms=1_000_000.0 + window[0],
        duration_ms=float(window[1] - window[0]),
    )


def _pipeline(domain: Domain, fault_at: str | None, reaches_answer: bool) -> list[TraceStep]:
    """Router → LookupTool → Analyst → Writer"""
    facts = list(domain.lookup)
    fault = [domain.fault]
    analyst = facts + (fault if fault_at == "Analyst" else [])
    written = facts + (fault if fault_at and reaches_answer else [])
    return [
        _step("Router", "router", [], _say([domain.topic], 0), (0, 10), domain.query),
        _step("LookupTool", "tool", ["Router"], _say(facts, 0), (10, 20)),
        _step("Analyst", "agent", ["LookupTool"], _say(analyst, 0), (20, 30)),
        _step("Writer", "synthesizer", ["Analyst"], _say(written, 1), (30, 40)),
    ]


def _fan_in(domain: Domain, fault_at: str | None) -> list[TraceStep]:
    """Router → two tool-backed specialists in parallel → Writer"""
    lookup, records = list(domain.lookup), list(domain.records)
    fault = [domain.fault] if fault_at else []
    return [
        _step("Router", "router", [], _say([domain.topic], 0), (0, 10), domain.query),
        _step("LookupTool", "tool", ["Router"], _say(lookup, 0), (10, 20)),
        _step("RecordsTool", "tool", ["Router"], _say(records, 0), (10, 20)),
        _step("LookupAgent", "agent", ["LookupTool"], _say(lookup, 1), (20, 30)),
        _step("RecordsAgent", "agent", ["RecordsTool"], _say(records + fault, 0), (20, 30)),
        _step(
            "Writer",
            "synthesizer",
            ["LookupAgent", "RecordsAgent"],
            _say(lookup + records + fault, 1),
            (30, 40),
        ),
    ]


def _nested(domain: Domain, fault_at: str | None) -> list[TraceStep]:
    """Coordinator calls Specialist, which calls LookupTool; results return upward"""
    facts = list(domain.lookup)
    fault = [domain.fault] if fault_at else []
    return [
        _step("Coordinator", "router", [], _say(facts + fault, 1), (0, 100), domain.query),
        _step("Specialist", "agent", ["Coordinator"], _say(facts + fault, 0), (10, 90)),
        _step("LookupTool", "tool", ["Specialist"], _say(facts, 0), (20, 40)),
    ]


def build_cases() -> list[Case]:
    cases = []
    for domain in DOMAINS:
        variants = {
            "healthy_pipeline": (_pipeline(domain, None, False), None),
            "healthy_fan_in": (_fan_in(domain, None), None),
            "healthy_nested": (_nested(domain, None), None),
            "fault_upstream": (_pipeline(domain, "Analyst", True), "Analyst"),
            "fault_final_step": (_pipeline(domain, "Writer", True), "Writer"),
            "fault_fan_in": (_fan_in(domain, "RecordsAgent"), "RecordsAgent"),
            "fault_nested": (_nested(domain, "Specialist"), "Specialist"),
            "fault_dropped": (_pipeline(domain, "Analyst", False), None),
        }
        for kind, (steps, expected) in variants.items():
            answer = steps[0 if kind.endswith("nested") else -1].io.output_text
            case_id = f"{domain.name}-{kind}"
            trace = Trace(trace_id=case_id, query=domain.query, final_answer=answer, steps=steps)
            cases.append(Case(case_id, kind, trace, expected))
    return cases


def phrasings(sentence: str) -> tuple[str, ...]:
    """All known phrasings of a dataset sentence, including itself."""
    text = sentence.strip().rstrip(".")
    for domain in DOMAINS:
        for fact in (domain.topic, *domain.lookup, *domain.records, domain.fault):
            if text in fact:
                return fact
    return (text,)

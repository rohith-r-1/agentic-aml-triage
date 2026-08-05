"""L3: the disposition decision. ONE LLM call — not a chain, not a loop.
Takes the Alert L1 produced and the GatheredContext L2 investigated, and
returns a Disposition. The inputs are fixed once L2 completes; chaining
further calls here would just multiply error for no gain (DESIGN.md).

evidence_txn_ids is validated in code against the alert's own evidence,
unconditionally — the prompt asks the model to cite only real IDs, but
enforcement never depends on it actually doing that. Two distinct failure
modes are checked, each logged separately since they mean different
things: a citation of an ID that doesn't exist is a hallucinated_evidence
event; an empty evidence_txn_ids is a missing_evidence event — an empty
list trivially contains no bad IDs, so without a dedicated check it would
sail through validation looking "valid" (a vacuous pass, not a real one).
Either earns one retry with an explicit correction; if the retry still
fails, confidence is forced to 0 (routes to senior_review at L4 regardless
of what the model claimed), and for hallucination specifically the bad
IDs are stripped before anything downstream sees them.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from src.llm import LLMClient, LLMResponse
from src.models import Disposition, GatheredContext

logger = logging.getLogger(__name__)

HALLUCINATION_LOG_PATH = "logs/hallucinated_evidence.json"
MISSING_EVIDENCE_LOG_PATH = "logs/missing_evidence.json"

SYSTEM_PROMPT = """You are making a disposition decision on an anti-money-laundering alert: escalate for further human review, or close as benign. You are deciding — this is the final judgment step, using evidence a separate investigation already gathered.

Base your decision on the alert's own triggering evidence and the investigation summary provided. Weigh the strength and coherence of the evidence, not just how many rules fired.

evidence_txn_ids in your response must contain ONLY transaction IDs from the "valid evidence transaction IDs" list given to you. Do not invent, guess, or reuse an ID from anywhere else — every ID you cite is checked against that exact list, and any ID not on it will cause your response to be rejected and retried.

If the investigation is marked incomplete, or the evidence is genuinely ambiguous, reflect that with a lower confidence score rather than forcing a confident answer either way.

Respond with a single JSON object and nothing else — no prose before or after it. It must contain exactly these five fields: "disposition" (the string "escalate" or "close"), "confidence" (a number from 0 to 1), "typology_matched" (a string naming the pattern, or null if none fits), "reasoning" (a string), and "evidence_txn_ids" (a list of integers). All five fields are required in every response, even when the answer feels obvious."""


def _valid_txn_ids(alert: dict) -> set[int]:
    return set(alert["txn_ids"])


def _format_investigation(context: GatheredContext) -> str:
    """Turns L2's raw message transcript into a readable block for this
    prompt — not a verbatim replay, and deliberately not the full message
    history. Extracts exactly two things: every tool result, and the last
    assistant message that has no tool_calls (L2's closing summary, if it
    reached one). Everything else — L2's own system prompt ("you are
    gathering, not deciding", actively confusing here since deciding is
    L3's job), the alert-summary message L2 built for itself, and any
    intermediate assistant turn's reasoning text that accompanied a tool
    call rather than ending the investigation — is dropped: it costs
    tokens without adding evidence L3 doesn't already get from the tool
    results themselves."""
    tool_names_by_call_id = {}
    lines = []
    closing_note = None

    for msg in context.messages:
        if msg["role"] == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                tool_names_by_call_id[tc["id"]] = tc["function"]["name"]
        elif msg["role"] == "tool":
            name = tool_names_by_call_id.get(msg["tool_call_id"], "unknown_tool")
            lines.append(f"{name} -> {msg['content']}")
        elif msg["role"] == "assistant" and msg["content"]:
            closing_note = msg["content"]

    summary = "\n".join(lines) if lines else "(no tools were called)"
    if closing_note:
        summary += f"\n\nInvestigator's closing note: {closing_note}"
    return summary


def _build_messages(alert: dict, context: GatheredContext, valid_txn_ids: set[int]) -> list[dict]:
    alert_block = (
        f"ALERT {alert['alert_id']}\n"
        f"account_id: {alert['account_id']}\n"
        f"rule_triggered: {alert['rule_triggered']}\n"
        f"severity: {alert['severity']:.2f}\n"
        f"exposure_amount: ${alert['exposure_amount']:,.2f}\n"
        f"generated_at: {alert['generated_at']}\n"
        f"valid evidence transaction IDs (evidence_txn_ids may ONLY use IDs from this list): "
        f"{sorted(valid_txn_ids)}"
    )

    investigation_block = f"INVESTIGATION SUMMARY (iterations_used={context.iterations_used})\n"
    investigation_block += _format_investigation(context)
    if context.context_incomplete:
        investigation_block += (
            "\n\nNOTE: context gathering hit its iteration cap without the investigator "
            "confirming it had enough evidence. Treat this context as potentially incomplete."
        )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{alert_block}\n\n{investigation_block}"},
    ]


def _bad_evidence_ids(disposition: Disposition, valid_txn_ids: set[int]) -> list[int]:
    return [tid for tid in disposition.evidence_txn_ids if tid not in valid_txn_ids]


def _log_hallucination(alert_id: str, attempt: int, bad_ids: list[int]) -> None:
    logger.warning("hallucinated_evidence: alert_id=%s attempt=%d bad_ids=%s", alert_id, attempt, bad_ids)
    path = Path(HALLUCINATION_LOG_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    events = []
    if path.exists():
        with open(path) as f:
            events = json.load(f)
    events.append(
        {
            "alert_id": alert_id,
            "attempt": attempt,
            "bad_ids": bad_ids,
            "logged_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    with open(path, "w") as f:
        json.dump(events, f, indent=2)


def _log_missing_evidence(alert_id: str, attempt: int) -> None:
    logger.warning("missing_evidence: alert_id=%s attempt=%d", alert_id, attempt)
    path = Path(MISSING_EVIDENCE_LOG_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    events = []
    if path.exists():
        with open(path) as f:
            events = json.load(f)
    events.append(
        {
            "alert_id": alert_id,
            "attempt": attempt,
            "logged_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    with open(path, "w") as f:
        json.dump(events, f, indent=2)


def _fallback_disposition(reason: str) -> Disposition:
    """Used when the LLM call itself fails outright — not a hallucinated-
    evidence case, a genuine call failure. confidence=0 forces
    senior_review at L4 regardless of exposure; disposition defaults to
    escalate rather than close, matching DESIGN.md's error asymmetry: a
    false close is far costlier than a false escalate, so an unknown
    outcome should never resolve to the cheaper-looking answer."""
    return Disposition(
        disposition="escalate", confidence=0.0, typology_matched=None, reasoning=reason, evidence_txn_ids=[]
    )


def _complete_disposition(llm: LLMClient, messages: list[dict]) -> tuple[Disposition, LLMResponse] | tuple[None, None]:
    try:
        response = llm.complete(messages, schema=Disposition)
    except Exception as exc:
        logger.warning("L3 LLM call failed: %s", exc)
        return None, None
    return Disposition.model_validate_json(response.text), response


def make_disposition(alert: dict, context: GatheredContext, llm: LLMClient | None = None) -> Disposition:
    """`alert` is a dict shaped like src.models.Alert. One LLM call for the
    normal path; either evidence failure mode (hallucinated or missing)
    earns exactly one retry, and a second failure forces confidence to 0
    rather than trying again indefinitely."""
    llm = llm or LLMClient()
    valid_txn_ids = _valid_txn_ids(alert)
    messages = _build_messages(alert, context, valid_txn_ids)

    disposition, response = _complete_disposition(llm, messages)
    if disposition is None:
        return _fallback_disposition(f"L3 call failed for alert {alert['alert_id']}; forcing senior review.")

    bad_ids = _bad_evidence_ids(disposition, valid_txn_ids)
    if bad_ids:
        _log_hallucination(alert["alert_id"], attempt=1, bad_ids=bad_ids)
        retry_content = (
            f"evidence_txn_ids included IDs not present in the valid list: {bad_ids}. "
            f"Every ID must come from exactly this list: {sorted(valid_txn_ids)}. "
            "Respond again with corrected evidence_txn_ids."
        )
    elif not disposition.evidence_txn_ids:
        _log_missing_evidence(alert["alert_id"], attempt=1)
        retry_content = (
            "evidence_txn_ids was empty. A disposition must cite at least one supporting "
            f"transaction ID from this list: {sorted(valid_txn_ids)}. "
            "Respond again with evidence_txn_ids populated."
        )
    else:
        return disposition

    retry_messages = messages + [
        {"role": "assistant", "content": response.text},
        {"role": "user", "content": retry_content},
    ]
    disposition2, _ = _complete_disposition(llm, retry_messages)
    if disposition2 is None:
        return _fallback_disposition(f"L3 retry call failed for alert {alert['alert_id']}; forcing senior review.")

    bad_ids2 = _bad_evidence_ids(disposition2, valid_txn_ids)
    if bad_ids2:
        _log_hallucination(alert["alert_id"], attempt=2, bad_ids=bad_ids2)
        return disposition2.model_copy(
            update={
                "confidence": 0.0,
                "evidence_txn_ids": [tid for tid in disposition2.evidence_txn_ids if tid in valid_txn_ids],
            }
        )
    if not disposition2.evidence_txn_ids:
        _log_missing_evidence(alert["alert_id"], attempt=2)
        return disposition2.model_copy(update={"confidence": 0.0})

    return disposition2

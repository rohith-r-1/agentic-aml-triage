"""L4: route on confidence AND exposure amount (DESIGN.md's Routing
policy). Deterministic — a routing policy is a business rule, not a
judgment call, so it must be inspectable, testable, and identical every
run. This only decides which queue an alert lands in; no disposition is
ever recorded without a human click, and this function never records one.
"""

from src.config import CONFIDENCE_CLOSE, HIGH_EXPOSURE, LOW_EXPOSURE, MIN_CONFIDENCE
from src.models import Disposition, GatheredContext, RoutedAlert


def route_alert(
    alert: dict,
    disposition: Disposition,
    context: GatheredContext,
    cost_usd: float,
    latency_ms: float,
) -> RoutedAlert:
    """DESIGN.md lists these four rules in this order:

        close AND confidence >= CONFIDENCE_CLOSE AND exposure < LOW_EXPOSURE  -> auto_close_queue
        exposure >= HIGH_EXPOSURE OR confidence < MIN_CONFIDENCE             -> senior_review
        context_incomplete == True                                          -> senior_review
        otherwise                                                           -> analyst_review

    but evaluates context_incomplete FIRST, ahead of all three — not the
    table's literal top-to-bottom order. DESIGN.md's own text says hitting
    the iteration cap "forces senior review" (its word, not a paraphrase);
    a rule that *forces* an outcome can't be second-priority behind
    auto_close_queue, or an investigation that ran out of iterations could
    still get auto-closed on an unearned high-confidence claim — the exact
    failure this flag exists to prevent. Checking it first is what makes
    "forces" literally true.

    cost_usd/latency_ms are accumulated by the caller (src/pipeline.py)
    across every LLM call in L2 and L3 — routing itself makes no LLM calls
    and has nothing to accumulate on its own.
    """
    exposure = alert["exposure_amount"]

    if context.context_incomplete:
        route = "senior_review"
        reason = "context_incomplete: L2 hit its iteration cap without confirming it had enough evidence"
    elif (
        disposition.disposition == "close"
        and disposition.confidence >= CONFIDENCE_CLOSE
        and exposure < LOW_EXPOSURE
    ):
        route = "auto_close_queue"
        reason = (
            f"close, confidence {disposition.confidence:.2f} >= {CONFIDENCE_CLOSE}, "
            f"exposure ${exposure:,.2f} < ${LOW_EXPOSURE:,.2f}"
        )
    elif exposure >= HIGH_EXPOSURE or disposition.confidence < MIN_CONFIDENCE:
        route = "senior_review"
        reason = (
            f"exposure ${exposure:,.2f} >= ${HIGH_EXPOSURE:,.2f}"
            if exposure >= HIGH_EXPOSURE
            else f"confidence {disposition.confidence:.2f} < {MIN_CONFIDENCE}"
        )
    else:
        route = "analyst_review"
        reason = "no auto-close or escalation trigger matched"

    return RoutedAlert(
        alert_id=alert["alert_id"],
        disposition=disposition.disposition,
        route=route,
        route_reason=reason,
        narrative=None,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
    )

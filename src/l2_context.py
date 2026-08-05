"""L2: the context-gathering agent loop, hand-written — no LangChain,
CrewAI, or any agent framework (DESIGN.md's constraint). This is the only
layer in the pipeline where step count isn't known in advance: the model
decides which tools to call, in what order, and when it has gathered enough.

The loop itself is deliberately small — everything else in this file exists
to support it, not to complicate it:

    messages = [system prompt, alert summary]
    for i in range(MAX_AGENT_ITERATIONS):
        response = llm.complete(messages, tools=TOOL_SCHEMAS)
        if no tool calls: break
        execute each tool, append results as tool messages
    else:
        context_incomplete = True   # cap hit without the model ever stopping itself
    return GatheredContext(...)
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from src.config import MAX_AGENT_ITERATIONS
from src.llm import LLMClient
from src.models import GatheredContext
from src.tools import TOOL_SCHEMAS, TOOLS

logger = logging.getLogger(__name__)

TRAJECTORY_DIR = "logs/trajectories"
ACCOUNTS_PATH = "data/accounts.json"

SYSTEM_PROMPT = """You are gathering investigative evidence for an anti-money-laundering alert. Your ONLY job is to gather context — you are NOT deciding whether to escalate or close this alert. That decision is made later, by a separate step, using what you gather here.

You have four tools, each suited to a different kind of question. Read each tool's description before calling it: they cover overlapping subject matter but serve different purposes, and calling the wrong one for the question at hand wastes a step without adding evidence.

Call only the tools relevant to the specific pattern this alert flagged. Do not call every tool "just in case" — each call costs real tokens, and an irrelevant result doesn't make the eventual decision any better informed.

Stop calling tools as soon as you have enough evidence to support a decision either way, escalate or close. You do not need certainty, and you do not need to use every tool or every available iteration. When you have enough, reply in plain text with what you found and why it's sufficient, and do not request any more tool calls — that plain-text reply ends your part of the process."""


def _load_profile(account_id: str) -> dict | None:
    with open(ACCOUNTS_PATH) as f:
        accounts = json.load(f)
    return accounts.get(account_id)


def _build_alert_summary(alert: dict, profile: dict | None) -> str:
    """Everything the model gets for free, before it calls a single tool:
    the alert's own aggregate fields and the account's profile. No raw
    transaction rows — same aggregate-only discipline as the tools
    themselves (DESIGN.md's token-budget constraint)."""
    lines = [
        f"ALERT {alert['alert_id']}",
        f"account_id: {alert['account_id']}",
        f"rule_triggered: {alert['rule_triggered']}",
        f"severity: {alert['severity']:.2f}",
        f"exposure_amount: ${alert['exposure_amount']:,.2f}",
        f"evidence_txn_count: {len(alert['txn_ids'])}",
        f"generated_at: {alert['generated_at']}",
    ]
    if profile is None:
        lines.append("\naccount profile: not found")
    else:
        lines.append("\naccount profile:")
        lines.extend(f"  {key}: {value}" for key, value in profile.items())
    return "\n".join(lines)


def _estimate_tokens(text: str) -> int:
    """Rough chars/4 heuristic, not a real tokenizer — good enough to spot
    an oversized tool result in the trajectory log, not meant to be exact."""
    return max(1, len(text) // 4)


# Shortens tool-result field names before they go into the model's context.
# An unmapped key passes through under its original name rather than
# disappearing, so a future tool field is never silently lost just because
# this table wasn't updated for it.
_SHORT_KEYS = {
    "account_id": "acct",
    "counterparty_id": "cp",
    "txn_count": "n_txn",
    "total_sent_to_counterparty": "sent",
    "total_received_from_counterparty": "recv",
    "total_sent": "sent",
    "total_received": "recv",
    "avg_txn_amount": "avg_amt",
    "first_txn": "first",
    "last_txn": "last",
    "distinct_days_active": "n_days_active",
    "currencies_used": "currencies",
    "payment_formats": "formats",
    "alert_count": "n_alerts",
    "escalate_count": "n_escalate",
    "close_count": "n_close",
    "undecided_count": "n_undecided",
    "avg_severity": "avg_sev",
    "distinct_rules_triggered": "rules",
    "most_recent_alert_at": "last_alert",
    "rule_triggered": "rule",
    "severity": "sev",
    "exposure_amount": "exposure",
    "generated_at": "at",
    "disposition": "disp",
    "days": "days",
    "data_complete": "complete",
    "unique_counterparties": "n_cp",
    "window_start": "start",
    "window_end": "end",
    "peer_group_size": "n_peers",
    "txn_count_percentile": "n_txn_pct",
    "avg_txn_amount_percentile": "avg_amt_pct",
    "unique_counterparties_percentile": "n_cp_pct",
    "total_sent_percentile": "sent_pct",
    "peer_median_txn_count": "peer_med_n_txn",
    "peer_median_avg_txn_amount": "peer_med_avg_amt",
    "peer_median_unique_counterparties": "peer_med_n_cp",
}


def _is_protected(short_key: str) -> bool:
    """Fields that must survive even at zero/empty: counts, percentiles,
    and completeness are the direct answer to "how many / what rank / is
    this trustworthy" — the exact things the model reasons over — not
    derived detail whose absence at zero is safe to infer. A missing key
    here would read as missing data, not "the answer is zero", which is a
    real information loss, not just a token saving. Identified by short-key
    shape (an "n_" count prefix or "_pct" percentile suffix) so any future
    count/percentile field is protected automatically as long as it follows
    the same naming convention — no second list to keep in sync."""
    return short_key in ("complete", "days") or short_key.startswith("n_") or short_key.endswith("_pct")


def _is_empty(value) -> bool:
    """Droppable: null, zero, or an empty collection. Never a bool — False
    is meaningful (data_complete=False must never look the same as an
    absent key)."""
    if isinstance(value, bool):
        return False
    if value is None:
        return True
    if isinstance(value, (int, float)) and value == 0:
        return True
    if isinstance(value, (list, str, dict)) and len(value) == 0:
        return True
    return False


def _compact(value):
    """Shrinks a tool result before it's added to the model's context:
    drops null/zero/empty fields (except protected ones, see
    _is_protected), rounds floats to 2 decimal places, and shortens field
    names via _SHORT_KEYS. Applied recursively, so nested records (e.g.
    get_prior_alerts' `alerts` list) get the same treatment."""
    if isinstance(value, dict):
        compacted = {}
        for k, v in value.items():
            short_k = _SHORT_KEYS.get(k, k)
            cv = _compact(v)
            if _is_empty(cv) and not _is_protected(short_k):
                continue
            compacted[short_k] = cv
        return compacted
    if isinstance(value, list):
        return [_compact(v) for v in value]
    if isinstance(value, float):
        return round(value, 2)
    return value


def _run_tool(name: str, arguments: dict, frozen_dispositions_path: str | None = None) -> dict:
    """Tool execution boundary: a bad argument or a hallucinated tool name
    must not crash the investigation. The error becomes the tool's result
    instead, so the model can see it and adjust — the same way a human
    would get an error back and try a different account_id.

    frozen_dispositions_path is injected here for get_prior_alerts only,
    never exposed in TOOL_SCHEMAS — the model never knows this parameter
    exists, it's purely eval-reproducibility plumbing (see
    get_prior_alerts' docstring in src/tools.py)."""
    fn = TOOLS.get(name)
    if fn is None:
        return {"error": f"unknown tool: {name!r}"}
    call_kwargs = dict(arguments)
    if name == "get_prior_alerts" and frozen_dispositions_path is not None:
        call_kwargs["frozen_dispositions_path"] = frozen_dispositions_path
    try:
        return fn(**call_kwargs)
    except Exception as exc:
        logger.warning("tool %s(%r) failed: %s", name, call_kwargs, exc)
        return {"error": str(exc)}


def _write_trajectory(
    alert_id: str,
    tool_log: list[dict],
    iterations_used: int,
    context_incomplete: bool,
    input_tokens: int,
    output_tokens: int,
) -> None:
    path = Path(TRAJECTORY_DIR) / f"{alert_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(
            {
                "alert_id": alert_id,
                "iterations_used": iterations_used,
                "context_incomplete": context_incomplete,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "tool_calls": tool_log,
                "logged_at": datetime.now(timezone.utc).isoformat(),
            },
            f,
            indent=2,
        )


def gather_context(
    alert: dict, llm: LLMClient | None = None, frozen_dispositions_path: str | None = None
) -> GatheredContext:
    """The L2 agent loop. `alert` is a dict shaped like src.models.Alert
    (as produced by scripts/generate_alerts.py). `llm` can be injected for
    testing or reuse across many alerts in one pipeline run; a fresh
    LLMClient is built from config.py's defaults otherwise.

    Bounded at MAX_AGENT_ITERATIONS: if the model is still requesting tools
    when the cap is hit, context_incomplete is set True rather than
    silently handing L3 a context the model never actually confirmed was
    sufficient — an LLM call failing outright counts the same way, so one
    bad alert degrades to "needs a closer look" instead of crashing a whole
    batch run.

    frozen_dispositions_path: passed straight through to get_prior_alerts
    when the model calls it (see that tool's docstring). Production/live
    usage leaves this None; evals/run_eval.py passes an immutable snapshot
    path so every alert in a batch eval sees identical prior-disposition
    context regardless of processing order.
    """
    llm = llm or LLMClient()
    profile = _load_profile(alert["account_id"])

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _build_alert_summary(alert, profile)},
    ]

    tool_log = []
    total_input_tokens = 0
    total_output_tokens = 0
    context_incomplete = False

    for i in range(MAX_AGENT_ITERATIONS):
        try:
            response = llm.complete(messages, tools=TOOL_SCHEMAS)
        except Exception as exc:
            logger.warning("LLM call failed gathering context for %s: %s", alert["alert_id"], exc)
            context_incomplete = True
            break

        total_input_tokens += response.input_tokens
        total_output_tokens += response.output_tokens

        assistant_message = {"role": "assistant", "content": response.text}
        if response.tool_calls:
            assistant_message["tool_calls"] = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])},
                }
                for tc in response.tool_calls
            ]
        messages.append(assistant_message)

        if not response.tool_calls:
            break

        for tc in response.tool_calls:
            result = _run_tool(tc["name"], tc["arguments"], frozen_dispositions_path)
            result_text = json.dumps(_compact(result), default=str)
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result_text})
            tool_log.append(
                {
                    "iteration": i,
                    "tool": tc["name"],
                    "arguments": tc["arguments"],
                    "result_tokens_est": _estimate_tokens(result_text),
                }
            )
    else:
        context_incomplete = True

    iterations_used = i + 1

    _write_trajectory(
        alert["alert_id"], tool_log, iterations_used, context_incomplete, total_input_tokens, total_output_tokens
    )

    return GatheredContext(
        alert_id=alert["alert_id"],
        messages=messages,
        tool_calls_made=tool_log,
        iterations_used=iterations_used,
        context_incomplete=context_incomplete,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
    )

"""L2 tools: read-only, aggregate-only views over data/sample.csv,
data/accounts.json, data/alerts.json, and (once L3 exists) data/dispositions.json.

Every tool returns 8-12 pre-aggregated fields — never raw transaction rows.
Raw rows would exhaust the daily token budget within a handful of alerts
(DESIGN.md's constraint on this layer).

Data integrity: counterparty-only accounts (is_seed_account=False in
data/accounts.json) only have partial histories in this sample — their
captured transactions are limited to whatever touched a seed account, not
their full real-world activity. get_transaction_pattern and
get_peer_comparison both depend on an account's OWN overall history, so both
return data_complete=False when queried on a non-seed account, and
get_peer_comparison's peer population is restricted to seed accounts only,
since only they have complete, comparable histories.

Never exposes Is Laundering / is_laundering anywhere — these tools feed an
LLM that must reason from the same evidence a human analyst would have, not
the ground-truth label.
"""

import json

import numpy as np
import pandas as pd

from src.config import MAX_PRIOR_ALERTS_LISTED, PEER_VOLUME_BAND
from src.l0_ingest import load_transactions

TXNS_PATH = "data/sample.csv"
ACCOUNTS_PATH = "data/accounts.json"
ALERTS_PATH = "data/alerts.json"
DISPOSITIONS_PATH = "data/dispositions.json"  # L3's output; may not exist yet

# Loaded once per process and reused — an L2 investigation calls these tools
# repeatedly across several agent iterations, and re-parsing a 50K-row CSV
# on every call would be wasteful. Each pipeline run is its own process
# anyway (this project's established pattern), so staleness within one
# process isn't a real concern.
_cache: dict = {}


def _load_txns() -> pd.DataFrame:
    if "txns" not in _cache:
        _cache["txns"] = load_transactions(TXNS_PATH)
    return _cache["txns"]


def _load_accounts() -> dict:
    if "accounts" not in _cache:
        with open(ACCOUNTS_PATH) as f:
            _cache["accounts"] = json.load(f)
    return _cache["accounts"]


def _load_alerts() -> list[dict]:
    if "alerts" not in _cache:
        with open(ALERTS_PATH) as f:
            _cache["alerts"] = json.load(f)
    return _cache["alerts"]


def _load_dispositions(frozen_dispositions_path: str | None = None) -> dict:
    """Live (frozen_dispositions_path=None): read data/dispositions.json
    fresh every call, deliberately NOT cached — unlike txns/accounts/alerts,
    this file can be written mid-batch-run as L3 dispositions earlier
    alerts, and a stale in-process cache would silently miss that.

    Frozen (a path given): cached, since a frozen snapshot is immutable by
    construction — see get_prior_alerts' docstring for why this exists."""
    if frozen_dispositions_path is None:
        try:
            with open(DISPOSITIONS_PATH) as f:
                return json.load(f)
        except FileNotFoundError:
            return {}

    cache_key = f"dispositions:{frozen_dispositions_path}"
    if cache_key not in _cache:
        try:
            with open(frozen_dispositions_path) as f:
                _cache[cache_key] = json.load(f)
        except FileNotFoundError:
            _cache[cache_key] = {}
    return _cache[cache_key]


def _touches(txns: pd.DataFrame, account_id: str) -> pd.DataFrame:
    return txns[(txns["from_account"] == account_id) | (txns["to_account"] == account_id)]


def _require_profile(account_id: str) -> dict:
    profile = _load_accounts().get(account_id)
    if profile is None:
        raise ValueError(f"unknown account_id: {account_id!r}")
    return profile


def get_counterparty_history(account_id: str, counterparty_id: str) -> dict:
    """Aggregate stats on the direct relationship between account_id and one
    specific counterparty_id. Complete regardless of either account's
    is_seed_account status, as long as at least one of the two is a seed
    account — a seed account's captured transactions include every
    counterparty it ever dealt with, by construction."""
    txns = _load_txns()
    mask = ((txns["from_account"] == account_id) & (txns["to_account"] == counterparty_id)) | (
        (txns["from_account"] == counterparty_id) & (txns["to_account"] == account_id)
    )
    pair = txns[mask]

    if pair.empty:
        return {
            "account_id": account_id,
            "counterparty_id": counterparty_id,
            "txn_count": 0,
            "total_sent_to_counterparty": 0.0,
            "total_received_from_counterparty": 0.0,
            "avg_txn_amount": 0.0,
            "first_txn": None,
            "last_txn": None,
            "distinct_days_active": 0,
            "currencies_used": [],
            "payment_formats": [],
        }

    sent = pair[pair["from_account"] == account_id]
    received = pair[pair["to_account"] == account_id]
    all_amounts = pd.concat([sent["amount_paid"], received["amount_received"]])

    return {
        "account_id": account_id,
        "counterparty_id": counterparty_id,
        "txn_count": int(len(pair)),
        "total_sent_to_counterparty": float(sent["amount_paid"].sum()),
        "total_received_from_counterparty": float(received["amount_received"].sum()),
        "avg_txn_amount": float(all_amounts.mean()),
        "first_txn": pair["timestamp"].min().isoformat(),
        "last_txn": pair["timestamp"].max().isoformat(),
        "distinct_days_active": int(pair["timestamp"].dt.date.nunique()),
        "currencies_used": sorted(set(pair["payment_currency"]) | set(pair["receiving_currency"])),
        "payment_formats": sorted(pair["payment_format"].unique().tolist()),
    }


def get_prior_alerts(account_id: str, frozen_dispositions_path: str | None = None) -> dict:
    """This account's own alert history and how each was previously
    dispositioned. disposition is None for an alert L3 hasn't ruled on yet
    (expected for all alerts until L3 exists; still expected for some after,
    since not every alert gets reviewed immediately).

    frozen_dispositions_path is NOT part of this tool's LLM-facing schema —
    it's internal plumbing for reproducible evaluation, injected by the
    caller (src/l2_context.py), never something the model supplies. Default
    (None) reads the live data/dispositions.json, which L3 may be actively
    writing to during the same batch run: alert 50's investigation would
    then see real dispositions from alerts 1-49, which is realistic but
    makes eval results depend on processing order — re-running the same
    batch in a different order could change what "prior alerts" context
    each alert sees. run_eval.py instead passes a path to an immutable
    snapshot (frozen once per eval run, empty for the very first alert) so
    every alert sees identical prior state regardless of its position in
    the batch. See DESIGN.md's Known Limitations for this tradeoff."""
    matching = sorted(
        (a for a in _load_alerts() if a["account_id"] == account_id),
        key=lambda a: a["generated_at"],
    )
    dispositions = _load_dispositions(frozen_dispositions_path)

    enriched = [
        {
            "alert_id": a["alert_id"],
            "rule_triggered": a["rule_triggered"],
            "severity": a["severity"],
            "exposure_amount": a["exposure_amount"],
            "generated_at": a["generated_at"],
            "disposition": dispositions.get(a["alert_id"], {}).get("disposition"),
        }
        for a in matching
    ]

    escalate_count = sum(1 for e in enriched if e["disposition"] == "escalate")
    close_count = sum(1 for e in enriched if e["disposition"] == "close")

    return {
        "account_id": account_id,
        "alert_count": len(enriched),
        "escalate_count": escalate_count,
        "close_count": close_count,
        "undecided_count": len(enriched) - escalate_count - close_count,
        "avg_severity": float(np.mean([e["severity"] for e in enriched])) if enriched else 0.0,
        "distinct_rules_triggered": sorted({r for e in enriched for r in e["rule_triggered"].split(",")}),
        "most_recent_alert_at": enriched[-1]["generated_at"] if enriched else None,
        "alerts": enriched[-MAX_PRIOR_ALERTS_LISTED:],
    }


def get_transaction_pattern(account_id: str, days: int = 90) -> dict:
    """Windowed aggregate activity for account_id over the trailing `days`
    days, anchored at this account's own most recent transaction (not an
    absolute date — the dataset has no real "now"). data_complete is False
    when account_id isn't a seed account: its captured history only
    includes transactions that happened to touch a seed account, so these
    numbers understate true volume. Note: data/sample.csv spans only ~13
    days total, so days=90 (the default) won't reflect 90 real days here —
    it'll just include everything available for this account."""
    # Defensive coercion: smaller/free-tier models sometimes emit "7"
    # instead of 7 for an integer parameter. Groq's own tool-call validation
    # rejects that against a strict {"type": "integer"} schema before this
    # function ever runs, so the schema below accepts string or integer —
    # this coercion is what makes that actually usable.
    days = int(days)
    profile = _require_profile(account_id)
    touched = _touches(_load_txns(), account_id)

    if touched.empty:
        return {
            "account_id": account_id,
            "days": days,
            "data_complete": bool(profile["is_seed_account"]),
            "txn_count": 0,
            "total_sent": 0.0,
            "total_received": 0.0,
            "unique_counterparties": 0,
            "avg_txn_amount": 0.0,
            "currencies_used": [],
            "payment_formats": [],
            "window_start": None,
            "window_end": None,
        }

    anchor = touched["timestamp"].max()
    windowed = touched[touched["timestamp"] >= anchor - pd.Timedelta(days=days)]

    sent = windowed[windowed["from_account"] == account_id]
    received = windowed[windowed["to_account"] == account_id]
    counterparties = (
        set(sent["to_account"]) | set(received["from_account"])
    ) - {account_id}
    amounts = pd.concat([sent["amount_paid"], received["amount_received"]])

    return {
        "account_id": account_id,
        "days": days,
        "data_complete": bool(profile["is_seed_account"]),
        "txn_count": int(len(windowed)),
        "total_sent": float(sent["amount_paid"].sum()),
        "total_received": float(received["amount_received"].sum()),
        "unique_counterparties": len(counterparties),
        "avg_txn_amount": float(amounts.mean()) if len(amounts) else 0.0,
        "currencies_used": sorted(set(windowed["payment_currency"]) | set(windowed["receiving_currency"])),
        "payment_formats": sorted(windowed["payment_format"].unique().tolist()),
        "window_start": windowed["timestamp"].min().isoformat(),
        "window_end": windowed["timestamp"].max().isoformat(),
    }


def get_peer_comparison(account_id: str) -> dict:
    """Percentile standing of account_id's txn_count, avg_txn_amount,
    unique_counterparties, and total_sent against other seed accounts of
    similar transaction volume (within PEER_VOLUME_BAND of its own
    txn_count). data_complete is False when account_id isn't itself a seed
    account: the profile numbers this comparison is based on are partial,
    so the computed percentile may understate its true standing. Peer
    population is seed accounts only — only they have complete, comparable
    histories to compare against."""
    profile = _require_profile(account_id)
    accounts = _load_accounts()

    seed_profiles = [p for aid, p in accounts.items() if p["is_seed_account"] and aid != account_id]

    txn_count = profile["txn_count"]
    lo, hi = txn_count / PEER_VOLUME_BAND, txn_count * PEER_VOLUME_BAND
    peers = [p for p in seed_profiles if lo <= p["txn_count"] <= hi]

    def percentile_of(value, population):
        if not population:
            return None
        return float((np.array(population) <= value).mean() * 100)

    peer_avg_amounts = [p["avg_txn_amount"] for p in peers]
    peer_unique_cps = [p["unique_counterparties"] for p in peers]
    peer_total_sent = [p["total_sent"] for p in peers]

    return {
        "account_id": account_id,
        "data_complete": bool(profile["is_seed_account"]),
        "peer_group_size": len(peers),
        "txn_count_percentile": percentile_of(txn_count, [p["txn_count"] for p in seed_profiles]),
        "avg_txn_amount_percentile": percentile_of(profile["avg_txn_amount"], peer_avg_amounts),
        "unique_counterparties_percentile": percentile_of(profile["unique_counterparties"], peer_unique_cps),
        "total_sent_percentile": percentile_of(profile["total_sent"], peer_total_sent),
        "peer_median_txn_count": float(np.median([p["txn_count"] for p in peers])) if peers else None,
        "peer_median_avg_txn_amount": float(np.median(peer_avg_amounts)) if peers else None,
        "peer_median_unique_counterparties": float(np.median(peer_unique_cps)) if peers else None,
    }


TOOLS = {
    "get_counterparty_history": get_counterparty_history,
    "get_prior_alerts": get_prior_alerts,
    "get_transaction_pattern": get_transaction_pattern,
    "get_peer_comparison": get_peer_comparison,
}

# OpenAI function-calling format (src/llm.py translates this to Anthropic's
# tool shape when needed — callers never write provider-specific schemas).
#
# Descriptions state precisely when each tool is useful AND when it isn't:
# a vague description ("gets account info") gives the model no basis to
# choose between tools, which produces fixed-order calling (always try tool
# 1, then 2, then 3...) regardless of what the alert actually needs —
# defeating the point of a genuinely agentic loop where step count and
# tool choice should vary with what's actually found.
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_counterparty_history",
            "description": (
                "Aggregate stats (transaction count, amounts, dates, currencies) for the "
                "direct relationship between account_id and ONE specific counterparty_id. "
                "Use this when an alert's evidence centers on a specific counterparty — e.g. "
                "repeated payments to the same recipient — or to check whether a flagged pair "
                "has a long, ordinary transaction history that makes the alert look more "
                "benign. Do NOT use this for alerts about a spread across MANY counterparties "
                "(e.g. fan_out) — there's no single pair to inspect there; use "
                "get_transaction_pattern instead. Requires a specific counterparty_id already "
                "known from the alert's evidence, not a general 'who does this account deal "
                "with' question."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "string", "description": "The account under investigation."},
                    "counterparty_id": {
                        "type": "string",
                        "description": "The specific other account to check the relationship with.",
                    },
                },
                "required": ["account_id", "counterparty_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_prior_alerts",
            "description": (
                "This account's own alert history: how many times it's been alerted before, "
                "which rules fired, and how each was previously dispositioned "
                "(escalate/close/undecided). Use this to check whether the account is a repeat "
                "offender — a prior escalate raises the prior on the current alert; a string of "
                "prior closes on the same rule suggests the pattern is usually benign for this "
                "account. Do NOT use this to judge whether current activity is unusual in "
                "volume or size — it only reports past ALERTS, not past TRANSACTIONS; use "
                "get_transaction_pattern or get_peer_comparison for that. Safe to call on an "
                "account with no alert history — returns alert_count=0, just uninformative."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "string", "description": "The account to look up alert history for."},
                },
                "required": ["account_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_transaction_pattern",
            "description": (
                "Windowed aggregate activity (transaction count, amounts, counterparties) for "
                "account_id over the trailing `days` days. Use this when the alert's premise "
                "involves a CHANGE over time — e.g. velocity_spike claims a sudden burst, and "
                "you want the actual windowed numbers to judge how sharp the change really is. "
                "Check data_complete in the response: it's false when account_id isn't one of "
                "the sampler's seed accounts, meaning the numbers understate true activity — "
                "weight accordingly, don't treat them as ground truth. Do NOT use this to "
                "compare against OTHER accounts — it only describes this one account's own "
                "history; use get_peer_comparison for relative context. This dataset spans only "
                "about 13 days total, so a large `days` value (including the default 90) won't "
                "reflect that many real days — it'll just include everything available."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "string", "description": "The account to compute the windowed pattern for."},
                    "days": {
                        "type": ["integer", "string"],
                        "description": (
                            "Trailing window size in days, anchored at this account's most "
                            "recent transaction. Default 90. Pass a whole number (a numeral "
                            "string like \"7\" is also accepted)."
                        ),
                        "default": 90,
                    },
                },
                "required": ["account_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_peer_comparison",
            "description": (
                "Percentile standing of account_id's transaction count, average transaction "
                "size, counterparty count, and total sent, against other seed accounts of "
                "SIMILAR transaction volume. Use this to judge whether an account's overall "
                "activity level is unusual for an account its size — a large, genuinely busy "
                "account and a small one shouldn't be judged by the same absolute numbers. "
                "Check data_complete in the response: it's false when account_id isn't itself "
                "a seed account, meaning its own profile numbers (which this comparison is "
                "based on) are partial. The peer population is restricted to seed accounts "
                "only, since only they have complete, comparable histories. Do NOT use this for "
                "a recency or time-window question (e.g. 'did activity spike this week') — "
                "that's get_transaction_pattern's job; this tool has no time dimension, it's a "
                "snapshot of overall behavior."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "account_id": {"type": "string", "description": "The account to compare against its peers."},
                },
                "required": ["account_id"],
            },
        },
    },
]

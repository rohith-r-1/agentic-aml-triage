"""L1: typology rules that generate alerts from transactions.

Deterministic. Pure pandas — no LLM anywhere in this file. Rules are
enumerable and auditable, which is why this layer is ordinary code rather
than an agent: regulators require explainable detection logic, and there's
no judgment call involved in evaluating a fixed rule.
"""

from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

# Structuring: outgoing transactions clustered just under a $10,000 reporting
# threshold, repeated within a short window — the classic smurfing pattern.
STRUCTURING_MIN_AMOUNT = 9_000
STRUCTURING_MAX_AMOUNT = 9_999
STRUCTURING_MIN_COUNT = 3
STRUCTURING_WINDOW = pd.Timedelta(days=7)

# Rapid passthrough: an account moves most of an incoming amount back out
# almost immediately — money doesn't rest, it layers through. MIN_AMOUNT
# excludes trivial incoming amounts (cents), which would otherwise trivially
# clear an 80% bar against literally any later transaction.
# MIN_AMOUNT raised from 1,000 to 100,000 as a volume-only tuning pass (see
# scripts/generate_alerts.py) — at 1,000 this rule alone produced 562 raw
# matches, the largest single contributor to an alert count far above the
# 150-300 target. Not a precision fix: still flags every account whose
# passthrough ratio clears 80%, just at a higher dollar floor.
PASSTHROUGH_MIN_RATIO = 0.8
PASSTHROUGH_MIN_AMOUNT = 100_000
PASSTHROUGH_WINDOW = pd.Timedelta(hours=48)

# Round amounts: outgoing transactions in suspiciously "clean" denominations
# — real payments (invoices, payroll, purchases) rarely land on an exact
# multiple; repeated round numbers suggest an arbitrarily chosen amount.
ROUND_AMOUNTS_MULTIPLE = 10_000
ROUND_AMOUNTS_MIN_COUNT = 3
ROUND_AMOUNTS_WINDOW = pd.Timedelta(days=30)

# Fan-out: one account spraying money out to many distinct counterparties in
# a short window — a common precursor to layering (split now, converge or
# obscure later).
FANOUT_MIN_COUNTERPARTIES = 10
FANOUT_WINDOW = pd.Timedelta(days=7)

# Cross-currency layering: repeated currency conversion on either side of an
# account's transactions (unlike the rules above, this isn't restricted to
# outgoing — receiving a converted currency is just as much evidence of
# layering as sending one).
CROSS_CURRENCY_MIN_COUNT = 3
CROSS_CURRENCY_WINDOW = pd.Timedelta(hours=72)

# Velocity spike: an account suddenly transacting far more than its own
# recent history — the account is its own baseline, not a peer group.
# MIN_HISTORY guards against a new account's first burst of activity looking
# like a spike against an almost-empty baseline.
# MIN_HISTORY raised from 20 to 80 as a volume-only tuning pass (see
# scripts/generate_alerts.py). This isn't just a knob turn: data/sample.csv
# spans only ~13 days total, so with a 90-day VELOCITY_LONG_WINDOW, EVERY
# transaction's "90-day" baseline is actually truncated to whatever short
# history exists so far in the dataset — which deflates the baseline and
# made 1,850 of ~9,800 accounts look like spikes at the original threshold.
# Requiring more history before evaluating directly targets that mismatch
# (a thinly-populated baseline is less trustworthy), rather than tightening
# the 3x multiplier itself, which turned out to be a much blunter lever:
# it barely moved the count across a wide range of values, then cliffed to
# zero matches.
VELOCITY_SHORT_WINDOW = pd.Timedelta(days=7)
VELOCITY_LONG_WINDOW = pd.Timedelta(days=90)
VELOCITY_MULTIPLIER = 3
VELOCITY_MIN_HISTORY = 80


@dataclass
class RuleMatch:
    account_id: str
    rule_name: str
    severity: float  # 0-1
    txn_ids: list[int]
    window_start: datetime
    window_end: datetime


def _build_touches(txns: pd.DataFrame) -> pd.DataFrame:
    """One row per (account, transaction), covering both sides — a
    transaction where the account is on both sides (a self-transaction)
    collapses to a single touch instead of two. Shared by rules that care
    about an account's activity regardless of whether it sent or received,
    as opposed to the outgoing-only rules above."""
    cols = ["txn_id", "timestamp"]
    from_side = txns[cols + ["from_account"]].rename(columns={"from_account": "account"})
    to_side = txns[cols + ["to_account"]].rename(columns={"to_account": "account"})
    touches = pd.concat([from_side, to_side], ignore_index=True)
    return touches.drop_duplicates(subset=["txn_id", "account"])


def _count_severity(count: int | float, min_count: int | float) -> float:
    """Scales linearly with how far the window's transaction count exceeds
    the minimum: exactly at the threshold is the weakest possible match
    (0.5), saturating at 1.0 once the window holds twice the threshold —
    beyond that, more transactions in the same window don't make the
    pattern more suspicious, just more of it. Shared convention for every
    rule in this file whose evidence is "count of qualifying transactions
    in a window" (structuring, round amounts)."""
    return min(1.0, count / (min_count * 2))


def _account_rolling_windows(group: pd.DataFrame, window: pd.Timedelta) -> pd.DataFrame:
    """For every candidate transaction in one account's (sorted) history,
    compute the size of its trailing window and the row it starts at.

    Vectorized via searchsorted rather than scanning transactions one at a
    time: for each timestamp t, the window start is the first row whose
    timestamp is >= t - window, found for every row in the group at once.
    """
    timestamps = group["timestamp"].to_numpy()
    global_index = group.index.to_numpy()
    local_start = np.searchsorted(timestamps, timestamps - window, side="left")
    return group.assign(
        window_start_row=global_index[local_start],
        rolling_count=np.arange(len(timestamps)) - local_start + 1,
    )


def _windowed_count_matches(
    candidates: pd.DataFrame,
    *,
    window: pd.Timedelta,
    min_count: int,
    rule_name: str,
    account_col: str = "from_account",
) -> list[RuleMatch]:
    """Shared engine behind structuring, round-amounts, and cross-currency
    layering: all three are "N+ transactions meeting some per-transaction
    criterion within a rolling time window", differing only in the filter,
    window size, count threshold, and which column identifies the account
    (outgoing-only rules use `from_account`; rules that care about an account
    regardless of role pass a precomputed `account` column instead).
    `candidates` must already be filtered to rows meeting the criterion
    (`account_col`, `timestamp`, `txn_id` required).
    """
    if candidates.empty:
        return []
    candidates = candidates.sort_values([account_col, "timestamp"]).reset_index(drop=True)

    annotated = candidates.groupby(account_col, group_keys=False)[candidates.columns].apply(
        _account_rolling_windows, window=window
    )

    flagged = annotated[annotated["rolling_count"] >= min_count]
    if flagged.empty:
        return []

    # One match per account: its single strongest (largest) qualifying window.
    strongest = flagged.loc[flagged.groupby(account_col)["rolling_count"].idxmax()]

    matches = []
    for end_row, row in strongest.iterrows():
        txn_window = candidates.iloc[row["window_start_row"] : end_row + 1]
        matches.append(
            RuleMatch(
                account_id=row[account_col],
                rule_name=rule_name,
                severity=_count_severity(int(row["rolling_count"]), min_count),
                txn_ids=txn_window["txn_id"].tolist(),
                window_start=txn_window["timestamp"].min(),
                window_end=txn_window["timestamp"].max(),
            )
        )
    return matches


def detect_structuring(txns: pd.DataFrame) -> list[RuleMatch]:
    """Flag accounts with 3+ outgoing transactions of $9,000-9,999 within any
    rolling 7-day window.

    `txns` should come from src.l0_ingest.load_transactions, which supplies
    the normalized columns this depends on: txn_id, timestamp, from_account,
    amount_paid.
    """
    candidates = txns[txns["amount_paid"].between(STRUCTURING_MIN_AMOUNT, STRUCTURING_MAX_AMOUNT)]
    return _windowed_count_matches(
        candidates, window=STRUCTURING_WINDOW, min_count=STRUCTURING_MIN_COUNT, rule_name="structuring"
    )


def detect_round_amounts(txns: pd.DataFrame) -> list[RuleMatch]:
    """Flag accounts with 3+ outgoing transactions that are exact multiples
    of $10,000 within any rolling 30-day window.

    `txns` should come from src.l0_ingest.load_transactions.
    """
    remainder = txns["amount_paid"] % ROUND_AMOUNTS_MULTIPLE
    is_round = (txns["amount_paid"] > 0) & (
        (remainder < 1e-6) | (remainder > ROUND_AMOUNTS_MULTIPLE - 1e-6)
    )
    candidates = txns[is_round]
    return _windowed_count_matches(
        candidates, window=ROUND_AMOUNTS_WINDOW, min_count=ROUND_AMOUNTS_MIN_COUNT, rule_name="round_amounts"
    )


def detect_cross_currency_layering(txns: pd.DataFrame) -> list[RuleMatch]:
    """Flag 3+ transactions within a rolling 72-hour window where
    payment_currency != receiving_currency, for the same account.

    "Same account" here means either side of the transaction — sending a
    payment that arrives in a different currency and receiving one are both
    counted, unlike structuring/round-amounts which only look at outgoing
    activity. A transaction where the account appears on both sides (a
    self-conversion) is counted once, not twice.

    `txns` should come from src.l0_ingest.load_transactions.
    """
    cross_currency = txns[txns["payment_currency"] != txns["receiving_currency"]]
    if cross_currency.empty:
        return []

    touches = _build_touches(cross_currency)

    return _windowed_count_matches(
        touches,
        window=CROSS_CURRENCY_WINDOW,
        min_count=CROSS_CURRENCY_MIN_COUNT,
        rule_name="cross_currency_layering",
        account_col="account",
    )


def _passthrough_severity(ratio: float) -> float:
    """Same convention as structuring: the weakest possible match, right at
    the threshold, scores 0.5. Unlike structuring's open-ended transaction
    count, this metric has a natural ceiling — ratio 1.0 means the entire
    incoming amount left again, which is as strong as this evidence gets —
    so severity scales linearly from 0.5 at the 80% threshold to 1.0 there."""
    return min(1.0, max(0.5, 0.5 + 0.5 * (ratio - PASSTHROUGH_MIN_RATIO) / (1.0 - PASSTHROUGH_MIN_RATIO)))


def _account_passthrough_matches(incoming_group: pd.DataFrame, outgoing_by_account: dict) -> pd.DataFrame:
    """For every qualifying incoming transaction in one account's history,
    find the largest outgoing transaction (excluding the same transaction —
    self-transfers otherwise trivially "match" themselves) within the
    following 48 hours.

    The window boundaries are found vectorized via searchsorted, same as
    structuring. Picking the single largest amount within each window isn't
    reducible to prefix-sum arithmetic the way a count or total is (it's a
    range-max query over a different window per row), so that part is a
    small loop bounded by this account's own incoming-transaction count —
    not a scan over the full transaction table.
    """
    account = incoming_group.name
    out = outgoing_by_account.get(account)
    n = len(incoming_group)
    if out is None:
        return incoming_group.assign(match_txn_id=-1, match_amount=0.0, match_timestamp=pd.NaT)

    in_timestamps = incoming_group["timestamp"].to_numpy()
    in_txn_ids = incoming_group["txn_id"].to_numpy()
    window_lo = np.searchsorted(out["timestamps"], in_timestamps, side="left")
    window_hi = np.searchsorted(out["timestamps"], in_timestamps + PASSTHROUGH_WINDOW, side="right")

    match_txn_id = np.full(n, -1, dtype="int64")
    match_amount = np.zeros(n)
    match_timestamp = np.full(n, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    for k in range(n):
        lo, hi = window_lo[k], window_hi[k]
        if hi <= lo:
            continue
        window_ids = out["txn_ids"][lo:hi]
        candidate_mask = window_ids != in_txn_ids[k]
        if not candidate_mask.any():
            continue
        window_amounts = out["amounts"][lo:hi][candidate_mask]
        window_ids = window_ids[candidate_mask]
        window_timestamps = out["timestamps"][lo:hi][candidate_mask]
        best = np.argmax(window_amounts)
        match_txn_id[k] = window_ids[best]
        match_amount[k] = window_amounts[best]
        match_timestamp[k] = window_timestamps[best]

    return incoming_group.assign(
        match_txn_id=match_txn_id, match_amount=match_amount, match_timestamp=match_timestamp
    )


def detect_rapid_passthrough(txns: pd.DataFrame) -> list[RuleMatch]:
    """Flag an account that sends out >=80% of an incoming amount within 48
    hours of receiving it.

    `txns` should come from src.l0_ingest.load_transactions. Only incoming
    amounts >= PASSTHROUGH_MIN_AMOUNT are considered (see module docstring
    comment above the constant).
    """
    incoming = txns[["txn_id", "timestamp", "to_account", "amount_received"]].rename(
        columns={"to_account": "account", "amount_received": "amount"}
    )
    incoming = incoming[incoming["amount"] >= PASSTHROUGH_MIN_AMOUNT]
    if incoming.empty:
        return []

    outgoing = (
        txns[["txn_id", "timestamp", "from_account", "amount_paid"]]
        .rename(columns={"from_account": "account", "amount_paid": "amount"})
        .sort_values(["account", "timestamp"])
    )
    outgoing_by_account = {
        account: {
            "timestamps": group["timestamp"].to_numpy(),
            "amounts": group["amount"].to_numpy(),
            "txn_ids": group["txn_id"].to_numpy(),
        }
        for account, group in outgoing.groupby("account")
    }

    annotated = incoming.groupby("account", group_keys=False)[incoming.columns].apply(
        _account_passthrough_matches, outgoing_by_account=outgoing_by_account
    )

    # Capped at the incoming amount itself: a much larger, unrelated outgoing
    # transaction landing in the same window isn't stronger evidence that
    # *this* money passed through than the full amount leaving would be.
    explained = np.minimum(annotated["match_amount"], annotated["amount"])
    annotated["ratio"] = np.where(annotated["amount"] > 0, explained / annotated["amount"], 0.0)

    flagged = annotated[annotated["ratio"] >= PASSTHROUGH_MIN_RATIO]
    if flagged.empty:
        return []

    # One match per account: its single strongest (highest-ratio) instance.
    strongest = flagged.loc[flagged.groupby("account")["ratio"].idxmax()]

    matches = []
    for _, row in strongest.iterrows():
        matches.append(
            RuleMatch(
                account_id=row["account"],
                rule_name="rapid_passthrough",
                severity=_passthrough_severity(row["ratio"]),
                txn_ids=[int(row["txn_id"]), int(row["match_txn_id"])],
                window_start=row["timestamp"],
                window_end=row["match_timestamp"],
            )
        )
    return matches


def _account_fanout_windows(group: pd.DataFrame) -> pd.DataFrame:
    """For every outgoing transaction in one account's (sorted) history,
    the number of *distinct* counterparties in its trailing 7-day window.

    Unlike the other rules in this file, distinct-count-in-a-window has no
    closed-form vectorization via searchsorted/cumulative arithmetic: sliding
    the window's left edge forward only shrinks the distinct count if the
    counterparty being dropped doesn't still appear elsewhere in the window,
    which depends on the actual membership, not just a position. This needs
    an explicit two-pointer scan with a running per-counterparty count — but
    it's still O(n) per account (each transaction enters and leaves the
    window's tally exactly once), not O(n^2).
    """
    timestamps = group["timestamp"].to_numpy()
    counterparties = group["to_account"].to_numpy()
    global_index = group.index.to_numpy()
    n = len(group)

    window_start_row = np.empty(n, dtype=global_index.dtype)
    distinct_count = np.empty(n, dtype=np.int64)

    counts = {}
    left = 0
    for right in range(n):
        cp = counterparties[right]
        counts[cp] = counts.get(cp, 0) + 1
        while timestamps[right] - timestamps[left] > FANOUT_WINDOW:
            left_cp = counterparties[left]
            counts[left_cp] -= 1
            if counts[left_cp] == 0:
                del counts[left_cp]
            left += 1
        window_start_row[right] = global_index[left]
        distinct_count[right] = len(counts)

    return group.assign(window_start_row=window_start_row, distinct_count=distinct_count)


def detect_fan_out(txns: pd.DataFrame) -> list[RuleMatch]:
    """Flag an account sending to 10+ distinct counterparties within a
    rolling 7-day window. Self-transactions are excluded — they can't be a
    counterparty of themselves and would otherwise inflate nothing, but
    it's still wrong to count them as one.

    `txns` should come from src.l0_ingest.load_transactions.
    """
    candidates = txns[txns["from_account"] != txns["to_account"]]
    if candidates.empty:
        return []
    candidates = candidates.sort_values(["from_account", "timestamp"]).reset_index(drop=True)

    annotated = candidates.groupby("from_account", group_keys=False)[candidates.columns].apply(
        _account_fanout_windows
    )

    flagged = annotated[annotated["distinct_count"] >= FANOUT_MIN_COUNTERPARTIES]
    if flagged.empty:
        return []

    # One match per account: its single strongest (most distinct counterparties) window.
    strongest = flagged.loc[flagged.groupby("from_account")["distinct_count"].idxmax()]

    matches = []
    for end_row, row in strongest.iterrows():
        txn_window = candidates.iloc[row["window_start_row"] : end_row + 1]
        matches.append(
            RuleMatch(
                account_id=row["from_account"],
                rule_name="fan_out",
                severity=_count_severity(int(row["distinct_count"]), FANOUT_MIN_COUNTERPARTIES),
                txn_ids=txn_window["txn_id"].tolist(),
                window_start=txn_window["timestamp"].min(),
                window_end=txn_window["timestamp"].max(),
            )
        )
    return matches


def _account_velocity_windows(group: pd.DataFrame) -> pd.DataFrame:
    """For every transaction in one account's (sorted) history, the size of
    its trailing 7-day and 90-day windows — found the same vectorized way as
    the other windowed rules, just two searchsorted passes instead of one."""
    timestamps = group["timestamp"].to_numpy()
    global_index = group.index.to_numpy()
    idx = np.arange(len(timestamps))

    short_start = np.searchsorted(timestamps, timestamps - VELOCITY_SHORT_WINDOW, side="left")
    long_start = np.searchsorted(timestamps, timestamps - VELOCITY_LONG_WINDOW, side="left")

    return group.assign(
        short_start_row=global_index[short_start],
        short_count=idx - short_start + 1,
        long_count=idx - long_start + 1,
    )


def detect_velocity_spike(txns: pd.DataFrame) -> list[RuleMatch]:
    """Flag an account whose 7-day transaction count exceeds 3x its own
    90-day rolling baseline rate. Requires at least 20 transactions of
    trailing 90-day history, so a new account's first burst of activity
    (measured against a nearly empty baseline) doesn't trivially qualify.

    "Transaction count" considers either side of a transaction — like
    cross-currency layering, not restricted to outgoing activity, since an
    incoming burst is just as much a velocity spike as an outgoing one.

    `txns` should come from src.l0_ingest.load_transactions.
    """
    touches = _build_touches(txns)
    if touches.empty:
        return []
    touches = touches.sort_values(["account", "timestamp"]).reset_index(drop=True)

    annotated = touches.groupby("account", group_keys=False)[touches.columns].apply(
        _account_velocity_windows
    )

    # The 7-day window is a trailing subset of the same 90-day window (both
    # end at the same transaction), so the 90-day count already includes the
    # spike itself. Converting it to a 7-day-equivalent rate and comparing
    # is equivalent to asking: does the most recent week account for a
    # disproportionate share of the account's whole 90-day history?
    baseline_rate = annotated["long_count"] * (VELOCITY_SHORT_WINDOW / VELOCITY_LONG_WINDOW)
    annotated["spike_ratio"] = annotated["short_count"] / baseline_rate

    flagged = annotated[
        (annotated["long_count"] >= VELOCITY_MIN_HISTORY) & (annotated["spike_ratio"] > VELOCITY_MULTIPLIER)
    ]
    if flagged.empty:
        return []

    # One match per account: its single strongest (highest-ratio) spike.
    strongest = flagged.loc[flagged.groupby("account")["spike_ratio"].idxmax()]

    matches = []
    for end_row, row in strongest.iterrows():
        txn_window = touches.iloc[row["short_start_row"] : end_row + 1]
        matches.append(
            RuleMatch(
                account_id=row["account"],
                rule_name="velocity_spike",
                severity=_count_severity(row["spike_ratio"], VELOCITY_MULTIPLIER),
                txn_ids=txn_window["txn_id"].tolist(),
                window_start=txn_window["timestamp"].min(),
                window_end=txn_window["timestamp"].max(),
            )
        )
    return matches

"""Run all six L1 rules over data/sample.csv, merge overlapping matches on
the same account into alerts, and write data/alerts.json.

Deterministic end to end: same input data always produces the same alerts
with the same alert_ids, since alert_id is derived from (account_id,
rule_triggered, window_start) rather than a random UUID.
"""

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.l0_ingest import load_transactions
from src.l1_rules import (
    RuleMatch,
    detect_cross_currency_layering,
    detect_fan_out,
    detect_rapid_passthrough,
    detect_round_amounts,
    detect_structuring,
    detect_velocity_spike,
)

INPUT_PATH = "data/sample.csv"
OUTPUT_PATH = "data/alerts.json"

RULES = [
    detect_structuring,
    detect_rapid_passthrough,
    detect_round_amounts,
    detect_fan_out,
    detect_cross_currency_layering,
    detect_velocity_spike,
]


def make_alert_id(account_id: str, rule_triggered: str, window_start: datetime) -> str:
    """Deterministic, not a random UUID — the same (account, rules, window)
    always produces the same ID, so a golden set can reference it stably."""
    key = f"{account_id}|{rule_triggered}|{window_start.isoformat()}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def merge_matches(matches: list[RuleMatch]) -> list[tuple[str, list[RuleMatch]]]:
    """Merge matches on the same account whose windows overlap into a single
    cluster (one alert). Standard merge-overlapping-intervals sweep, run
    per account: sort by window_start, and fold the next match into the
    current cluster whenever it starts before the cluster's current end.
    """
    by_account: dict[str, list[RuleMatch]] = {}
    for m in matches:
        by_account.setdefault(m.account_id, []).append(m)

    clusters = []
    for account_id, account_matches in by_account.items():
        account_matches = sorted(account_matches, key=lambda m: m.window_start)
        cluster = [account_matches[0]]
        cluster_end = account_matches[0].window_end
        for m in account_matches[1:]:
            if m.window_start <= cluster_end:
                cluster.append(m)
                cluster_end = max(cluster_end, m.window_end)
            else:
                clusters.append((account_id, cluster))
                cluster = [m]
                cluster_end = m.window_end
        clusters.append((account_id, cluster))
    return clusters


def build_alerts(
    clusters: list[tuple[str, list[RuleMatch]]], txns: pd.DataFrame, generated_at: datetime
) -> list[dict]:
    amount_by_txn = txns.set_index("txn_id")["amount_paid"]

    alerts = []
    for account_id, cluster in clusters:
        rule_triggered = ",".join(sorted({m.rule_name for m in cluster}))
        severity = max(m.severity for m in cluster)
        txn_ids = sorted({txn_id for m in cluster for txn_id in m.txn_ids})
        window_start = min(m.window_start for m in cluster)
        exposure_amount = float(amount_by_txn.loc[txn_ids].sum())

        alerts.append(
            {
                "alert_id": make_alert_id(account_id, rule_triggered, window_start),
                "account_id": account_id,
                "rule_triggered": rule_triggered,
                "severity": severity,
                "txn_ids": txn_ids,
                "exposure_amount": exposure_amount,
                "generated_at": generated_at.isoformat(),
            }
        )
    return alerts


def print_report(alerts: list[dict], all_matches: list[RuleMatch], txns: pd.DataFrame) -> None:
    print(f"Total alerts: {len(alerts)}")

    print("\nMatches per rule (before merging):")
    per_rule = {}
    for m in all_matches:
        per_rule[m.rule_name] = per_rule.get(m.rule_name, 0) + 1
    for rule_name, count in sorted(per_rule.items()):
        print(f"  {rule_name}: {count}")

    laundering_ids = set(txns.loc[txns["is_laundering"] == 1, "txn_id"])
    true_positive_alerts = [a for a in alerts if laundering_ids & set(a["txn_ids"])]
    precision = len(true_positive_alerts) / len(alerts) if alerts else 0.0
    print(f"\nPrecision (>=1 matched txn is laundering): {precision:.1%} "
          f"({len(true_positive_alerts)}/{len(alerts)})")

    covered_laundering_ids = laundering_ids & {tid for a in alerts for tid in a["txn_ids"]}
    print(
        f"Laundering transactions covered by >=1 alert: "
        f"{len(covered_laundering_ids)}/{len(laundering_ids)} "
        f"({len(covered_laundering_ids) / len(laundering_ids):.1%})"
    )

    per_account = {}
    for a in alerts:
        per_account[a["account_id"]] = per_account.get(a["account_id"], 0) + 1
    top5 = sorted(per_account.items(), key=lambda kv: -kv[1])[:5]
    print("\nTop 5 accounts by alert count:")
    for account_id, count in top5:
        print(f"  {account_id}: {count}")


def main():
    txns = load_transactions(INPUT_PATH)
    generated_at = datetime.now(timezone.utc)

    all_matches = []
    for rule in RULES:
        all_matches.extend(rule(txns))

    clusters = merge_matches(all_matches)
    alerts = build_alerts(clusters, txns, generated_at)

    with open(OUTPUT_PATH, "w") as f:
        json.dump(alerts, f, indent=2)

    print_report(alerts, all_matches, txns)


if __name__ == "__main__":
    main()

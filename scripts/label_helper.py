"""Interactive tool for manually labeling a stratified sample of alerts into
evals/golden_set.json — the human-labeled ground truth used later to measure
disposition accuracy (especially false-close rate) against L1's raw alerts.

Stratified, not random: the laundering base rate is ~0.1%, so a uniform
random sample of 60 alerts would contain almost no true escalates and any
false-close-rate computed from it would be meaningless. Instead: take every
alert with at least one laundering transaction in its evidence, then fill up
to 60 with a random (seeded) sample of the clean alerts.

Resumable: the selected 60 alerts and their order are fixed once (in the
output file's header) and reused on every run, so stopping partway and
re-running later continues with the exact same set in the exact same order,
skipping whatever's already labeled.
"""

import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.l0_ingest import load_transactions

ALERTS_PATH = "data/alerts.json"
TXNS_PATH = "data/sample.csv"
ACCOUNTS_PATH = "data/accounts.json"
OUTPUT_PATH = "evals/golden_set.json"

SAMPLE_SIZE = 60
RANDOM_SEED = 42
MAX_TXNS_DISPLAY = 20

DISPLAY_COLUMNS = [
    "txn_id",
    "timestamp",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_paid",
    "payment_currency",
    "amount_received",
    "receiving_currency",
    "payment_format",
]

DISPOSITIONS = {"e": "escalate", "c": "close"}
DIFFICULTIES = {"easy", "hard", "ambiguous"}


def load_data():
    with open(ALERTS_PATH) as f:
        alerts = json.load(f)
    txns = load_transactions(TXNS_PATH)
    with open(ACCOUNTS_PATH) as f:
        accounts = json.load(f)
    return alerts, txns, accounts


def stratified_sample(alerts: list[dict], txns) -> tuple[list[str], int, int]:
    """Returns (shuffled alert_ids, laundering-alert count, clean-alert count)."""
    laundering_txn_ids = set(txns.loc[txns["is_laundering"] == 1, "txn_id"])

    laundering_alerts = [a for a in alerts if laundering_txn_ids & set(a["txn_ids"])]
    clean_alerts = [a for a in alerts if not (laundering_txn_ids & set(a["txn_ids"]))]

    # Sort before sampling: alerts.json's own ordering shouldn't matter to
    # the result, only the seed should — same discipline as sample_data.py.
    clean_alerts = sorted(clean_alerts, key=lambda a: a["alert_id"])

    fill_count = min(max(0, SAMPLE_SIZE - len(laundering_alerts)), len(clean_alerts))
    rng = random.Random(RANDOM_SEED)
    filled = rng.sample(clean_alerts, fill_count)

    selected = laundering_alerts + filled
    rng.shuffle(selected)  # so label order can't be inferred from position
    return [a["alert_id"] for a in selected], len(laundering_alerts), len(filled)


def load_or_create_session(alerts: list[dict], txns) -> dict:
    if Path(OUTPUT_PATH).exists():
        with open(OUTPUT_PATH) as f:
            return json.load(f)

    alert_order, n_laundering, n_clean = stratified_sample(alerts, txns)
    session = {
        "header": {
            "total": len(alert_order),
            "laundering_alert_count": n_laundering,
            "clean_alert_count": n_clean,
            "seed": RANDOM_SEED,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "alert_order": alert_order,
        },
        "labels": [],
    }
    save_session(session)
    return session


def save_session(session: dict) -> None:
    with open(OUTPUT_PATH, "w") as f:
        json.dump(session, f, indent=2)


def show_alert(alert: dict, txns, accounts: dict) -> None:
    print("=" * 72)
    print(f"alert_id:       {alert['alert_id']}")
    print(f"account_id:     {alert['account_id']}")
    print(f"rule_triggered: {alert['rule_triggered']}")
    print(f"severity:       {alert['severity']:.2f}")
    print(f"exposure:       ${alert['exposure_amount']:,.2f}")

    print("\naccount profile:")
    profile = accounts.get(alert["account_id"])
    if profile is None:
        print("  (no profile found)")
    else:
        for key, value in profile.items():
            print(f"  {key}: {value}")

    matched = txns[txns["txn_id"].isin(alert["txn_ids"])].sort_values("timestamp")
    print(f"\nmatched transactions ({len(matched)} total):")
    shown = matched[DISPLAY_COLUMNS].head(MAX_TXNS_DISPLAY)
    print(shown.to_string(index=False))
    if len(matched) > MAX_TXNS_DISPLAY:
        print(f"  ... and {len(matched) - MAX_TXNS_DISPLAY} more, not shown")
    print("=" * 72)


def prompt_choice(prompt: str, valid: set[str]) -> str:
    while True:
        raw = input(prompt).strip().lower()
        if raw in valid:
            return raw
        print(f"  invalid input — expected one of: {', '.join(sorted(valid))}")


def prompt_reason() -> str:
    while True:
        raw = input("reason (one line): ").strip()
        if raw:
            return raw
        print("  reason can't be empty")


def label_alert(alert: dict) -> dict:
    disposition_code = prompt_choice("disposition (e/c): ", set(DISPOSITIONS))
    difficulty = prompt_choice("difficulty (easy/hard/ambiguous): ", DIFFICULTIES)
    reason = prompt_reason()
    return {
        "alert_id": alert["alert_id"],
        "account_id": alert["account_id"],
        "rule_triggered": alert["rule_triggered"],
        "disposition": DISPOSITIONS[disposition_code],
        "difficulty": difficulty,
        "reason": reason,
        "labeled_at": datetime.now(timezone.utc).isoformat(),
    }


def main():
    alerts, txns, accounts = load_data()
    alerts_by_id = {a["alert_id"]: a for a in alerts}

    session = load_or_create_session(alerts, txns)
    header = session["header"]
    labeled_ids = {label["alert_id"] for label in session["labels"]}

    print(
        f"Golden set: {header['total']} alerts "
        f"({header['laundering_alert_count']} laundering, "
        f"{header['clean_alert_count']} clean), seed={header['seed']}"
    )

    remaining = [aid for aid in header["alert_order"] if aid not in labeled_ids]
    if not remaining:
        print(f"All {header['total']} alerts are already labeled. Nothing to do.")
        return

    print(f"{len(labeled_ids)} already labeled, {len(remaining)} remaining.\n")

    try:
        for alert_id in remaining:
            alert = alerts_by_id.get(alert_id)
            if alert is None:
                print(f"skipping {alert_id}: no longer present in {ALERTS_PATH}")
                continue

            position = header["alert_order"].index(alert_id) + 1
            print(f"\n[{position}/{header['total']}]")
            show_alert(alert, txns, accounts)

            label = label_alert(alert)
            session["labels"].append(label)
            save_session(session)
            print(f"saved. {header['total'] - len(session['labels'])} remaining.")
    except (KeyboardInterrupt, EOFError):
        print(f"\n\nStopped. Progress saved — {len(session['labels'])}/{header['total']} labeled.")
        print("Re-run this script to resume.")


if __name__ == "__main__":
    main()

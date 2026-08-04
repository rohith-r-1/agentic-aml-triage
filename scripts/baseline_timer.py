"""Times how long a human takes to decide an alert's disposition, with and
without AI assistance — the baseline this project's whole premise (agentic
triage should be faster/better than unaided review) gets measured against.

--mode manual: same raw-data display as label_helper.py, nothing else.
--mode assisted: also shows the system's recommendation, reasoning, and
evidence, read from data/dispositions.json.

That file doesn't exist yet — it's L3's output (see DESIGN.md's Disposition
contract), and L3 hasn't been built. --mode assisted fails with a clear
message until then; --mode manual works today.

Same 10 alerts, same order, regardless of mode (seeded) — so a manual run
and an assisted run are timing the same task and can be fairly compared.
Reuses label_helper's display and prompt functions directly rather than
duplicating them, since the display is meant to be identical.
"""

import argparse
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.label_helper import (
    DIFFICULTIES,
    DISPOSITIONS,
    load_data,
    prompt_choice,
    prompt_reason,
    show_alert,
)

DISPOSITIONS_PATH = "data/dispositions.json"
OUTPUT_PATH = "evals/baseline_timing.json"

SAMPLE_SIZE = 10
RANDOM_SEED = 42

MODES = ("manual", "assisted")


def load_dispositions() -> dict | None:
    if not Path(DISPOSITIONS_PATH).exists():
        return None
    with open(DISPOSITIONS_PATH) as f:
        return json.load(f)


def select_alerts(alerts: list[dict]) -> list[str]:
    ordered = sorted(alerts, key=lambda a: a["alert_id"])
    rng = random.Random(RANDOM_SEED)
    selected = rng.sample(ordered, min(SAMPLE_SIZE, len(ordered)))
    return [a["alert_id"] for a in selected]


def load_or_create_session(alerts: list[dict]) -> dict:
    if Path(OUTPUT_PATH).exists():
        with open(OUTPUT_PATH) as f:
            return json.load(f)

    session = {
        "seed": RANDOM_SEED,
        "alert_order": select_alerts(alerts),
        "manual": {"results": [], "mean_seconds": None},
        "assisted": {"results": [], "mean_seconds": None},
    }
    save_session(session)
    return session


def save_session(session: dict) -> None:
    with open(OUTPUT_PATH, "w") as f:
        json.dump(session, f, indent=2)


def show_recommendation(recommendation: dict) -> None:
    print("\nsystem recommendation:")
    print(f"  disposition:      {recommendation.get('disposition')}")
    print(f"  confidence:       {recommendation.get('confidence')}")
    print(f"  typology_matched: {recommendation.get('typology_matched')}")
    print(f"  reasoning:        {recommendation.get('reasoning')}")
    print(f"  evidence_txn_ids: {recommendation.get('evidence_txn_ids')}")
    print("=" * 72)


def time_decision(alert: dict) -> tuple[float, dict]:
    start = time.monotonic()
    disposition_code = prompt_choice("disposition (e/c): ", set(DISPOSITIONS))
    difficulty = prompt_choice("difficulty (easy/hard/ambiguous): ", DIFFICULTIES)
    reason = prompt_reason()
    elapsed = time.monotonic() - start

    result = {
        "alert_id": alert["alert_id"],
        "seconds": round(elapsed, 2),
        "disposition": DISPOSITIONS[disposition_code],
        "difficulty": difficulty,
        "reason": reason,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    return elapsed, result


def update_mean(mode_state: dict) -> None:
    results = mode_state["results"]
    mode_state["mean_seconds"] = (
        round(sum(r["seconds"] for r in results) / len(results), 2) if results else None
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES, default="manual")
    args = parser.parse_args()

    dispositions = None
    if args.mode == "assisted":
        dispositions = load_dispositions()
        if dispositions is None:
            print(
                f"--mode assisted needs {DISPOSITIONS_PATH}, which doesn't exist yet "
                f"(that's L3's output, and L3 hasn't been built). "
                f"Run with --mode manual for now."
            )
            sys.exit(1)

    alerts, txns, accounts = load_data()
    alerts_by_id = {a["alert_id"]: a for a in alerts}

    session = load_or_create_session(alerts)
    mode_state = session[args.mode]
    done_ids = {r["alert_id"] for r in mode_state["results"]}
    remaining = [aid for aid in session["alert_order"] if aid not in done_ids]

    print(
        f"Mode: {args.mode}. {len(done_ids)}/{len(session['alert_order'])} "
        f"already timed, {len(remaining)} remaining."
    )

    if not remaining:
        print(f"All alerts already timed for --mode {args.mode}.")
        print(f"Mean: {mode_state['mean_seconds']}s over {len(mode_state['results'])} alerts.")
        return

    print()
    try:
        for alert_id in remaining:
            alert = alerts_by_id.get(alert_id)
            if alert is None:
                print(f"skipping {alert_id}: no longer present in data/alerts.json")
                continue

            position = session["alert_order"].index(alert_id) + 1
            print(f"\n[{position}/{len(session['alert_order'])}]")
            show_alert(alert, txns, accounts)
            if args.mode == "assisted":
                recommendation = dispositions.get(alert_id)
                if recommendation is None:
                    print(f"\n(no recommendation found for {alert_id} in {DISPOSITIONS_PATH})")
                    print("=" * 72)
                else:
                    show_recommendation(recommendation)

            elapsed, result = time_decision(alert)
            mode_state["results"].append(result)
            update_mean(mode_state)
            save_session(session)
            print(f"  {elapsed:.1f}s. saved.")
    except (KeyboardInterrupt, EOFError):
        print(f"\n\nStopped. Progress saved — {len(mode_state['results'])}/{len(session['alert_order'])} timed.")
        print(f"Re-run with --mode {args.mode} to resume.")
        return

    print(f"\nDone. Mean: {mode_state['mean_seconds']}s over {len(mode_state['results'])} alerts.")


if __name__ == "__main__":
    main()

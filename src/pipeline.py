"""Orchestrates one alert through L2 (gather context) -> L3 (disposition)
-> L4 (route), and a CLI for running it on a single alert or a checkpointed
batch. Not a layer itself — just the wiring between the layers, each of
which stays independently testable and importable on its own.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.l2_context import gather_context
from src.l3_disposition import make_disposition
from src.l4_routing import route_alert
from src.llm import LLMClient, StructuredOutputError, _estimate_cost, _load_usage, _today_key
from src.models import Disposition, RoutedAlert

ALERTS_PATH = "data/alerts.json"
DISPOSITIONS_PATH = "data/dispositions.json"
TRIAGED_PATH = "data/triaged.json"


def _load_alerts() -> list[dict]:
    with open(ALERTS_PATH) as f:
        return json.load(f)


def _load_alert(alert_id: str) -> dict:
    alert = next((a for a in _load_alerts() if a["alert_id"] == alert_id), None)
    if alert is None:
        raise ValueError(f"unknown alert_id: {alert_id!r}")
    return alert


def _current_usage() -> tuple[int, int]:
    """Today's cumulative (input_tokens, output_tokens) from src.llm's
    persisted usage log, used as a before/after snapshot to isolate one
    alert's exact token spend. Neither GatheredContext nor Disposition
    carries its own cost field (DESIGN.md fixes both contracts), so this
    log is the one place that has visibility into every call both layers
    made — reaching into src.llm's internals is deliberate, not an
    oversight, since adding a cost field to either contract wasn't asked
    for and isn't this file's call to make."""
    usage = _load_usage()
    entry = usage.get(_today_key(), {})
    return entry.get("input_tokens", 0), entry.get("output_tokens", 0)


def _record_disposition(alert_id: str, disposition: Disposition) -> None:
    """Persists to data/dispositions.json, which src/tools.py's
    get_prior_alerts reads in live mode — this is what makes that live
    read meaningful: later alerts in the same batch genuinely see earlier
    ones' real dispositions, not an empty file (see DESIGN.md's Known
    Limitations for the live-vs-frozen tradeoff this feeds into)."""
    path = Path(DISPOSITIONS_PATH)
    dispositions = {}
    if path.exists():
        with open(path) as f:
            dispositions = json.load(f)
    dispositions[alert_id] = disposition.model_dump(mode="json")
    with open(path, "w") as f:
        json.dump(dispositions, f, indent=2)


def triage_alert(
    alert_id: str, llm: LLMClient | None = None, frozen_dispositions_path: str | None = None
) -> RoutedAlert:
    """Runs one alert through L2 -> L3 -> L4, sharing one LLMClient across
    both LLM-calling layers and accumulating their combined cost and
    latency into the final RoutedAlert.

    A StructuredOutputError from L3 is caught explicitly here as a second,
    visible safety net at the orchestration layer — make_disposition()
    already degrades internally on any call failure and should never raise
    this, but a batch run must never depend on that holding forever to stay
    alive; if it ever does leak through, this still forces senior_review
    instead of killing the batch.

    frozen_dispositions_path: passed straight through to gather_context (see
    its own docstring, and src/tools.py's get_prior_alerts). None (the
    default) reads the live data/dispositions.json; evals/run_eval.py passes
    an immutable snapshot so eval results don't depend on batch order.
    """
    alert = _load_alert(alert_id)
    llm = llm or LLMClient()

    usage_before = _current_usage()
    start = time.monotonic()

    context = gather_context(alert, llm=llm, frozen_dispositions_path=frozen_dispositions_path)

    try:
        disposition = make_disposition(alert, context, llm=llm)
    except StructuredOutputError as exc:
        disposition = Disposition(
            disposition="escalate",
            confidence=0.0,
            typology_matched=None,
            reasoning=f"L3 structured output failure, forcing senior review: {exc}",
            evidence_txn_ids=[],
        )

    latency_ms = (time.monotonic() - start) * 1000
    usage_after = _current_usage()
    delta_input = usage_after[0] - usage_before[0]
    delta_output = usage_after[1] - usage_before[1]
    cost_usd = _estimate_cost(llm.model, delta_input, delta_output) or 0.0

    _record_disposition(alert_id, disposition)

    return route_alert(alert, disposition, context, cost_usd=cost_usd, latency_ms=latency_ms)


def _load_or_create_batch(n: int) -> dict:
    if Path(TRIAGED_PATH).exists():
        with open(TRIAGED_PATH) as f:
            checkpoint = json.load(f)
        if checkpoint["target_n"] != n:
            print(
                f"note: existing checkpoint at {TRIAGED_PATH} targets {checkpoint['target_n']} "
                f"alerts; continuing that batch and ignoring --batch {n}."
            )
        return checkpoint

    alerts = sorted(_load_alerts(), key=lambda a: a["alert_id"])[:n]
    checkpoint = {"target_n": n, "alert_order": [a["alert_id"] for a in alerts], "results": []}
    _save_batch(checkpoint)
    return checkpoint


def _save_batch(checkpoint: dict) -> None:
    with open(TRIAGED_PATH, "w") as f:
        json.dump(checkpoint, f, indent=2)


def run_batch(n: int) -> None:
    checkpoint = _load_or_create_batch(n)
    done_ids = {r["alert_id"] for r in checkpoint["results"]}
    remaining = [aid for aid in checkpoint["alert_order"] if aid not in done_ids]

    print(f"Batch of {len(checkpoint['alert_order'])}: {len(done_ids)} already done, {len(remaining)} remaining.")

    llm = LLMClient()  # one client, reused across the whole batch
    try:
        for alert_id in remaining:
            routed = triage_alert(alert_id, llm=llm)
            checkpoint["results"].append(routed.model_dump(mode="json"))
            _save_batch(checkpoint)
            print(f"[{len(checkpoint['results'])}/{len(checkpoint['alert_order'])}] {alert_id} -> {routed.route}")
    except KeyboardInterrupt:
        print(f"\nStopped. {len(checkpoint['results'])}/{len(checkpoint['alert_order'])} done — progress saved.")
        print(f"Re-run with --batch {n} to resume.")
        return

    print(f"\nBatch complete: {len(checkpoint['results'])} alerts triaged, written to {TRIAGED_PATH}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("alert_id", nargs="?", help="Triage a single alert.")
    parser.add_argument("--batch", type=int, metavar="N", help="Triage the first N alerts (checkpointed, resumable).")
    args = parser.parse_args()

    if args.batch is not None:
        run_batch(args.batch)
        return

    if not args.alert_id:
        parser.error("provide an alert_id or --batch N")

    routed = triage_alert(args.alert_id)
    print(routed.model_dump_json(indent=2))


if __name__ == "__main__":
    main()

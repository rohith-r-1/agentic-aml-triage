"""Runs the golden set (evals/golden_set.json) through
pipeline.triage_alert, writes evals/results.json (checkpointed, resumable)
and a markdown summary via evals/metrics.py.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.metrics import compute_metrics
from src.llm import LLMClient, _load_usage, _today_key
from src.pipeline import DISPOSITIONS_PATH, triage_alert

GOLDEN_SET_PATH = "evals/golden_set.json"
FROZEN_DISPOSITIONS_PATH = "evals/frozen_dispositions.json"
RESULTS_PATH = "evals/results.json"
RESULTS_MD_PATH = "evals/results.md"
TRAJECTORY_DIR = "logs/trajectories"


def _load_golden_alert_order() -> list[str]:
    with open(GOLDEN_SET_PATH) as f:
        return json.load(f)["header"]["alert_order"]


def _snapshot_frozen_dispositions() -> None:
    """Snapshots data/dispositions.json (or {} if it doesn't exist yet) to
    evals/frozen_dispositions.json ONCE per eval run — every alert then
    reads that same frozen file via frozen_dispositions_path, so
    get_prior_alerts' answer for alert 50 doesn't depend on whether alerts
    1-49 already ran in this batch. Skipped if the snapshot already exists,
    so resuming a checkpointed run doesn't re-freeze mid-way through (which
    would silently make later alerts see priors earlier ones in the SAME
    run had already produced — exactly the order-dependence this exists to
    prevent). See DESIGN.md's Known Limitations for the live-vs-frozen
    tradeoff."""
    if Path(FROZEN_DISPOSITIONS_PATH).exists():
        return
    live = {}
    if Path(DISPOSITIONS_PATH).exists():
        with open(DISPOSITIONS_PATH) as f:
            live = json.load(f)
    with open(FROZEN_DISPOSITIONS_PATH, "w") as f:
        json.dump(live, f, indent=2)


def _repair_count() -> int:
    return _load_usage().get(_today_key(), {}).get("repair_count", 0)


def _cumulative_tokens() -> int:
    entry = _load_usage().get(_today_key(), {})
    return entry.get("input_tokens", 0) + entry.get("output_tokens", 0)


def _load_trajectory(alert_id: str) -> dict | None:
    path = Path(TRAJECTORY_DIR) / f"{alert_id}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _load_disposition_record(alert_id: str) -> dict | None:
    if not Path(DISPOSITIONS_PATH).exists():
        return None
    with open(DISPOSITIONS_PATH) as f:
        return json.load(f).get(alert_id)


def _run_one(alert_id: str, llm: LLMClient) -> dict:
    """RoutedAlert alone doesn't carry enough for metrics.py (no
    iterations_used, tool call count, evidence_txn_ids, ...), and
    triage_alert()'s return contract isn't the place to add that (DESIGN.md
    fixes RoutedAlert's fields). Instead this reads the side-effect files
    triage_alert's own internals already write — logs/trajectories/{id}.json
    (from gather_context) and data/dispositions.json (from
    pipeline._record_disposition) — which is what lets triage_alert stay
    exactly as specified while still giving the eval everything it needs.
    """
    repair_before = _repair_count()
    try:
        routed = triage_alert(alert_id, llm=llm, frozen_dispositions_path=FROZEN_DISPOSITIONS_PATH)
        error = None
    except Exception as exc:
        routed = None
        error = f"{type(exc).__name__}: {exc}"

    repaired = (_repair_count() - repair_before) > 0
    trajectory = _load_trajectory(alert_id)
    disposition_record = _load_disposition_record(alert_id)

    return {
        "alert_id": alert_id,
        "provider": llm.provider,
        "model": llm.model,
        "error": error,
        "route": routed.route if routed else None,
        "disposition": routed.disposition if routed else None,
        "cost_usd": routed.cost_usd if routed else 0.0,
        "latency_ms": routed.latency_ms if routed else 0.0,
        "iterations_used": trajectory["iterations_used"] if trajectory else None,
        "context_incomplete": trajectory["context_incomplete"] if trajectory else None,
        "tool_call_count": len(trajectory["tool_calls"]) if trajectory else None,
        "confidence": disposition_record.get("confidence") if disposition_record else None,
        "evidence_txn_ids": disposition_record.get("evidence_txn_ids", []) if disposition_record else [],
        "structured_output_repaired": repaired,
    }


def _load_or_create_results() -> dict:
    if Path(RESULTS_PATH).exists():
        with open(RESULTS_PATH) as f:
            return json.load(f)
    return {"results": []}


def _save_results(data: dict) -> None:
    with open(RESULTS_PATH, "w") as f:
        json.dump(data, f, indent=2)


def _write_markdown_report(data: dict) -> None:
    metrics = compute_metrics(data["results"])
    lines = ["# Eval Results", "", f"n_results: {len(data['results'])}", "", "| Metric | Value |", "|---|---|"]
    for key, value in metrics.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                lines.append(f"| {key}.{sub_key} | {sub_value} |")
        else:
            lines.append(f"| {key} | {value} |")
    with open(RESULTS_MD_PATH, "w") as f:
        f.write("\n".join(lines) + "\n")


def run(limit: int | None, provider: str | None, model: str | None) -> None:
    _snapshot_frozen_dispositions()

    alert_order = _load_golden_alert_order()
    target = alert_order[:limit] if limit is not None else alert_order

    data = _load_or_create_results()
    done_ids = {r["alert_id"] for r in data["results"]}
    remaining = [aid for aid in target if aid not in done_ids]

    print(f"Eval: {len(target)} alerts targeted, {len(done_ids & set(target))} already done, {len(remaining)} remaining.")

    llm = LLMClient(provider=provider, model=model)
    print(f"provider={llm.provider} model={llm.model}")

    try:
        for alert_id in remaining:
            result = _run_one(alert_id, llm)
            data["results"].append(result)
            _save_results(data)
            status = result["error"] or f"{result['route']} ({result['disposition']})"
            print(
                f"[{len(data['results'])}/{len(target)}] {alert_id} -> {status} | "
                f"cumulative tokens today: {_cumulative_tokens()}"
            )
    except KeyboardInterrupt:
        print(f"\nStopped. {len(data['results'])}/{len(target)} done — progress saved to {RESULTS_PATH}.")
        print("Re-run the same command to resume.")
        return

    _write_markdown_report(data)
    print(f"\nDone. {RESULTS_PATH} and {RESULTS_MD_PATH} written.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Only run the first N golden-set alerts.")
    parser.add_argument("--provider", type=str, default=None, help="Overrides config.py's default provider.")
    parser.add_argument("--model", type=str, default=None, help="Overrides config.py's default model.")
    args = parser.parse_args()
    run(args.limit, args.provider, args.model)


if __name__ == "__main__":
    main()

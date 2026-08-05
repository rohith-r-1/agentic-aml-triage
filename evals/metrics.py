"""Computes eval metrics from evals/golden_set.json (human ground truth)
and evals/results.json (pipeline output, from evals/run_eval.py).

DESIGN.md's error asymmetry: false_close_rate and false_escalate_rate are
reported as separate metrics, never blended into one accuracy number — a
missed SAR and a wasted analyst hour are not the same kind of mistake, and
a single number would hide which one a given run is actually making.
"""

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

GOLDEN_SET_PATH = "evals/golden_set.json"
RESULTS_PATH = "evals/results.json"
ALERTS_PATH = "data/alerts.json"
HALLUCINATION_LOG_PATH = "logs/hallucinated_evidence.json"


def _load_golden_labels(path: str = GOLDEN_SET_PATH) -> dict[str, dict]:
    with open(path) as f:
        golden = json.load(f)
    return {label["alert_id"]: label for label in golden["labels"]}


def _load_results(path: str = RESULTS_PATH) -> list[dict]:
    with open(path) as f:
        return json.load(f)["results"]


def _load_alerts(path: str = ALERTS_PATH) -> dict[str, dict]:
    with open(path) as f:
        alerts = json.load(f)
    return {a["alert_id"]: a for a in alerts}


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100)
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def _rate(numerator: list, denominator: list) -> float | None:
    return len(numerator) / len(denominator) if denominator else None


def _load_hallucination_events(path: str = HALLUCINATION_LOG_PATH) -> list[dict]:
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return []


def _count_hallucinations(alert_ids: set[str], events: list[dict]) -> int:
    return sum(1 for e in events if e["alert_id"] in alert_ids)


def compute_metrics(
    results: list[dict],
    golden_labels: dict[str, dict] | None = None,
    alerts: dict[str, dict] | None = None,
    hallucination_events: list[dict] | None = None,
) -> dict:
    """`results` is evals/results.json's "results" list. Metrics are
    computed only over results that (a) have a matching golden label and
    (b) didn't error out — n_errors and n_matched are reported alongside so
    a low sample size is visible rather than silently hidden in a rate."""
    golden_labels = _load_golden_labels() if golden_labels is None else golden_labels
    alerts = _load_alerts() if alerts is None else alerts
    hallucination_events = _load_hallucination_events() if hallucination_events is None else hallucination_events

    matched = [(r, golden_labels[r["alert_id"]]) for r in results if r["alert_id"] in golden_labels]
    errored = [r for r in results if r.get("error")]
    scored = [(r, label) for r, label in matched if not r.get("error") and r.get("disposition")]

    labelled_escalate = [(r, label) for r, label in scored if label["disposition"] == "escalate"]
    false_closes = [r for r, label in labelled_escalate if r["disposition"] == "close"]

    labelled_close = [(r, label) for r, label in scored if label["disposition"] == "close"]
    false_escalates = [r for r, label in labelled_close if r["disposition"] == "escalate"]

    correct = [r for r, label in scored if r["disposition"] == label["disposition"]]

    # An empty evidence_txn_ids trivially contains no invalid IDs, so pooling
    # it into evidence_validity's numerator/denominator would let a run of
    # all-empty citations read as 100% valid — vacuously true, not actually
    # informative. Reported separately as empty_evidence_rate instead;
    # evidence_validity is computed only over results that cited something.
    with_evidence = [r for r, _ in scored if r.get("evidence_txn_ids")]
    empty_evidence = [r for r, _ in scored if not r.get("evidence_txn_ids")]

    cited_total = 0
    cited_valid = 0
    for r in with_evidence:
        alert = alerts.get(r["alert_id"])
        if alert is None:
            continue
        valid_ids = set(alert["txn_ids"])
        cited = r.get("evidence_txn_ids") or []
        cited_total += len(cited)
        cited_valid += sum(1 for tid in cited if tid in valid_ids)

    with_ctx_flag = [r for r, _ in scored if r.get("context_incomplete") is not None]
    incomplete = [r for r in with_ctx_flag if r["context_incomplete"]]

    tool_counts = [r["tool_call_count"] for r, _ in scored if r.get("tool_call_count") is not None]
    iter_counts = [r["iterations_used"] for r, _ in scored if r.get("iterations_used") is not None]
    repaired = [r for r, _ in scored if r.get("structured_output_repaired")]

    costs = [r["cost_usd"] for r, _ in scored if r.get("cost_usd") is not None]
    latencies = [r["latency_ms"] for r, _ in scored if r.get("latency_ms") is not None]

    accuracy_by_difficulty = {}
    for difficulty in ("easy", "hard", "ambiguous"):
        subset = [(r, label) for r, label in scored if label.get("difficulty") == difficulty]
        subset_correct = [r for r, label in subset if r["disposition"] == label["disposition"]]
        accuracy_by_difficulty[difficulty] = _rate(subset_correct, subset)

    return {
        "n_results": len(results),
        "n_matched_to_golden_set": len(matched),
        "n_errors": len(errored),
        "n_scored": len(scored),
        "false_close_rate": _rate(false_closes, labelled_escalate),
        "false_escalate_rate": _rate(false_escalates, labelled_close),
        "disposition_accuracy": _rate(correct, scored),
        "empty_evidence_rate": _rate(empty_evidence, scored),
        "evidence_validity": cited_valid / cited_total if cited_total else None,
        "hallucinated_evidence_count": _count_hallucinations({r["alert_id"] for r, _ in matched}, hallucination_events),
        "context_incomplete_rate": _rate(incomplete, with_ctx_flag),
        "mean_tool_calls": statistics.mean(tool_counts) if tool_counts else None,
        "mean_iterations": statistics.mean(iter_counts) if iter_counts else None,
        "cap_out_count": len(incomplete),
        "structured_output_repair_rate": _rate(repaired, scored),
        "cost_per_alert": statistics.mean(costs) if costs else None,
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "accuracy_by_difficulty": accuracy_by_difficulty,
    }


def main():
    metrics = compute_metrics(_load_results())
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

# DESIGN.md — Agentic AML Alert Triage

## Purpose
Reduce analyst time spent dispositioning AML transaction-monitoring alerts, without
removing the analyst from the decision.

## Governing principle
The LLM handles judgment. Deterministic code handles control.
Control is never delegated to the thing being controlled.

Concretely: alert generation, routing, and evidence validation are ordinary testable
code. The LLM is used only where the task requires reading a situation — gathering
relevant context, and forming a recommendation with reasoning.

## Dataset
IBM Transactions for Anti-Money Laundering (HI-Small), sampled to ~50K transactions
across ~2,000 accounts. Sampled BY ACCOUNT so counterparty histories stay intact.
`Is_Laundering` is used as ground truth for evaluation only — never as a model input.

---

## Architecture

| Layer | What | Type | Why this type |
|---|---|---|---|
| L0 | Ingest transactions, build account profiles | Deterministic | Parsing and aggregation. No judgment involved. |
| L1 | Typology rules generate alerts (structuring, rapid in-out, round amounts, fan-out, cross-currency layering, velocity spike) | Deterministic | Rules are enumerable and auditable. Regulators require explainable detection logic. Zero token cost. |
| L2 | Gather context: counterparty history, prior alerts, 90-day pattern, peer comparison | **Agent loop** | **The only layer where step count is unknown in advance.** A broad-scope account needs deeper investigation than a narrow one. Depth must vary with what is found. |
| L3 | Disposition recommendation | Single LLM call | Judgment task, but the inputs are fixed once L2 completes. A chain here would multiply error for no gain. |
| L4 | Route on confidence AND exposure amount | Deterministic | A routing policy is a business rule. It must be inspectable, testable, and identical every run. |
| L5 | Draft SAR narrative for escalated cases | Single LLM call | Language generation from fixed evidence. Always human-reviewed before filing. |

L5 is the designed shape of that layer; it was not built for this ship. See
**Not built**, below.

### Why this is a workflow, not an agent
Every layer except L2 has steps that can be enumerated before execution. Enumerable
steps are a workflow. Wrapping the whole pipeline in an agent loop would add
non-determinism and cost with no capability gain.

L2 is genuinely agentic: the model decides which tools to call, in what order, and
when it has enough. That decision cannot be enumerated in advance.

---

## Data contracts

```
Transaction      timestamp, from_bank, from_account, to_bank, to_account,
                 amount_paid, payment_currency, amount_received,
                 receiving_currency, payment_format, txn_id

AccountProfile   account_id, bank, total_sent, total_received, txn_count,
                 unique_counterparties, avg_txn_amount, currencies_used,
                 payment_formats, first_seen, last_seen

Alert            alert_id, account_id, rule_triggered, severity (0-1),
                 txn_ids[], exposure_amount, generated_at

GatheredContext  alert_id, messages[], tool_calls_made[], iterations_used,
                 context_incomplete (bool), input_tokens, output_tokens

Disposition      disposition ("escalate"|"close"), confidence (0-1),
                 typology_matched (str|None), reasoning (str),
                 evidence_txn_ids[]

RoutedAlert      alert_id, disposition, route, route_reason, narrative (str|None),
                 cost_usd, latency_ms
```

**Layer boundaries:** L0 → `list[Transaction]`, `dict[str, AccountProfile]`.
L1 → `list[Alert]`. L2 → `GatheredContext`. L3 → `Disposition`. L4 → `RoutedAlert`.
L5 mutates `RoutedAlert.narrative` only.

---

## Tools available to L2

| Tool | Returns | When it applies |
|---|---|---|
| `get_counterparty_history(account_id, counterparty_id)` | aggregate stats on the pair | the alert implicates a specific counterparty |
| `get_prior_alerts(account_id)` | previous alerts and their dispositions | repeat-alerting changes the prior |
| `get_transaction_pattern(account_id, days=90)` | windowed aggregates | the alert claims a behavioural change |
| `get_peer_comparison(account_id)` | percentile vs similar-volume accounts | deciding whether activity is unusual *for this account* |

**Every tool returns 8–12 aggregate fields. Never raw transaction rows.** Raw rows
would exhaust the daily token budget within a handful of alerts.

---

## Routing policy (L4)

```
close AND confidence >= 0.85 AND exposure <  50,000   -> auto_close_queue
exposure >= 500,000 OR confidence < 0.60              -> senior_review
context_incomplete == True                            -> senior_review
otherwise                                             -> analyst_review
```

Routing considers **exposure as well as confidence**. A wrong close on a
₹5,000,000 alert and a wrong close on a ₹20,000 alert are not the same event, so
confidence alone is the wrong gate.

**No disposition is recorded without a human click.** Auto-close queues batch for
approval; they do not self-approve.

---

## Error asymmetry

| Error | Consequence | Tolerance |
|---|---|---|
| **False close** — laundering closed as benign | Missed SAR, regulatory penalty, reputational damage | Very low |
| **False escalate** — benign alert escalated | Wasted analyst hours | Higher |

These are reported as separate metrics. A single accuracy number would hide the
tradeoff that matters.

---

## Reliability

End-to-end reliability is the product of per-step reliability. With ~94% per step
across ~4 judgment-bearing steps, end-to-end lands near 78%.

This is why the human gate exists, and why it sits after L4 rather than at the end
of a longer chain: **the placement is arithmetic, not compliance theatre.**

Bounded execution: `MAX_AGENT_ITERATIONS = 3` (lowered from 5 for token budget,
not because 5 was wrong — observed investigations settle in 2 rounds). Hitting
the cap sets `context_incomplete = True`, which forces senior review. Unbounded
loops are a failure mode, not an optimisation.

---

## Configuration

All in `src/config.py`. Nothing hardcoded elsewhere.

```
CONFIDENCE_CLOSE      = 0.85
MIN_CONFIDENCE        = 0.60
LOW_EXPOSURE          = 50_000
HIGH_EXPOSURE         = 500_000
MAX_AGENT_ITERATIONS  = 3
LLM_PROVIDER          = from .env
LLM_MODEL             = from .env
PRICING               = per-model published per-token rates
```

Thresholds are operating defaults set from the error asymmetry above, not calibrated
against outcome data. Stated as such.

---

## Constraints (non-negotiable)

- No LangChain, CrewAI, or any agent framework. The L2 loop is hand-written.
- No multi-agent orchestration. One loop, one disposition call.
- Every LLM call goes through `src/llm.py`. No provider SDK called directly elsewhere.
- All thresholds live in `src/config.py`.
- `evidence_txn_ids` is validated in code against the gathered context. A cited ID
  that does not exist is rejected — enforced by the validator, not by the prompt.
- Tool results are summaries. Never raw rows.
- Build one file at a time. Verify before proceeding.

## Non-goals

- Not a production AML system. No sanctions screening, no KYC, no case management.
- Does not claim to detect laundering better than a bank's system. It triages the
  alerts an existing rules engine already produces.
- Not tuned for accuracy on the benchmark. L1's poor precision is the problem being
  addressed, not a defect to tune away.

## Not built

Scope cuts made to ship, not gaps discovered too late — the pipeline (L0-L4) runs
end to end and is what's evaluated. Deferred:

- **`src/l5_narrative.py` (SAR narrative drafting).** L3's `reasoning` field already
  gives an analyst a starting point for an escalated case; narrative generation is
  pure language generation over evidence L3 already surfaced, not a new decision —
  the lowest-risk layer to leave for later.
- **`app/streamlit_app.py` (human-approval UI).** The CLI (`src/pipeline.py`,
  `evals/run_eval.py`) exercises the full pipeline and produces the same
  `RoutedAlert` records a UI would render. A UI is a rendering layer over data that
  already exists, not new pipeline capability.
- **`evals/model_comparison.py` (cross-provider comparison).** `evals/run_eval.py
  --provider/--model` already supports pointing the same golden set at a different
  backend by hand; this would only have automated diffing results that can already
  be produced one run at a time.

## Known Limitations

- **Counterparty-only accounts have truncated histories.** `scripts/sample_data.py`
  samples by seed account: it picks ~2,000-3,000 accounts and captures *their*
  transactions in full, but a counterparty of a seed account that wasn't itself
  selected only appears in `data/sample.csv` via the transactions it shares with
  seed accounts — any other activity of that counterparty is absent. `AccountProfile.is_seed_account` (set in `src/l0_ingest.py` from
  `data/seed_accounts.json`) marks which is which.
- Tools and layers that reason about an account's *overall* behavior — `get_peer_comparison`,
  `get_transaction_pattern`, and any future percentile/baseline computation — must
  restrict their population to `is_seed_account == True`. Computing those over
  counterparty-only accounts would compare a seed account's full history against
  other accounts' partial ones, understating their true volume/degree.
- **Live vs. frozen prior-disposition context (a deliberate tradeoff, not a bug).**
  `get_prior_alerts` (`src/tools.py`) reads `data/dispositions.json` — L3's own
  output — to tell L2 how an account's earlier alerts were dispositioned. In
  production that file is live: L3 writes to it as the batch proceeds, so alert 50's
  investigation can see real dispositions from alerts 1-49. That's the more
  realistic behavior — a human analyst reviewing case 50 would know about case 12
  too. But it makes results **order-dependent**: re-running the same batch of
  alerts in a different sequence changes what prior-disposition context each alert
  sees, which is unacceptable for reproducible evaluation. `get_prior_alerts`
  therefore takes an optional `frozen_dispositions_path` (threaded through
  `src/l2_context.py`'s `gather_context`, never exposed to the model via
  `TOOL_SCHEMAS` — it's caller-side plumbing, not something the LLM chooses).
  `evals/run_eval.py` passes a path to an immutable snapshot (empty for the first
  alert in the run) so every alert sees identical prior state regardless of its
  position in the batch; production/live usage leaves it `None` and reads the live
  file fresh on every call. The two modes are intentionally different — freezing
  is correct for evaluation, wrong for production, and the parameter exists so
  neither has to compromise for the other.
- **`round_amounts` fires 0 times on this sample.** Real transaction amounts carry
  decimals (currency conversion, fees), so landing on an exact multiple of $10,000
  is vanishingly rare across ~50K transactions. The rule is retained as designed —
  round amounts are a real structuring typology — rather than removed or loosened
  to make L1's alert count look more populated. It is inert here, not broken.
- **`velocity_spike`'s "90-day baseline" is really a ~13-day baseline.**
  `data/sample.csv` spans only ~13 days total, so `long_window=90` never sees more
  history than the dataset actually has. The rule still detects something real —
  activity concentrating sharply within the available window — but that's
  short-window concentration, not the longitudinal deviation the 90-day framing
  implies.
- **Exposure on non-seed accounts is a lower bound, not a measurement.**
  `exposure_amount` is computed from `data/sample.csv`, which is truncated for
  counterparty-only accounts (see above). L4's routing thresholds are compared
  against that undercount for those alerts, so routing skews conservative (more
  likely to land in `senior_review` than the true exposure would strictly
  require) rather than wrong in the dangerous direction — but it is not measuring
  what it appears to measure.
- **Thresholds are operating defaults, not calibrated against outcome data.**
  `src/config.py`'s `THRESHOLDS` (L1 rule cutoffs) were set from typology
  definitions — what structuring, fan-out, etc. look like by definition — and
  `CONFIDENCE_CLOSE` / `MIN_CONFIDENCE` / `LOW_EXPOSURE` / `HIGH_EXPOSURE` (L3/L4)
  were set from the error-asymmetry reasoning above. Neither was tuned against
  labelled outcomes — `evals/golden_set.json` exists to measure against these
  defaults, not to have already been used to fit them.

---

## Repo layout

```
src/     config.py  models.py  llm.py  tools.py
         l0_ingest.py  l1_rules.py  l2_context.py
         l3_disposition.py  l4_routing.py  pipeline.py
evals/   golden_set.json  metrics.py  run_eval.py  results.json  results.md
         baseline_timing.json  frozen_dispositions.json
scripts/ sample_data.py  generate_alerts.py  label_helper.py  baseline_timer.py
logs/    trajectories/  (gitignored; regenerated by every run)
```

`app/` (Streamlit UI) and `src/l5_narrative.py` don't exist — see **Not built**,
above.

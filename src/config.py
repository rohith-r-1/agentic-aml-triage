"""All thresholds and magic numbers for this project live here. Nothing
hardcoded elsewhere — deterministic rule thresholds (src/l1_rules.py),
routing policy (L4), and LLM plumbing (src/llm.py) all read from this file.
"""

import os

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# --- L3 disposition / L4 routing thresholds (DESIGN.md's Routing policy) ---
CONFIDENCE_CLOSE = 0.85
MIN_CONFIDENCE = 0.60
LOW_EXPOSURE = 50_000
HIGH_EXPOSURE = 500_000

# --- L2 agent loop bound ---
# Lowered from 5 to 3 for token budget, not because 5 was wrong: observed
# investigations settle in 2 rounds, so 3 leaves one round of headroom
# without paying for iterations that were never actually being used.
MAX_AGENT_ITERATIONS = 3

# --- LLM provider/model. .get(), not [...]: config.py must stay importable
# even in contexts that never touch an LLM (e.g. importing src.models). ---
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "groq")
LLM_MODEL = os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")

# Groq free-tier daily token cap for llama-3.3-70b-versatile. Not a round
# placeholder — this is the actual limit that will be hit.
DAILY_TOKEN_BUDGET = 100_000
TOKEN_WARNING_FRACTION = 0.8

# --- src/llm.py retry/output mechanics ---
LLM_MAX_RETRY_ATTEMPTS = 5  # rate-limit retries before giving up
LLM_RETRY_BACKOFF_CAP_SECONDS = 30  # fallback backoff ceiling when a 429 has no Retry-After header
LLM_MAX_OUTPUT_TOKENS = 4096

# --- src/tools.py (L2 tool implementations) ---
# get_peer_comparison's "similar volume" peer band: accounts whose txn_count
# falls within [this account's txn_count / BAND, * BAND].
PEER_VOLUME_BAND = 2.0
# get_prior_alerts caps how many individual prior-alert summaries it lists,
# so an account with an unusually long alert history can't blow past the
# 8-12 aggregate-field budget on its own.
MAX_PRIOR_ALERTS_LISTED = 10

# Rates as published on 2026-08-04. NOT verified against the providers'
# current pricing pages by whoever wrote this — provider pricing changes
# without notice; verify before trusting these for real budget decisions.
PRICING = {
    "llama-3.3-70b-versatile": {"input_per_1m": 0.59, "output_per_1m": 0.79},
    "llama-3.1-8b-instant": {"input_per_1m": 0.05, "output_per_1m": 0.08},
    "gemini-2.0-flash": {"input_per_1m": 0.10, "output_per_1m": 0.40},
    "claude-haiku-4-5-20251001": {"input_per_1m": 0.80, "output_per_1m": 4.00},
    "claude-sonnet-5": {"input_per_1m": 3.00, "output_per_1m": 15.00},
}

# --- L1 rule thresholds, nested by rule_name. Moved from src/l1_rules.py so
# that file has nothing hardcoded either. ---
THRESHOLDS = {
    # Structuring: outgoing transactions clustered just under a $10,000
    # reporting threshold, repeated within a short window — the classic
    # smurfing pattern.
    "structuring": {
        "min_amount": 9_000,
        "max_amount": 9_999,
        "min_count": 3,
        "window": pd.Timedelta(days=7),
    },
    # Rapid passthrough: an account moves most of an incoming amount back
    # out almost immediately — money doesn't rest, it layers through.
    # min_amount excludes trivial incoming amounts (cents), which would
    # otherwise trivially clear an 80% bar against literally any later
    # transaction. Raised from 1,000 to 100,000 as a volume-only tuning
    # pass (see scripts/generate_alerts.py) — at 1,000 this rule alone
    # produced 562 raw matches, the largest single contributor to an alert
    # count far above the 150-300 target. Not a precision fix: still flags
    # every account whose passthrough ratio clears 80%, just at a higher
    # dollar floor.
    "rapid_passthrough": {
        "min_ratio": 0.8,
        "min_amount": 100_000,
        "window": pd.Timedelta(hours=48),
    },
    # Round amounts: outgoing transactions in suspiciously "clean"
    # denominations — real payments (invoices, payroll, purchases) rarely
    # land on an exact multiple; repeated round numbers suggest an
    # arbitrarily chosen amount.
    "round_amounts": {
        "multiple": 10_000,
        "min_count": 3,
        "window": pd.Timedelta(days=30),
    },
    # Fan-out: one account spraying money out to many distinct
    # counterparties in a short window — a common precursor to layering
    # (split now, converge or obscure later).
    "fan_out": {
        "min_counterparties": 10,
        "window": pd.Timedelta(days=7),
    },
    # Cross-currency layering: repeated currency conversion on either side
    # of an account's transactions (unlike the rules above, this isn't
    # restricted to outgoing — receiving a converted currency is just as
    # much evidence of layering as sending one).
    "cross_currency_layering": {
        "min_count": 3,
        "window": pd.Timedelta(hours=72),
    },
    # Velocity spike: an account suddenly transacting far more than its own
    # recent history — the account is its own baseline, not a peer group.
    # min_history guards against a new account's first burst of activity
    # looking like a spike against an almost-empty baseline. Raised from 20
    # to 80 as a volume-only tuning pass (see scripts/generate_alerts.py).
    # This isn't just a knob turn: data/sample.csv spans only ~13 days
    # total, so with a 90-day long_window, EVERY transaction's "90-day"
    # baseline is actually truncated to whatever short history exists so
    # far in the dataset — which deflates the baseline and made 1,850 of
    # ~9,800 accounts look like spikes at the original threshold. Requiring
    # more history before evaluating directly targets that mismatch (a
    # thinly-populated baseline is less trustworthy), rather than
    # tightening the 3x multiplier itself, which turned out to be a much
    # blunter lever: it barely moved the count across a wide range of
    # values, then cliffed to zero matches.
    "velocity_spike": {
        "short_window": pd.Timedelta(days=7),
        "long_window": pd.Timedelta(days=90),
        "multiplier": 3,
        "min_history": 80,
    },
}

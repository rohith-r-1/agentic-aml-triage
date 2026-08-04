"""Shared data contracts, per DESIGN.md's Data contracts section. Every
layer boundary in the pipeline (L0 -> L1 -> L2 -> L3 -> L4 -> L5) passes one
of these, not an ad hoc dict.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class AccountProfile(BaseModel):
    account_id: str
    bank: str
    total_sent: float
    total_received: float
    txn_count: int
    unique_counterparties: int
    avg_txn_amount: float
    currencies_used: list[str]
    payment_formats: list[str]
    first_seen: datetime
    last_seen: datetime
    # True if this account was one of the sampler's seed accounts (all of its
    # transactions were captured). False means it only appears here as a
    # counterparty of a seed account — its history in this file is truncated
    # to just those shared transactions, not its full activity. See
    # DESIGN.md > Known Limitations.
    is_seed_account: bool


class Alert(BaseModel):
    alert_id: str
    account_id: str
    rule_triggered: str
    severity: float = Field(ge=0, le=1)
    txn_ids: list[int]
    exposure_amount: float
    generated_at: datetime


class GatheredContext(BaseModel):
    alert_id: str
    messages: list[dict]
    tool_calls_made: list[dict]
    iterations_used: int
    context_incomplete: bool
    input_tokens: int
    output_tokens: int


class Disposition(BaseModel):
    disposition: Literal["escalate", "close"]
    confidence: float = Field(ge=0, le=1)
    typology_matched: str | None
    reasoning: str
    evidence_txn_ids: list[int]


class RoutedAlert(BaseModel):
    alert_id: str
    disposition: Literal["escalate", "close"]
    route: Literal["auto_close_queue", "senior_review", "analyst_review"]
    route_reason: str
    narrative: str | None
    cost_usd: float
    latency_ms: float

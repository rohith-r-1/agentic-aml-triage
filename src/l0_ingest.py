"""L0: ingest transactions, build account profiles.

Deterministic — no LLM calls. Loads data/sample.csv, normalizes it into a
typed DataFrame, and aggregates one AccountProfile per account, written to
data/accounts.json.
"""

import json
from datetime import datetime

import pandas as pd
from pydantic import BaseModel

INPUT_PATH = "data/sample.csv"
SEED_ACCOUNTS_PATH = "data/seed_accounts.json"
OUTPUT_PATH = "data/accounts.json"

# Positional rename: the source header has two columns both literally named
# "Account" (from/to), so generic snake-casing can't disambiguate them —
# pandas would auto-suffix the second as "Account.1".
RAW_COLUMNS = [
    "Timestamp",
    "From Bank",
    "Account",
    "To Bank",
    "Account.1",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
]
SNAKE_COLUMNS = [
    "timestamp",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
    "is_laundering",
]
RENAME_MAP = dict(zip(RAW_COLUMNS, SNAKE_COLUMNS))

# Bank and account are identifiers, not quantities — read as str so leading
# zeros (e.g. "010") survive.
ID_COLUMNS = {"From Bank": str, "To Bank": str, "Account": str, "Account.1": str}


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


def load_transactions(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=ID_COLUMNS)
    df = df.rename(columns=RENAME_MAP)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y/%m/%d %H:%M")
    df.index.name = "txn_id"
    df = df.reset_index()
    return df


def load_seed_accounts(path: str) -> set[str]:
    with open(path) as f:
        return set(json.load(f))


def build_account_profiles(df: pd.DataFrame, seed_accounts: set[str]) -> dict[str, AccountProfile]:
    from_side = df[
        ["txn_id", "timestamp", "from_account", "from_bank", "to_account",
         "amount_paid", "payment_currency", "payment_format"]
    ].rename(columns={
        "from_account": "account",
        "from_bank": "bank",
        "to_account": "counterparty",
        "amount_paid": "amount",
        "payment_currency": "currency",
    })
    to_side = df[
        ["txn_id", "timestamp", "to_account", "to_bank", "from_account",
         "amount_received", "receiving_currency", "payment_format"]
    ].rename(columns={
        "to_account": "account",
        "to_bank": "bank",
        "from_account": "counterparty",
        "amount_received": "amount",
        "receiving_currency": "currency",
    })

    # One row per (account, transaction) — collapses self-transactions
    # (same account on both sides, common via the Reinvestment format) down
    # to a single touch instead of two.
    touches = pd.concat([from_side, to_side], ignore_index=True)
    touches = touches.drop_duplicates(subset=["txn_id", "account"])

    grouped = touches.groupby("account")
    txn_count = grouped.size().rename("txn_count")
    bank = grouped["bank"].first().rename("bank")
    currencies_used = grouped["currency"].apply(lambda s: sorted(s.unique())).rename("currencies_used")
    payment_formats = grouped["payment_format"].apply(lambda s: sorted(s.unique())).rename("payment_formats")
    first_seen = grouped["timestamp"].min().rename("first_seen")
    last_seen = grouped["timestamp"].max().rename("last_seen")
    avg_txn_amount = grouped["amount"].mean().rename("avg_txn_amount")

    counterparties = touches[touches["account"] != touches["counterparty"]]
    unique_counterparties = (
        counterparties.groupby("account")["counterparty"].nunique().rename("unique_counterparties")
    )

    total_sent = df.groupby("from_account")["amount_paid"].sum().rename("total_sent")
    total_received = df.groupby("to_account")["amount_received"].sum().rename("total_received")

    profiles_df = pd.concat(
        [txn_count, bank, currencies_used, payment_formats, first_seen, last_seen,
         avg_txn_amount, unique_counterparties, total_sent, total_received],
        axis=1,
    )
    profiles_df["unique_counterparties"] = profiles_df["unique_counterparties"].fillna(0).astype(int)
    profiles_df["total_sent"] = profiles_df["total_sent"].fillna(0.0)
    profiles_df["total_received"] = profiles_df["total_received"].fillna(0.0)

    profiles = {}
    for account_id, row in profiles_df.iterrows():
        profiles[account_id] = AccountProfile(
            account_id=account_id,
            bank=row["bank"],
            total_sent=row["total_sent"],
            total_received=row["total_received"],
            txn_count=row["txn_count"],
            unique_counterparties=row["unique_counterparties"],
            avg_txn_amount=row["avg_txn_amount"],
            currencies_used=row["currencies_used"],
            payment_formats=row["payment_formats"],
            first_seen=row["first_seen"],
            last_seen=row["last_seen"],
            is_seed_account=account_id in seed_accounts,
        )
    return profiles


def write_account_profiles(profiles: dict[str, AccountProfile], path: str) -> None:
    payload = {account_id: p.model_dump(mode="json") for account_id, p in profiles.items()}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def main():
    df = load_transactions(INPUT_PATH)
    seed_accounts = load_seed_accounts(SEED_ACCOUNTS_PATH)
    profiles = build_account_profiles(df, seed_accounts)
    write_account_profiles(profiles, OUTPUT_PATH)

    seed_count = sum(p.is_seed_account for p in profiles.values())
    print(
        f"Wrote {len(profiles):,} account profiles to {OUTPUT_PATH} "
        f"({seed_count:,} seed, {len(profiles) - seed_count:,} counterparty-only)"
    )
    print("Sample profiles:")
    for account_id in list(profiles)[:5]:
        print(profiles[account_id].model_dump_json(indent=2))


if __name__ == "__main__":
    main()

"""Sample the raw IBM AML transaction CSV down to a manageable subset.

Samples BY ACCOUNT, not by row: picks a set of accounts and takes every
transaction touching them, so counterparty histories in the sample stay
complete. Reads the source file in chunks so the full ~5M rows are never
held in memory at once.
"""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter

import pandas as pd

INPUT_PATH = "data/raw/HI-Small_Trans.csv"
OUTPUT_PATH = "data/sample.csv"
HASH_PATH = "data/sample.sha256"
SEED_ACCOUNTS_PATH = "data/seed_accounts.json"

CHUNK_SIZE = 300_000
SAMPLE_SIZE = 50_000
N_ACCOUNTS = 2_000
MAX_ACCOUNT_DEGREE = 300  # exclude hub accounts that would dominate the budget
RANDOM_SEED = 42

COLUMNS = [
    "Timestamp",
    "From Bank",
    "From Account",
    "To Bank",
    "To Account",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
]


def read_original_header(path):
    with open(path) as f:
        return f.readline().rstrip("\n")


def build_account_stats(path):
    """Pass 1: stream the file, tally per-account transaction and dirty counts."""
    degree = Counter()
    dirty_degree = Counter()
    total_rows = 0
    total_dirty_rows = 0

    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE, names=COLUMNS, header=0):
        total_rows += len(chunk)
        total_dirty_rows += int(chunk["Is Laundering"].sum())

        for from_acct, to_acct, is_dirty in zip(
            chunk["From Account"], chunk["To Account"], chunk["Is Laundering"]
        ):
            touched = {from_acct, to_acct}
            for acct in touched:
                degree[acct] += 1
                if is_dirty:
                    dirty_degree[acct] += 1

    return degree, dirty_degree, total_rows, total_dirty_rows


def select_accounts(degree, dirty_degree, laundering_rate, rng):
    """Pick ~N_ACCOUNTS accounts, stratified so the rare dirty accounts are
    deliberately represented rather than left to chance."""
    eligible = {acct: d for acct, d in degree.items() if d <= MAX_ACCOUNT_DEGREE}

    # degree/eligible are built from Counter insertion order, which traces back
    # to a per-row `{from_acct, to_acct}` set — Python set iteration order
    # depends on the per-process hash seed, so it's not reproducible across
    # runs. Sort here so the seeded shuffle below starts from a canonical,
    # content-only order instead of that hash-seed-dependent one.
    dirty_accounts = sorted(a for a in eligible if dirty_degree.get(a, 0) > 0)
    clean_accounts = sorted(a for a in eligible if dirty_degree.get(a, 0) == 0)
    rng.shuffle(dirty_accounts)
    rng.shuffle(clean_accounts)

    target_dirty_rows = round(SAMPLE_SIZE * laundering_rate)

    selected = []
    dirty_row_estimate = 0
    for acct in dirty_accounts:
        if dirty_row_estimate >= target_dirty_rows or len(selected) >= N_ACCOUNTS:
            break
        selected.append(acct)
        dirty_row_estimate += dirty_degree[acct]

    # Real account degree is right-skewed (median far below the mean), so a
    # strict N_ACCOUNTS cap can leave the transaction budget well short.
    # Transaction count is the primary target here; N_ACCOUNTS is a guide,
    # with a generous ceiling only as a backstop against runaway low-degree
    # picks.
    max_accounts = N_ACCOUNTS * 3
    txn_estimate = sum(degree[a] for a in selected)
    for acct in clean_accounts:
        if txn_estimate >= SAMPLE_SIZE or len(selected) >= max_accounts:
            break
        selected.append(acct)
        txn_estimate += degree[acct]

    return set(selected)


def write_sample(path, selected_accounts, header):
    with open(OUTPUT_PATH, "w") as out:
        out.write(header + "\n")

    total_written = 0
    dirty_written = 0
    for chunk in pd.read_csv(path, chunksize=CHUNK_SIZE, names=COLUMNS, header=0):
        mask = chunk["From Account"].isin(selected_accounts) | chunk[
            "To Account"
        ].isin(selected_accounts)
        matched = chunk[mask]
        if matched.empty:
            continue
        matched.to_csv(OUTPUT_PATH, mode="a", header=False, index=False)
        total_written += len(matched)
        dirty_written += int(matched["Is Laundering"].sum())

    return total_written, dirty_written


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_hash(path, hash_path):
    digest = sha256_of(path)
    with open(hash_path, "w") as f:
        f.write(f"{digest}  {path}\n")
    return digest


def verify(path, hash_path):
    with open(hash_path) as f:
        stored = f.read().split()[0]
    actual = sha256_of(path)
    print(f"stored:  {stored}")
    print(f"actual:  {actual}")
    if actual == stored:
        print("MATCH")
        return True
    print("MISMATCH")
    return False


def generate():
    rng = random.Random(RANDOM_SEED)

    print(f"Pass 1: scanning {INPUT_PATH} for per-account stats...")
    degree, dirty_degree, total_rows, total_dirty_rows = build_account_stats(INPUT_PATH)
    laundering_rate = total_dirty_rows / total_rows
    print(
        f"  {total_rows:,} rows, {len(degree):,} unique accounts, "
        f"{total_dirty_rows:,} laundering rows ({laundering_rate:.4%})"
    )

    selected_accounts = select_accounts(degree, dirty_degree, laundering_rate, rng)
    print(f"Selected {len(selected_accounts):,} accounts")

    with open(SEED_ACCOUNTS_PATH, "w") as f:
        json.dump(sorted(selected_accounts), f, indent=2)

    header = read_original_header(INPUT_PATH)
    print(f"Pass 2: writing matching transactions to {OUTPUT_PATH}...")
    total_written, dirty_written = write_sample(INPUT_PATH, selected_accounts, header)

    sample_rate = dirty_written / total_written if total_written else 0.0
    print(
        f"Wrote {total_written:,} transactions, {dirty_written:,} laundering "
        f"({sample_rate:.4%}, source rate {laundering_rate:.4%})"
    )

    digest = write_hash(OUTPUT_PATH, HASH_PATH)
    print(f"SHA-256: {digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify",
        action="store_true",
        help=f"Verify {OUTPUT_PATH} against the stored hash in {HASH_PATH} and exit",
    )
    args = parser.parse_args()

    if args.verify:
        ok = verify(OUTPUT_PATH, HASH_PATH)
        sys.exit(0 if ok else 1)

    generate()


if __name__ == "__main__":
    main()

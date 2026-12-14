import argparse
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from .features import COUNTRIES, MERCHANTS, TYPES, Transaction


def generate(count=80_000, seed=42):
    rng = np.random.default_rng(seed)
    fraud = rng.random(count) < 0.008
    routine = rng.random(count)
    visible = fraud & (routine < 0.94)
    mimic = ~fraud & (routine < 0.003)
    suspicious = visible | mimic
    amount = rng.lognormal(np.where(suspicious, 8.8, 6.5), 1.0).clip(1, 9_000_000)
    device = rng.beta(np.where(suspicious, 6.0, 1.4), np.where(suspicious, 2.1, 6.0))
    ip = rng.beta(np.where(suspicious, 5.0, 1.3), np.where(suspicious, 2.2, 6.0))
    kind = rng.choice(TYPES, count, p=[0.73, 0.22, 0.05])
    kind[suspicious] = rng.choice(TYPES, suspicious.sum(), p=[0.32, 0.61, 0.07])
    merchant = rng.choice(MERCHANTS, count, p=[0.23, 0.30, 0.07, 0.18, 0.15, 0.07])
    country = rng.choice((*COUNTRIES[:-1], "DE"), count, p=[0.79, 0.08, 0.05, 0.03, 0.03, 0.02])
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    for i in range(count):
        yield Transaction(
            amount=round(float(amount[i]), 2), timestamp=start + timedelta(minutes=2 * i),
            transaction_type=kind[i], merchant_category=merchant[i], country=country[i],
            device_risk=float(device[i]), ip_risk=float(ip[i]),
        ), int(fraud[i])


def main():
    parser = argparse.ArgumentParser(description="Generate labeled synthetic transactions.")
    parser.add_argument("--output", type=Path, default=Path("data/transactions.csv"))
    parser.add_argument("--count", type=int, default=80_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=[*Transaction.model_fields, "is_fraud"])
        writer.writeheader()
        for row, label in generate(args.count, args.seed):
            writer.writerow({**row.model_dump(mode="json"), "is_fraud": label})
    print(args.output)


if __name__ == "__main__":
    main()

"""
Synthetic financial transaction dataset generator.

Generates a transaction dataset with an embedded graph structure:
- Customers, merchants and ATMs as entities
- A small number of "fraud rings" (clusters of accounts/merchants that
  transact heavily with each other) to give the GNN something structural
  to learn beyond raw transaction features.

Replace this script with a real dataset loader (e.g. IEEE-CIS, PaySim,
or your own transaction export) when you're ready to move past the
prototype stage. The rest of the pipeline (preprocessing, graph_builder,
model, train_gnn) only assumes the column schema defined below, so
swapping in real data does not require touching those files.

Usage:
    python data/generate_data.py --n_customers 2000 --n_merchants 300 --n_transactions 50000
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)

TRANSACTION_TYPES = ["purchase", "transfer", "withdrawal", "online_payment"]
LOCATIONS = ["Chennai", "Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Kolkata", "Pune", "Ahmedabad"]
DEVICES_PER_CUSTOMER = 2  # most customers use 1-2 devices


def generate(n_customers: int, n_merchants: int, n_transactions: int, fraud_ring_size: int, n_fraud_rings: int):
    customer_ids = [f"CUST_{i:06d}" for i in range(n_customers)]
    merchant_ids = [f"MERCH_{i:05d}" for i in range(n_merchants)]

    # Assign each customer 1-2 devices from a shared device pool (device
    # reuse across accounts is itself a common fraud signal)
    n_devices = int(n_customers * 0.7)
    device_pool = [f"DEV_{i:06d}" for i in range(n_devices)]
    customer_devices = {
        c: RNG.choice(device_pool, size=RNG.integers(1, DEVICES_PER_CUSTOMER + 1), replace=False).tolist()
        for c in customer_ids
    }

    # --- Build fraud rings: small tight clusters of customers + a couple
    # of shared merchants who transact frequently with each other and
    # share devices. This is what gives the graph exploitable structure.
    fraud_customers = set()
    fraud_merchants = set()
    ring_members = []
    for _ in range(n_fraud_rings):
        ring_customers = RNG.choice(customer_ids, size=fraud_ring_size, replace=False).tolist()
        ring_merchants = RNG.choice(merchant_ids, size=max(1, fraud_ring_size // 3), replace=False).tolist()
        fraud_customers.update(ring_customers)
        fraud_merchants.update(ring_merchants)
        ring_members.append((ring_customers, ring_merchants))
        # force shared device usage within the ring
        shared_device = RNG.choice(device_pool)
        for c in ring_customers:
            if RNG.random() < 0.6:
                customer_devices[c] = list(set(customer_devices[c] + [shared_device]))

    rows = []
    base_time = pd.Timestamp("2025-01-01")

    for i in range(n_transactions):
        # decide if this transaction touches a fraud ring
        is_ring_txn = RNG.random() < (n_fraud_rings * fraud_ring_size / n_customers) * 0.4

        if is_ring_txn and ring_members:
            ring_customers, ring_merchants = ring_members[RNG.integers(0, len(ring_members))]
            customer = RNG.choice(ring_customers)
            # rings transact with each other or with ring merchants
            if RNG.random() < 0.5 and len(ring_customers) > 1:
                counterpart = RNG.choice([c for c in ring_customers if c != customer])
                txn_type = "transfer"
                merchant = None
            else:
                counterpart = None
                merchant = RNG.choice(ring_merchants)
                txn_type = RNG.choice(["purchase", "online_payment"])
            amount = RNG.choice([
                round(RNG.uniform(9500, 9999), 2),   # amounts just under common reporting thresholds
                round(RNG.uniform(20000, 80000), 2),
            ])
            hour = RNG.choice([1, 2, 3, 4, 23])  # odd hours
            is_fraud = 1 if RNG.random() < 0.6 else 0
        else:
            customer = RNG.choice(customer_ids)
            counterpart = None
            merchant = RNG.choice(merchant_ids)
            txn_type = RNG.choice(TRANSACTION_TYPES, p=[0.5, 0.15, 0.15, 0.2])
            amount = round(RNG.lognormal(mean=6.5, sigma=1.0), 2)
            hour = RNG.integers(6, 23)
            is_fraud = 1 if RNG.random() < 0.004 else 0  # small background fraud rate

        device = RNG.choice(customer_devices[customer])
        location = RNG.choice(LOCATIONS)
        minute = RNG.integers(0, 60)
        txn_time = base_time + pd.Timedelta(days=int(RNG.integers(0, 90)), hours=int(hour), minutes=int(minute))

        rows.append({
            "transaction_id": f"TXN_{i:07d}",
            "customer_id": customer,
            "counterpart_customer_id": counterpart if counterpart else "",
            "merchant_id": merchant if merchant else "",
            "amount": amount,
            "transaction_time": txn_time,
            "transaction_type": txn_type,
            "location": location,
            "device_id": device,
            "payment_method": RNG.choice(["card", "upi", "netbanking", "wallet"]),
            "is_fraud": is_fraud,
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("transaction_time").reset_index(drop=True)
    return df


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic fraud transaction dataset")
    parser.add_argument("--n_customers", type=int, default=2000)
    parser.add_argument("--n_merchants", type=int, default=300)
    parser.add_argument("--n_transactions", type=int, default=50000)
    parser.add_argument("--fraud_ring_size", type=int, default=12)
    parser.add_argument("--n_fraud_rings", type=int, default=15)
    parser.add_argument("--out", type=str, default="data/raw/transactions.csv")
    args = parser.parse_args()

    df = generate(
        n_customers=args.n_customers,
        n_merchants=args.n_merchants,
        n_transactions=args.n_transactions,
        fraud_ring_size=args.fraud_ring_size,
        n_fraud_rings=args.n_fraud_rings,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    fraud_rate = df["is_fraud"].mean() * 100
    print(f"Generated {len(df):,} transactions -> {out_path}")
    print(f"Customers: {args.n_customers:,} | Merchants: {args.n_merchants:,}")
    print(f"Fraud rate: {fraud_rate:.2f}% ({df['is_fraud'].sum():,} fraudulent transactions)")


if __name__ == "__main__":
    main()

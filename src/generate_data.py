"""Generate a synthetic payment data set (no real customer data).

Fraud is drawn from a logistic function of five features, so the data only
shows whether the pipeline logic works. It does not describe real fraudsters.
"""
import argparse
import numpy as np
import pandas as pd

def generate(n=200_000, seed=42):
    rng = np.random.default_rng(seed)
    amount = np.exp(rng.normal(6.2, 1.1, n))          # rupees, log-normal
    hour = rng.integers(0, 24, n)
    night = (hour <= 4).astype(float)
    velocity = rng.poisson(1.5, n).astype(float)      # payments in last 10 min
    new_device = (rng.random(n) < 0.07).astype(float)
    far_location = (rng.random(n) < 0.05).astype(float)
    z = (-13.5 + 1.8 * np.log10(amount) + 2.2 * night + 0.8 * velocity
         + 2.8 * new_device + 2.4 * far_location)
    is_fraud = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return pd.DataFrame({
        "amount": amount.round(2), "hour": hour, "night": night.astype(int),
        "velocity": velocity.astype(int), "new_device": new_device.astype(int),
        "far_location": far_location.astype(int), "is_fraud": is_fraud})

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/transactions.csv")
    a = ap.parse_args()
    df = generate(a.n, a.seed)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df):,} rows to {a.out}; fraud rate {df.is_fraud.mean()*100:.2f}%")

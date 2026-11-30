"""Run the whole experiment: generate data, train, evaluate, save results."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from generate_data import generate
from model import make_X, fit, predict_proba, FEATURES
from metrics import confusion

def main(n=200_000, seed=42, threshold=0.20):
    os.makedirs("results", exist_ok=True)
    df = generate(n, seed)
    df.to_csv("results/transactions.csv", index=False)
    cut = int(n * 0.7)                                  # 70/30 split
    train, test = df.iloc[:cut], df.iloc[cut:]
    model = fit(make_X(train), train.is_fraud.to_numpy().astype(float))
    score = predict_proba(model, make_X(test)); y = test.is_fraud.to_numpy()
    rule = confusion(test.amount.to_numpy() > 5000, y)
    at_t = confusion(score >= threshold, y)
    sweep = []
    for t in np.linspace(0.02, 0.95, 60):
        c = confusion(score >= t, y); c["threshold"] = float(t); sweep.append(c)
    f1 = [2*c["precision"]*c["recall"]/max(c["precision"]+c["recall"], 1e-9) for c in sweep]
    best = sweep[int(np.argmax(f1))]
    out = {"transactions": n, "fraud_total": int(df.is_fraud.sum()),
           "fraud_rate_percent": round(df.is_fraud.mean()*100, 3), "test_size": len(test),
           "test_fraud": int(y.sum()), "rule_amount_gt_5000": rule,
           f"model_threshold_{threshold}": at_t, "model_best_f1_in_sweep": best,
           "weights_standardised": dict(zip(["bias"] + FEATURES, map(float, model["w"])))}
    json.dump(out, open("results/metrics.json", "w"), indent=2)
    plt.figure(figsize=(6.4, 3.8))
    plt.plot([c["recall"] for c in sweep], [c["precision"] for c in sweep], color="#1b8a7a", lw=2.5, label="Logistic model")
    plt.scatter([rule["recall"]], [rule["precision"]], color="#d62839", zorder=3, label="Rule: amount > Rs 5000")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend(); plt.grid(alpha=.25); plt.tight_layout()
    plt.savefig("results/precision_recall.png", dpi=150)
    print(f"Transactions: {n:,}  fraud: {out['fraud_total']:,} ({out['fraud_rate_percent']}%)")
    print(f"Test set: {len(test):,} ({out['test_fraud']} fraud)")
    for name, c in [("Rule amount > Rs 5000", rule), (f"Model @ threshold {threshold}", at_t)]:
        print(f"{name:28s} TP={c['tp']:4d} FP={c['fp']:5d} FN={c['fn']:4d} "
              f"precision={c['precision']*100:5.1f}% recall={c['recall']*100:5.1f}%")
    return out

if __name__ == "__main__":
    main()

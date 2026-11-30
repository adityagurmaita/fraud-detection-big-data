"""Quick checks: python tests.py"""
import sys, os
sys.path.insert(0, "src")
from generate_data import generate
from model import make_X, fit, predict_proba
from metrics import confusion
df = generate(50_000, 1)
assert df.is_fraud.sum() > 0 and set(df.columns) >= {"amount", "is_fraud"}
assert (generate(1000, 5).equals(generate(1000, 5))), "same seed must give same data"
m = fit(make_X(df), df.is_fraud.to_numpy().astype(float), iters=300)
s = predict_proba(m, make_X(df)); assert ((s >= 0) & (s <= 1)).all()
c = confusion([1, 1, 0, 0], [1, 0, 1, 0]); assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (1, 1, 1, 1)
print("all tests passed")

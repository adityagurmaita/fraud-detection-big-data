"""Logistic regression with gradient descent (NumPy only)."""
import numpy as np

FEATURES = ["log10_amount", "night", "velocity", "new_device", "far_location"]

def make_X(df):
    return np.column_stack([np.log10(df["amount"].to_numpy()), df["night"], df["velocity"],
                            df["new_device"], df["far_location"]]).astype(float)

def fit(X, y, iters=1500, lr=0.8):
    mu, sd = X.mean(0), X.std(0)
    Xb = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ w))
        w -= lr * Xb.T @ (p - y) / len(y)
    return {"w": w, "mu": mu, "sd": sd}

def predict_proba(model, X):
    Xb = np.column_stack([np.ones(len(X)), (X - model["mu"]) / model["sd"]])
    return 1 / (1 + np.exp(-Xb @ model["w"]))

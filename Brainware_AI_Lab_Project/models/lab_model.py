"""Customer Churn EDA with Pandas and NumPy (Python for ML Lab, BTA39107)."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class ChurnEDA:
    """Load, clean and aggregate the Telco customer-retention data."""

    def __init__(self, path=ROOT / "data" / "telco_churn.csv"):
        df = pd.read_csv(path)
        charges = pd.to_numeric(df["TotalCharges"], errors="coerce")
        self.missing = int(charges.isna().sum())
        df["TotalCharges"] = charges.fillna(0)   # new customers (tenure 0)
        df["ChurnFlag"] = np.where(df["Churn"] == "Yes", 1, 0)
        df["TenureBand"] = pd.cut(df["tenure"], [-1, 12, 24, 48, 72],
                                  labels=["0-12", "13-24", "25-48", "49-72"])
        self.df = df

    def churn_rate(self):
        return self.df["ChurnFlag"].mean() * 100

    def churn_by(self, column):
        table = self.df.groupby(column, observed=True)["ChurnFlag"].agg(["count", "sum", "mean"])
        table["mean"] *= 100
        table.columns = ["customers", "churned", "churn_rate_%"]
        return table.sort_values("churn_rate_%", ascending=False).round(2)


class SoftmaxChurnClassifier:
    """Two-class softmax (logistic) baseline written only with NumPy."""

    def __init__(self, lr=0.5, epochs=1000):
        self.lr, self.epochs = lr, epochs

    @staticmethod
    def softmax(z):
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def fit(self, X, y):
        Y = np.eye(2)[y]
        self.W, self.b = np.zeros((X.shape[1], 2)), np.zeros(2)
        self.loss = []
        for _ in range(self.epochs):
            P = self.softmax(X @ self.W + self.b)
            self.loss.append(-np.mean(np.sum(Y * np.log(P + 1e-12), axis=1)))
            self.W -= self.lr * X.T @ (P - Y) / len(X)
            self.b -= self.lr * (P - Y).mean(axis=0)
        return self

    def predict(self, X):
        return self.softmax(X @ self.W + self.b).argmax(axis=1)


def stratified_split(y, seed=42):
    """80/10/10 split that keeps the churn ratio the same in every part."""
    rng = np.random.default_rng(seed)
    parts = [[], [], []]
    for label in (0, 1):
        idx = rng.permutation(np.flatnonzero(y == label))
        a, b = int(0.8 * len(idx)), int(0.9 * len(idx))
        for part, chunk in zip(parts, (idx[:a], idx[a:b], idx[b:])):
            part.extend(chunk)
    return [np.array(p) for p in parts]


def metrics(y, pred):
    tp = int(np.sum((y == 1) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "Accuracy": (tp + tn) / len(y), "Precision": precision, "Recall": recall,
            "F1": 2 * precision * recall / (precision + recall)}


def run_pipeline():
    eda = ChurnEDA()
    df = eda.df
    features = df.drop(columns=["customerID", "Churn", "ChurnFlag", "TenureBand"])
    X = pd.get_dummies(features, drop_first=True).astype(float)
    y = df["ChurnFlag"].to_numpy()
    train, val, test = stratified_split(y)
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        mean, std = X[col].iloc[train].mean(), X[col].iloc[train].std()
        X[col] = (X[col] - mean) / std
    X = X.to_numpy()
    model = SoftmaxChurnClassifier().fit(X[train], y[train])
    return {"eda": eda, "model": model, "y": y, "splits": (train, val, test),
            "val": metrics(y[val], model.predict(X[val])),
            "test": metrics(y[test], model.predict(X[test]))}


if __name__ == "__main__":
    out = run_pipeline()
    eda, df = out["eda"], out["eda"].df
    for name, idx in zip(("train", "validation", "test"), out["splits"]):
        folder = "test" if name == "test" else "train"
        df.iloc[idx].to_csv(ROOT / "data" / folder / f"{name}.csv", index=False)
    print(f"Rows: {len(df)}  Missing TotalCharges: {eda.missing}")
    print(f"Overall churn rate: {eda.churn_rate():.2f}%")
    for col in ["Contract", "TenureBand", "InternetService", "PaymentMethod",
                "TechSupport", "OnlineSecurity", "SeniorCitizen", "gender"]:
        print(f"\n{eda.churn_by(col)}")
    print("\nAverages by churn:\n",
          df.groupby("Churn")[["tenure", "MonthlyCharges", "TotalCharges"]].mean().round(2))
    print("\nCorrelation with churn:\n",
          df[["tenure", "MonthlyCharges", "TotalCharges", "ChurnFlag"]].corr()["ChurnFlag"].round(3))
    lost = df.loc[df.ChurnFlag == 1, "MonthlyCharges"].sum()
    print(f"\nMonthly revenue lost: {lost:.2f} ({lost / df.MonthlyCharges.sum():.1%})")
    for name, idx in zip(("Train", "Validation", "Test"), out["splits"]):
        counts = np.bincount(out["y"][idx])
        print(f"{name}: No={counts[0]} Yes={counts[1]}")
    for name in ("val", "test"):
        print(name, {k: round(v, 4) for k, v in out[name].items()})
    print("Final training loss:", round(float(out["model"].loss[-1]), 4))

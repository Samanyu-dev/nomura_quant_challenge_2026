from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder

from task1 import TAUS, load_data, pnl_at_tau


RANDOM_SEED = 42
_MODEL_CACHE: tuple[dict[int, HistGradientBoostingClassifier], dict[str, object]] | None = None


def split_by_date(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = sorted(df["Date"].unique())
    if len(dates) < 5:
        raise ValueError("Need enough distinct dates for chronological train/validation/test split")
    train_cut = dates[max(0, int(len(dates) * 0.60) - 1)]
    validation_cut = dates[max(1, int(len(dates) * 0.80) - 1)]
    train = df[df["Date"] <= train_cut].copy()
    validation = df[(df["Date"] > train_cut) & (df["Date"] <= validation_cut)].copy()
    test = df[df["Date"] > validation_cut].copy()
    return train, validation, test


def build_features(df: pd.DataFrame, encoder: LabelEncoder | None = None) -> tuple[np.ndarray, LabelEncoder]:
    features = pd.DataFrame(index=df.index)
    features["side"] = df["Side"].astype(float)
    features["log_volume"] = np.log1p(df["Volume"])
    features["trade_minus_mid_over_spread"] = (df["Trade Price"] - df["M0"]) / df["Spread"].clip(lower=1e-9)
    features["spread_bps"] = df["Spread"] / df["M0"] * 10_000.0
    features["hour"] = df["time"].dt.hour + df["time"].dt.minute / 60.0 + df["time"].dt.second / 3600.0
    features["day_of_week"] = df["Date"].dt.dayofweek
    features["abs_price_improvement"] = (df["Trade Price"] - df["M0"]).abs()

    if encoder is None:
        encoder = LabelEncoder()
        features["client"] = encoder.fit_transform(df["Name"])
    else:
        features["client"] = encoder.transform(df["Name"])
    return features.to_numpy(dtype=np.float64), encoder


def adverse_labels(df: pd.DataFrame, tau: int) -> np.ndarray:
    return (pnl_at_tau(df, tau) < 0.0).astype(int).to_numpy()


def train_adversity_models() -> tuple[dict[int, HistGradientBoostingClassifier], dict[str, object]]:
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE

    df = load_data()
    train_df, validation_df, test_df = split_by_date(df)
    x_train, encoder = build_features(train_df)
    x_validation, _ = build_features(validation_df, encoder)
    x_test, _ = build_features(test_df, encoder)

    models: dict[int, HistGradientBoostingClassifier] = {}
    for tau in TAUS:
        model = HistGradientBoostingClassifier(
            max_iter=60,
            learning_rate=0.08,
            max_leaf_nodes=31,
            min_samples_leaf=80,
            l2_regularization=0.01,
            random_state=RANDOM_SEED + tau,
        )
        model.fit(x_train, adverse_labels(train_df, tau))
        models[tau] = model

    context: dict[str, object] = {
        "encoder": encoder,
        "train": train_df,
        "validation": validation_df,
        "test": test_df,
        "x_train": x_train,
        "x_validation": x_validation,
        "x_test": x_test,
    }
    _MODEL_CACHE = (models, context)
    return _MODEL_CACHE


def predict_adversity(*args, **kwargs) -> float:
    tau = int(kwargs.pop("tau", 30))
    trade = kwargs.pop("trade", args[0] if args else None)
    if tau not in TAUS:
        raise ValueError(f"Unsupported tau={tau}; expected one of {TAUS}")
    if trade is None:
        raise ValueError("Provide a trade row as a dict, pandas Series, or keyword fields")

    if isinstance(trade, pd.Series):
        row = trade.to_dict()
    elif isinstance(trade, dict):
        row = dict(trade)
    else:
        raise TypeError("trade must be a dict or pandas Series")
    row.update(kwargs)

    models, context = train_adversity_models()
    encoder = context["encoder"]
    frame = pd.DataFrame([row])
    if not np.issubdtype(frame["Date"].dtype, np.datetime64):
        frame["Date"] = pd.to_datetime(frame["Date"])
    if not np.issubdtype(frame["time"].dtype, np.datetime64):
        frame["time"] = pd.to_datetime(frame["time"], format="%H:%M:%S", errors="coerce")
    x, _ = build_features(frame, encoder)
    return float(models[tau].predict_proba(x)[0, 1])


def write_results(output_path: str | Path = "task3_results.csv") -> pd.DataFrame:
    models, context = train_adversity_models()
    rows = []
    for tau, model in models.items():
        for split_name, frame_key, x_key in [
            ("train", "train", "x_train"),
            ("validation", "validation", "x_validation"),
            ("test", "test", "x_test"),
        ]:
            split_df = context[frame_key]
            x = context[x_key]
            y = adverse_labels(split_df, tau)
            pred = model.predict(x)
            prob = model.predict_proba(x)[:, 1]
            rows.append(
                {
                    "tau": tau,
                    "split": split_name,
                    "accuracy": round(float(accuracy_score(y, pred)), 6),
                    "precision": round(float(precision_score(y, pred, zero_division=0)), 6),
                    "recall": round(float(recall_score(y, pred, zero_division=0)), 6),
                    "log_loss": round(float(log_loss(y, prob)), 6),
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(output_path, index=False)
    return result


if __name__ == "__main__":
    write_results()

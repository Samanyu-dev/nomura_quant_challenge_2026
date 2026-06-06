"""
Nomura Quant Challenge 5 - Q3 Market Making

Complete Python workflow for Tasks 1-5:
  1. Client adversity profiles
  2. Client profitability and spread recommendation
  3. Adversity prediction model
  4. Optimal externalization threshold
  5. Dynamic quoting under inventory pressure

Usage:
    python3 market_making.py
    python3 market_making.py path/to/trade_data.csv
"""

from __future__ import annotations

import sys
import os
import warnings
from pathlib import Path
from typing import Iterable

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
warnings.filterwarnings("ignore", message="Could not find the number of physical cores.*")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, log_loss, precision_score, recall_score
from sklearn.preprocessing import LabelEncoder


TAUS = [5, 10, 15, 20, 25, 30]
RANDOM_SEED = 42


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    data_path = Path(path) if path is not None else Path(__file__).resolve().parent / "trade_data.csv"
    df = pd.read_csv(data_path, parse_dates=["Date"])
    df["time"] = pd.to_datetime(df["time"], format="%H:%M:%S", errors="coerce")
    df = df.sort_values(["Date", "time"]).reset_index(drop=True)
    if df["time"].isna().any():
        raise ValueError("Some trade times could not be parsed")
    return df


def pnl_at_tau(df: pd.DataFrame, tau: int) -> pd.Series:
    return df["Side"] * df["Volume"] * (df[f"M{tau}"] - df["Trade Price"])


def aggregate_pnl(df: pd.DataFrame, taus: Iterable[int] = TAUS) -> pd.Series:
    pnl_matrix = np.column_stack([pnl_at_tau(df, tau).to_numpy() for tau in taus])
    return pd.Series(pnl_matrix.mean(axis=1), index=df.index)


def task1_adversity_profiles(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    rows = []
    for client, client_df in df.groupby("Name", sort=True):
        row = {"client": client}
        for tau in TAUS:
            row[f"tau_{tau}"] = round(float((pnl_at_tau(client_df, tau) < 0).mean() * 100.0), 6)
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "task1_results.csv", index=False)
    return result


def task2_client_profitability(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    work = df.copy()
    work["aggregate_pnl"] = aggregate_pnl(work)
    rows = []
    for client, client_df in work.groupby("Name", sort=True):
        row = {"client": client}
        for tau in TAUS:
            row[f"expected_pnl_tau_{tau}"] = round(float(pnl_at_tau(client_df, tau).mean()), 8)
        expected_agg = float(client_df["aggregate_pnl"].mean())
        expected_volume = float(client_df["Volume"].mean())
        row["expected_aggregate_pnl"] = round(expected_agg, 8)
        row["minimum_half_spread"] = round(max(0.0, -expected_agg / expected_volume), 10) if expected_volume > 0 else 0.0
        row["classification"] = "profitable" if expected_agg >= 0.0 else "costly"
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "task2_results.csv", index=False)
    return result


def split_by_date(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = sorted(df["Date"].unique())
    if len(dates) < 5:
        raise ValueError("Need enough distinct dates for chronological train/validation/test split")
    train_cut = dates[max(0, int(len(dates) * 0.60) - 1)]
    val_cut = dates[max(1, int(len(dates) * 0.80) - 1)]
    train = df[df["Date"] <= train_cut].copy()
    val = df[(df["Date"] > train_cut) & (df["Date"] <= val_cut)].copy()
    test = df[df["Date"] > val_cut].copy()
    return train, val, test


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


def train_adversity_models(df: pd.DataFrame) -> tuple[dict[int, HistGradientBoostingClassifier], dict[str, object]]:
    train_df, val_df, test_df = split_by_date(df)
    x_train, encoder = build_features(train_df)
    x_val, _ = build_features(val_df, encoder)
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
        "validation": val_df,
        "test": test_df,
        "x_train": x_train,
        "x_validation": x_val,
        "x_test": x_test,
    }
    return models, context


def task3_model_metrics(df: pd.DataFrame, output_dir: Path) -> tuple[pd.DataFrame, dict[int, HistGradientBoostingClassifier], dict[str, object]]:
    models, context = train_adversity_models(df)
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
    result.to_csv(output_dir / "task3_results.csv", index=False)
    return result, models, context


def pnl_with_externalization(df: pd.DataFrame, x: np.ndarray, model: HistGradientBoostingClassifier, tau: int, theta: float) -> float:
    probabilities = model.predict_proba(x)[:, 1]
    internalized = probabilities <= theta
    return float(pnl_at_tau(df, tau).to_numpy()[internalized].sum())


def task4_optimal_thresholds(
    models: dict[int, HistGradientBoostingClassifier],
    context: dict[str, object],
    output_dir: Path,
) -> pd.DataFrame:
    val_df = context["validation"]
    test_df = context["test"]
    x_val = context["x_validation"]
    x_test = context["x_test"]
    theta_grid = np.linspace(0.0, 1.0, 101)
    rows = []

    for tau, model in models.items():
        probabilities_val = model.predict_proba(x_val)[:, 1]
        probabilities_test = model.predict_proba(x_test)[:, 1]
        for client in sorted(val_df["Name"].unique()):
            val_mask = (val_df["Name"] == client).to_numpy()
            test_mask = (test_df["Name"] == client).to_numpy()
            val_pnl = pnl_at_tau(val_df, tau).to_numpy()[val_mask]
            test_pnl = pnl_at_tau(test_df, tau).to_numpy()[test_mask]
            val_probs = probabilities_val[val_mask]
            test_probs = probabilities_test[test_mask]
            pnl_by_theta = [float(val_pnl[val_probs <= theta].sum()) for theta in theta_grid]
            best_idx = int(np.argmax(pnl_by_theta))
            theta_star = float(theta_grid[best_idx])
            rows.append(
                {
                    "client": client,
                    "tau": tau,
                    "theta_star": round(theta_star, 2),
                    "validation_pnl": round(pnl_by_theta[best_idx], 8),
                    "test_pnl": round(float(test_pnl[test_probs <= theta_star].sum()), 8),
                    "internalized_test_trades": int((test_probs <= theta_star).sum()),
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "task4_results.csv", index=False)
    return result


def quote(inventory: float, sigma: float, alpha: float, eta: float) -> tuple[float, float]:
    sigma = max(float(sigma), 1e-8)
    base = 2.0 * sigma
    inventory_skew = 5e-5 * inventory * sigma
    adverse_penalty = max(alpha - 0.5, 0.0) * sigma
    close_penalty = 1e-4 * abs(inventory) * eta * eta * sigma
    lower = 0.5 * sigma
    upper = 50e-4
    delta_bid = float(np.clip(base - inventory_skew + adverse_penalty + close_penalty, lower, upper))
    delta_ask = float(np.clip(base + inventory_skew + adverse_penalty + close_penalty, lower, upper))
    return delta_bid, delta_ask


def realized_sigma(day_df: pd.DataFrame, idx: int, window: int = 20) -> float:
    start = max(0, idx - window)
    mids = day_df["M0"].iloc[start : idx + 1].to_numpy()
    if len(mids) < 3:
        return max(float(day_df["Spread"].iloc[idx] / day_df["M0"].iloc[idx]), 1e-6)
    returns = np.diff(mids) / mids[:-1]
    return max(float(np.std(returns)), 1e-6)


def task5_backtest(
    df: pd.DataFrame,
    models: dict[int, HistGradientBoostingClassifier],
    context: dict[str, object],
    output_dir: Path,
    lambda_fill: float = 0.9,
    gamma: float = 2.0,
    inventory_penalty: float = 0.01,
) -> pd.DataFrame:
    encoder = context["encoder"]
    x_all, _ = build_features(df, encoder)
    alpha_scores = models[30].predict_proba(x_all)[:, 1]
    rng = np.random.default_rng(RANDOM_SEED)
    daily_rows = []

    for day, day_df in df.groupby("Date", sort=True):
        day_indices = day_df.index.to_numpy()
        day_df = day_df.reset_index(drop=True)
        day_alpha = alpha_scores[day_indices]
        inventory = 0.0
        day_pnl = 0.0
        start_time = day_df["time"].iloc[0]
        end_time = day_df["time"].iloc[-1]
        span = max((end_time - start_time).total_seconds(), 1.0)

        for idx, row in day_df.iterrows():
            sigma = realized_sigma(day_df, idx)
            eta = (row["time"] - start_time).total_seconds() / span
            delta_bid, delta_ask = quote(inventory, sigma, float(day_alpha[idx]), eta)
            side = float(row["Side"])
            delta = delta_bid if side > 0 else delta_ask
            fill_probability = float(np.clip(lambda_fill * np.exp(-gamma * delta / sigma), 0.0, 1.0))
            if rng.random() <= fill_probability:
                trade_price = row["M0"] - side * delta
                close_mid = np.mean([row[f"M{tau}"] for tau in TAUS])
                day_pnl += side * row["Volume"] * (close_mid - trade_price)
                inventory += side * row["Volume"]

        avg_sigma = max(float(day_df["M0"].pct_change().std()), 1e-6)
        day_pnl -= inventory_penalty * inventory * inventory * avg_sigma
        daily_rows.append({"date": day.date().isoformat(), "daily_pnl": round(day_pnl, 8), "ending_inventory": round(inventory, 8)})

    result = pd.DataFrame(daily_rows)
    cumulative = result["daily_pnl"].cumsum()
    running_peak = cumulative.cummax()
    summary = pd.DataFrame(
        [
            {
                "date": "SUMMARY",
                "daily_pnl": round(float(result["daily_pnl"].sum()), 8),
                "ending_inventory": round(float(result["ending_inventory"].iloc[-1]), 8),
                "mean_daily_pnl": round(float(result["daily_pnl"].mean()), 8),
                "std_daily_pnl": round(float(result["daily_pnl"].std(ddof=0)), 8),
                "max_drawdown": round(float((running_peak - cumulative).max()), 8),
            }
        ]
    )
    output = pd.concat([result, summary], ignore_index=True)
    output.to_csv(output_dir / "task5_results.csv", index=False)
    return output


_CACHE: dict[str, object] = {}


def _cached_data(data_path: str | Path | None = None) -> pd.DataFrame:
    cache_key = f"data::{Path(data_path).resolve() if data_path is not None else 'default'}"
    if cache_key not in _CACHE:
        _CACHE[cache_key] = load_data(data_path)
    return _CACHE[cache_key]


def _cached_models(data_path: str | Path | None = None) -> tuple[dict[int, HistGradientBoostingClassifier], dict[str, object]]:
    cache_key = f"models::{Path(data_path).resolve() if data_path is not None else 'default'}"
    if cache_key not in _CACHE:
        _CACHE[cache_key] = train_adversity_models(_cached_data(data_path))
    return _CACHE[cache_key]


def adversity_profile(client: str, tau: list[int]) -> list[float]:
    df = _cached_data()
    client_df = df[df["Name"] == client]
    if client_df.empty:
        raise ValueError(f"Unknown client: {client}")
    return [float((pnl_at_tau(client_df, horizon) < 0).mean() * 100.0) for horizon in tau]


def expected_pnl(client: str, tau: list[int]) -> dict:
    df = _cached_data()
    client_df = df[df["Name"] == client].copy()
    if client_df.empty:
        raise ValueError(f"Unknown client: {client}")
    per_horizon = [float(pnl_at_tau(client_df, horizon).mean()) for horizon in tau]
    aggregate = float(np.mean(per_horizon))
    expected_volume = float(client_df["Volume"].mean())
    minimum_half_spread = max(0.0, -aggregate / expected_volume) if expected_volume > 0 else 0.0
    return {
        "per_horizon": per_horizon,
        "aggregate_pnl": aggregate,
        "minimum_half_spread": minimum_half_spread,
        "classification": "profitable" if aggregate >= 0.0 else "costly",
    }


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

    models, context = _cached_models()
    encoder = context["encoder"]
    frame = pd.DataFrame([row])
    if not np.issubdtype(frame["Date"].dtype, np.datetime64):
        frame["Date"] = pd.to_datetime(frame["Date"])
    if not np.issubdtype(frame["time"].dtype, np.datetime64):
        frame["time"] = pd.to_datetime(frame["time"], format="%H:%M:%S", errors="coerce")
    x, _ = build_features(frame, encoder)
    return float(models[tau].predict_proba(x)[0, 1])


def optimal_threshold(tau: int | None = None, client: str | None = None) -> dict:
    models, context = _cached_models()
    result = task4_optimal_thresholds(models, context, Path(__file__).resolve().parent)
    if tau is not None:
        result = result[result["tau"] == tau]
    if client is not None:
        result = result[result["client"] == client]
    return {
        "theta": result.set_index(["client", "tau"])["theta_star"].to_dict(),
        "validation_pnl": result.set_index(["client", "tau"])["validation_pnl"].to_dict(),
        "test_pnl": result.set_index(["client", "tau"])["test_pnl"].to_dict(),
    }


def validate_quote(data_path: str | Path | None = None) -> dict:
    df = _cached_data(data_path)
    models, context = _cached_models(data_path)
    result = task5_backtest(df, models, context, Path(__file__).resolve().parent)
    summary = result[result["date"] == "SUMMARY"].iloc[0].to_dict()
    print(summary)
    return summary


def run(data_path: str | Path | None = None) -> None:
    output_dir = Path(__file__).resolve().parent
    df = load_data(data_path)
    task1 = task1_adversity_profiles(df, output_dir)
    task2 = task2_client_profitability(df, output_dir)
    task3, models, context = task3_model_metrics(df, output_dir)
    task4 = task4_optimal_thresholds(models, context, output_dir)
    task5 = task5_backtest(df, models, context, output_dir)

    print("Task 1 adversity profiles")
    print(task1.to_string(index=False))
    print("\nTask 2 profitability")
    print(task2[["client", "expected_aggregate_pnl", "minimum_half_spread", "classification"]].to_string(index=False))
    print("\nTask 3 average test metrics")
    metric_cols = ["accuracy", "precision", "recall", "log_loss"]
    print(task3[task3["split"] == "test"][metric_cols].mean(numeric_only=True).to_string())
    print("\nTask 4 thresholds written:", output_dir / "task4_results.csv")
    print("Task 5 total PnL:", float(task5.loc[task5["date"] == "SUMMARY", "daily_pnl"].iloc[0]))


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)

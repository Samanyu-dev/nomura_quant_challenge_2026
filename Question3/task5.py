from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from task1 import TAUS, load_data
from task3 import RANDOM_SEED, build_features, train_adversity_models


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


def realized_sigma(day_df: pd.DataFrame, index: int, window: int = 20) -> float:
    start = max(0, index - window)
    mids = day_df["M0"].iloc[start : index + 1].to_numpy()
    if len(mids) < 3:
        return max(float(day_df["Spread"].iloc[index] / day_df["M0"].iloc[index]), 1e-6)
    returns = np.diff(mids) / mids[:-1]
    return max(float(np.std(returns)), 1e-6)


def validate_quote(
    output_path: str | Path = "task5_results.csv",
    lambda_fill: float = 0.9,
    gamma: float = 2.0,
    inventory_penalty: float = 0.01,
) -> dict:
    df = load_data()
    models, context = train_adversity_models()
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

        for index, row in day_df.iterrows():
            sigma = realized_sigma(day_df, index)
            eta = (row["time"] - start_time).total_seconds() / span
            delta_bid, delta_ask = quote(inventory, sigma, float(day_alpha[index]), eta)
            side = float(row["Side"])
            delta = delta_bid if side > 0 else delta_ask
            fill_probability = float(np.clip(lambda_fill * np.exp(-gamma * delta / sigma), 0.0, 1.0))
            if rng.random() <= fill_probability:
                trade_price = row["M0"] - side * delta
                close_mid = np.mean([row[f"M{tau}"] for tau in TAUS])
                day_pnl += side * row["Volume"] * (close_mid - trade_price)
                inventory += side * row["Volume"]

        average_sigma = max(float(day_df["M0"].pct_change().std()), 1e-6)
        day_pnl -= inventory_penalty * inventory * inventory * average_sigma
        daily_rows.append({"date": day.date().isoformat(), "daily_pnl": round(day_pnl, 8), "ending_inventory": round(inventory, 8)})

    result = pd.DataFrame(daily_rows)
    cumulative = result["daily_pnl"].cumsum()
    running_peak = cumulative.cummax()
    summary = {
        "date": "SUMMARY",
        "daily_pnl": round(float(result["daily_pnl"].sum()), 8),
        "ending_inventory": round(float(result["ending_inventory"].iloc[-1]), 8),
        "mean_daily_pnl": round(float(result["daily_pnl"].mean()), 8),
        "std_daily_pnl": round(float(result["daily_pnl"].std(ddof=0)), 8),
        "max_drawdown": round(float((running_peak - cumulative).max()), 8),
    }
    output = pd.concat([result, pd.DataFrame([summary])], ignore_index=True)
    output.to_csv(output_path, index=False)
    print(summary)
    return summary


if __name__ == "__main__":
    validate_quote()

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from task1 import TAUS, load_data, pnl_at_tau


def expected_pnl(client: str, tau: List[int]) -> dict:
    df = load_data()
    client_df = df[df["Name"] == client]
    if client_df.empty:
        raise ValueError(f"Unknown client: {client}")

    per_horizon = [float(pnl_at_tau(client_df, horizon).mean()) for horizon in tau]
    aggregate_pnl = float(np.mean(per_horizon))
    expected_volume = float(client_df["Volume"].mean())
    minimum_half_spread = max(0.0, -aggregate_pnl / expected_volume) if expected_volume > 0 else 0.0
    return {
        "per_horizon": per_horizon,
        "aggregate_pnl": aggregate_pnl,
        "minimum_half_spread": minimum_half_spread,
        "classification": "profitable" if aggregate_pnl >= 0.0 else "costly",
    }


def write_results(output_path: str | Path = "task2_results.csv") -> pd.DataFrame:
    df = load_data()
    rows = []
    for client, client_df in df.groupby("Name", sort=True):
        row = {"client": client}
        per_horizon = []
        for tau in TAUS:
            value = float(pnl_at_tau(client_df, tau).mean())
            row[f"expected_pnl_tau_{tau}"] = round(value, 8)
            per_horizon.append(value)
        aggregate_pnl = float(np.mean(per_horizon))
        expected_volume = float(client_df["Volume"].mean())
        row["expected_aggregate_pnl"] = round(aggregate_pnl, 8)
        row["minimum_half_spread"] = round(max(0.0, -aggregate_pnl / expected_volume), 10) if expected_volume > 0 else 0.0
        row["classification"] = "profitable" if aggregate_pnl >= 0.0 else "costly"
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(output_path, index=False)
    return result


if __name__ == "__main__":
    write_results()

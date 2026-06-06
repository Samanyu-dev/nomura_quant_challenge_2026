from __future__ import annotations

import os
from pathlib import Path
from typing import List

import pandas as pd


TAUS = [5, 10, 15, 20, 25, 30]


def _data_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    if os.environ.get("TRADE_DATA_PATH"):
        return Path(os.environ["TRADE_DATA_PATH"])
    local_path = Path(__file__).resolve().parent / "trade_data.csv"
    return local_path if local_path.exists() else Path("trade_data.csv")


def load_data(path: str | Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(_data_path(path), parse_dates=["Date"])
    df["time"] = pd.to_datetime(df["time"], format="%H:%M:%S", errors="coerce")
    if df["time"].isna().any():
        raise ValueError("Some trade times could not be parsed")
    return df.sort_values(["Date", "time"]).reset_index(drop=True)


def pnl_at_tau(df: pd.DataFrame, tau: int) -> pd.Series:
    return df["Side"] * df["Volume"] * (df[f"M{tau}"] - df["Trade Price"])


def adversity_profile(client: str, tau: List[int]) -> List[float]:
    df = load_data()
    client_df = df[df["Name"] == client]
    if client_df.empty:
        raise ValueError(f"Unknown client: {client}")
    return [float((pnl_at_tau(client_df, horizon) < 0).mean() * 100.0) for horizon in tau]


def write_results(output_path: str | Path = "task1_results.csv") -> pd.DataFrame:
    df = load_data()
    rows = []
    for client, client_df in df.groupby("Name", sort=True):
        row = {"client": client}
        for tau in TAUS:
            row[f"tau_{tau}"] = round(float((pnl_at_tau(client_df, tau) < 0).mean() * 100.0), 6)
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(output_path, index=False)
    return result


if __name__ == "__main__":
    write_results()

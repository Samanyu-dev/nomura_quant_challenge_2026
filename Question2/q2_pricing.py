"""
Nomura Quant Challenge 5 - Q2 Pricing

Reads the challenge Input.csv, builds cash and swap discount curves, prices the
new swap, and writes the exact 17x4 output CSV required by the prompt.

Usage:
    python3 q2_pricing.py
    python3 q2_pricing.py Input.csv Output.csv
"""

from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


DAYS_IN_YEAR = 360.0
NOTIONAL = 100.0


def dcf(t2: float, t1: float = 0.0) -> float:
    return (t2 - t1) / DAYS_IN_YEAR


def parse_maturity(value: str) -> int:
    value = value.strip()
    amount = int(value[:-1])
    unit = value[-1].upper()
    if unit == "D":
        return amount
    if unit == "W":
        return amount * 7
    if unit == "M":
        return amount * 30
    if unit == "Y":
        return amount * 360
    raise ValueError(f"Unsupported maturity: {value}")


def parse_frequency(value: str) -> int:
    value = value.strip().lower()
    if not value.endswith("m"):
        raise ValueError(f"Unsupported frequency: {value}")
    return int(value[:-1]) * 30


def payment_schedule(period_days: int, maturity_days: int) -> list[int]:
    times: list[int] = []
    t = period_days
    while t < maturity_days:
        times.append(t)
        t += period_days
    if not times or times[-1] != maturity_days:
        times.append(maturity_days)
    return times


def interp_linear(t: float, ts: list[int], dfs: list[float]) -> float:
    if t <= ts[0]:
        return math.exp(math.log(dfs[0]) * t / ts[0])
    if t >= ts[-1]:
        return dfs[-1]
    for i in range(len(ts) - 1):
        if ts[i] <= t <= ts[i + 1]:
            alpha = (t - ts[i]) / (ts[i + 1] - ts[i])
            ln_df = math.log(dfs[i]) + alpha * (math.log(dfs[i + 1]) - math.log(dfs[i]))
            return math.exp(ln_df)
    raise ValueError(f"Could not interpolate t={t}")


def _quad_coeffs(t0: float, y0: float, t1: float, y1: float, t2: float, y2: float) -> tuple[float, float, float]:
    c = y1
    dt0 = t0 - t1
    dt2 = t2 - t1
    r0 = y0 - c
    r2 = y2 - c
    det = dt0 * dt0 * dt2 - dt2 * dt2 * dt0
    if abs(det) < 1e-15:
        slope = (y2 - y0) / (t2 - t0) if abs(t2 - t0) > 1e-15 else 0.0
        return 0.0, slope, y1
    a = (r0 * dt2 - r2 * dt0) / det
    b = (r0 - a * dt0 * dt0) / dt0 if abs(dt0) > 1e-15 else (r2 - a * dt2 * dt2) / dt2
    return a, b, c


def _eval_quad(t: float, center: float, a: float, b: float, c: float) -> float:
    dt = t - center
    return a * dt * dt + b * dt + c


def interp_aq(t: float, ts: list[int], dfs: list[float]) -> float:
    log_dfs = [math.log(df) for df in dfs]
    if t <= ts[0]:
        return math.exp(log_dfs[0] * t / ts[0])
    if t >= ts[-1]:
        return dfs[-1]

    seg = next(i for i in range(len(ts) - 1) if ts[i] <= t <= ts[i + 1])
    if seg == 0:
        alpha = (t - ts[0]) / (ts[1] - ts[0])
        return math.exp(log_dfs[0] + alpha * (log_dfs[1] - log_dfs[0]))

    i = seg
    ai, bi, ci = _quad_coeffs(ts[i - 1], log_dfs[i - 1], ts[i], log_dfs[i], ts[i + 1], log_dfs[i + 1])
    if i + 2 < len(ts):
        aj, bj, cj = _quad_coeffs(ts[i], log_dfs[i], ts[i + 1], log_dfs[i + 1], ts[i + 2], log_dfs[i + 2])
    else:
        slope = (log_dfs[i + 1] - log_dfs[i]) / (ts[i + 1] - ts[i])
        aj, bj, cj = 0.0, slope, log_dfs[i]

    w = (ts[i + 1] - t) / (ts[i + 1] - ts[i])
    ln_df = w * _eval_quad(t, ts[i], ai, bi, ci) + (1.0 - w) * _eval_quad(t, ts[i + 1], aj, bj, cj)
    return math.exp(ln_df)


def build_cash_curve(maturities: list[int], cash_rates: list[float]) -> list[float]:
    return [1.0 / (1.0 + rate * dcf(t)) for t, rate in zip(maturities, cash_rates)]


def bootstrap_swap_curve(maturities: list[int], swap_rates: list[float]) -> list[float]:
    node_dfs: dict[int, float] = {}
    for maturity, rate in zip(maturities, swap_rates):
        if maturity <= 180:
            node_dfs[maturity] = 1.0 / (1.0 + rate * dcf(maturity))
            continue

        schedule = payment_schedule(180, maturity)
        known_ts = sorted(node_dfs)
        known_dfs = [node_dfs[t] for t in known_ts]
        annuity = 0.0
        for idx, pay_date in enumerate(schedule[:-1]):
            prev = 0 if idx == 0 else schedule[idx - 1]
            df_pay = node_dfs.get(pay_date)
            if df_pay is None:
                df_pay = interp_linear(pay_date, known_ts, known_dfs)
            annuity += df_pay * dcf(pay_date, prev)
        terminal_prev = schedule[-2]
        node_dfs[maturity] = (1.0 - rate * annuity) / (1.0 + rate * dcf(maturity, terminal_prev))
    return [node_dfs[t] for t in maturities]


def swap_pv(
    fixed_rate: float,
    fixed_times: list[int],
    float_times: list[int],
    ts: list[int],
    dfs: list[float],
    interp_fn: Callable[[float, list[int], list[float]], float],
) -> float:
    pv_float = 0.0
    for idx, pay_date in enumerate(float_times):
        df_prev = 1.0 if idx == 0 else interp_fn(float_times[idx - 1], ts, dfs)
        df_curr = interp_fn(pay_date, ts, dfs)
        pv_float += NOTIONAL * (df_prev - df_curr)

    pv_fixed = 0.0
    for idx, pay_date in enumerate(fixed_times):
        prev = 0 if idx == 0 else fixed_times[idx - 1]
        pv_fixed += NOTIONAL * fixed_rate * dcf(pay_date, prev) * interp_fn(pay_date, ts, dfs)
    return pv_float - pv_fixed


def par_swap_rate(
    fixed_times: list[int],
    float_times: list[int],
    ts: list[int],
    dfs: list[float],
    interp_fn: Callable[[float, list[int], list[float]], float],
) -> float:
    pv_float = 0.0
    for idx, pay_date in enumerate(float_times):
        df_prev = 1.0 if idx == 0 else interp_fn(float_times[idx - 1], ts, dfs)
        df_curr = interp_fn(pay_date, ts, dfs)
        pv_float += NOTIONAL * (df_prev - df_curr)

    annuity = 0.0
    for idx, pay_date in enumerate(fixed_times):
        prev = 0 if idx == 0 else fixed_times[idx - 1]
        annuity += NOTIONAL * dcf(pay_date, prev) * interp_fn(pay_date, ts, dfs)
    return pv_float / annuity


def _d_interp_linear_d_node(t: float, ts: list[int], dfs: list[float], node: int) -> float:
    if t <= ts[0]:
        if node == 0:
            df_t = interp_linear(t, ts, dfs)
            return df_t * (t / ts[0]) / dfs[0]
        return 0.0
    if t >= ts[-1]:
        return 1.0 if node == len(ts) - 1 else 0.0
    for i in range(len(ts) - 1):
        if ts[i] <= t <= ts[i + 1]:
            alpha = (t - ts[i]) / (ts[i + 1] - ts[i])
            df_t = interp_linear(t, ts, dfs)
            if node == i:
                return (1.0 - alpha) * df_t / dfs[i]
            if node == i + 1:
                return alpha * df_t / dfs[i + 1]
            return 0.0
    return 0.0


def _d_interp_aq_d_node(t: float, ts: list[int], dfs: list[float], node: int) -> float:
    bump = max(abs(dfs[node]) * 1e-7, 1e-12)
    up = list(dfs)
    down = list(dfs)
    up[node] += bump
    down[node] -= bump
    return (interp_aq(t, ts, up) - interp_aq(t, ts, down)) / (2.0 * bump)


def _d_pv_d_node(
    node: int,
    ts: list[int],
    dfs: list[float],
    fixed_times: list[int],
    float_times: list[int],
    fixed_rate: float,
    sens_fn: Callable[[float, list[int], list[float], int], float],
) -> float:
    value = 0.0
    for idx, pay_date in enumerate(float_times):
        if idx > 0:
            value += NOTIONAL * sens_fn(float_times[idx - 1], ts, dfs, node)
        value -= NOTIONAL * sens_fn(pay_date, ts, dfs, node)
    for idx, pay_date in enumerate(fixed_times):
        prev = 0 if idx == 0 else fixed_times[idx - 1]
        value -= NOTIONAL * fixed_rate * dcf(pay_date, prev) * sens_fn(pay_date, ts, dfs, node)
    return value


def risk_cash(
    maturities: list[int],
    cash_rates: list[float],
    cash_dfs: list[float],
    fixed_times: list[int],
    float_times: list[int],
    fixed_rate: float,
    sens_fn: Callable[[float, list[int], list[float], int], float],
) -> list[float]:
    risks = []
    for i, maturity in enumerate(maturities):
        d_df_d_rate = -dcf(maturity) * cash_dfs[i] * cash_dfs[i]
        risks.append(_d_pv_d_node(i, maturities, cash_dfs, fixed_times, float_times, fixed_rate, sens_fn) * d_df_d_rate)
    return risks


def _bump_swap_nodes(rate_index: int, maturities: list[int], swap_rates: list[float]) -> list[float]:
    bump = max(abs(swap_rates[rate_index]) * 1e-7, 1e-12)
    up = list(swap_rates)
    down = list(swap_rates)
    up[rate_index] += bump
    down[rate_index] -= bump
    dfs_up = bootstrap_swap_curve(maturities, up)
    dfs_down = bootstrap_swap_curve(maturities, down)
    return [(u - d) / (2.0 * bump) for u, d in zip(dfs_up, dfs_down)]


def risk_swap(
    maturities: list[int],
    swap_rates: list[float],
    swap_dfs: list[float],
    fixed_times: list[int],
    float_times: list[int],
    fixed_rate: float,
    sens_fn: Callable[[float, list[int], list[float], int], float],
) -> list[float]:
    risks = []
    for rate_idx in range(len(maturities)):
        bumped_node_sens = _bump_swap_nodes(rate_idx, maturities, swap_rates)
        total = 0.0
        for node_idx, d_node_d_rate in enumerate(bumped_node_sens):
            if abs(d_node_d_rate) > 1e-20:
                total += _d_pv_d_node(node_idx, maturities, swap_dfs, fixed_times, float_times, fixed_rate, sens_fn) * d_node_d_rate
        risks.append(total)
    return risks


@dataclass(frozen=True)
class InputData:
    maturities_raw: list[str]
    cash_rates: list[float]
    swap_rates: list[float]
    query_days: int
    fixed_rate: float
    swap_maturity: str
    fixed_frequency: str
    floating_frequency: str


def parse_input(path: Path) -> InputData:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    rows = [row for row in rows if any(cell.strip() for cell in row)]
    n = int(rows[0][0])
    maturities_raw: list[str] = []
    cash_rates: list[float] = []
    swap_rates: list[float] = []
    for row in rows[1 : n + 1]:
        maturities_raw.append(row[0].strip())
        cash_rates.append(float(row[1]) / 100.0)
        swap_rates.append(float(row[2]) / 100.0)
    query_days = int(float(rows[n + 1][0]))
    swap_row = rows[n + 2]
    return InputData(
        maturities_raw=maturities_raw,
        cash_rates=cash_rates,
        swap_rates=swap_rates,
        query_days=query_days,
        fixed_rate=float(swap_row[0]) / 100.0,
        swap_maturity=swap_row[1].strip(),
        fixed_frequency=swap_row[2].strip(),
        floating_frequency=swap_row[3].strip(),
    )


def solve(input_path: Path, output_path: Path) -> list[list[float]]:
    data = parse_input(input_path)
    maturities = [parse_maturity(m) for m in data.maturities_raw]
    fixed_times = payment_schedule(parse_frequency(data.fixed_frequency), parse_maturity(data.swap_maturity))
    float_times = payment_schedule(parse_frequency(data.floating_frequency), parse_maturity(data.swap_maturity))

    cash_dfs = build_cash_curve(maturities, data.cash_rates)
    swap_dfs = bootstrap_swap_curve(maturities, data.swap_rates)

    rows: list[list[float]] = [
        [
            interp_linear(data.query_days, maturities, cash_dfs),
            interp_aq(data.query_days, maturities, cash_dfs),
            interp_linear(data.query_days, maturities, swap_dfs),
            interp_aq(data.query_days, maturities, swap_dfs),
        ],
        [
            swap_pv(data.fixed_rate, fixed_times, float_times, maturities, cash_dfs, interp_linear),
            swap_pv(data.fixed_rate, fixed_times, float_times, maturities, cash_dfs, interp_aq),
            swap_pv(data.fixed_rate, fixed_times, float_times, maturities, swap_dfs, interp_linear),
            swap_pv(data.fixed_rate, fixed_times, float_times, maturities, swap_dfs, interp_aq),
        ],
        [
            par_swap_rate(fixed_times, float_times, maturities, cash_dfs, interp_linear),
            par_swap_rate(fixed_times, float_times, maturities, cash_dfs, interp_aq),
            par_swap_rate(fixed_times, float_times, maturities, swap_dfs, interp_linear),
            par_swap_rate(fixed_times, float_times, maturities, swap_dfs, interp_aq),
        ],
    ]

    cash_linear = risk_cash(maturities, data.cash_rates, cash_dfs, fixed_times, float_times, data.fixed_rate, _d_interp_linear_d_node)
    cash_aq = risk_cash(maturities, data.cash_rates, cash_dfs, fixed_times, float_times, data.fixed_rate, _d_interp_aq_d_node)
    swap_linear = risk_swap(maturities, data.swap_rates, swap_dfs, fixed_times, float_times, data.fixed_rate, _d_interp_linear_d_node)
    swap_aq = risk_swap(maturities, data.swap_rates, swap_dfs, fixed_times, float_times, data.fixed_rate, _d_interp_aq_d_node)
    rows.extend([[cash_linear[i], cash_aq[i], swap_linear[i], swap_aq[i]] for i in range(len(maturities))])

    with output_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows([[f"{value:.8f}" for value in row] for row in rows])
    return rows


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    input_path = Path(sys.argv[1]) if len(sys.argv) > 1 else base_dir / "Input.csv"
    output_path = Path(sys.argv[2]) if len(sys.argv) > 2 else base_dir / "Output.csv"
    rows = solve(input_path, output_path)
    print(f"Wrote {len(rows)} rows x {len(rows[0])} columns to {output_path}")
    print(f"Q1 discount factors: {', '.join(f'{x:.8f}' for x in rows[0])}")
    print(f"Q2.1 PVs: {', '.join(f'{x:.8f}' for x in rows[1])}")
    print(f"Q2.1 par rates: {', '.join(f'{x:.8f}' for x in rows[2])}")


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from task1 import TAUS, pnl_at_tau
from task3 import train_adversity_models


def optimal_threshold(tau: int | None = None, client: str | None = None) -> dict:
    result = write_results()
    if tau is not None:
        result = result[result["tau"] == tau]
    if client is not None:
        result = result[result["client"] == client]
    return {
        "theta": result.set_index(["client", "tau"])["theta_star"].to_dict(),
        "validation_pnl": result.set_index(["client", "tau"])["validation_pnl"].to_dict(),
        "test_pnl": result.set_index(["client", "tau"])["test_pnl"].to_dict(),
    }


def write_results(output_path: str | Path = "task4_results.csv") -> pd.DataFrame:
    models, context = train_adversity_models()
    validation_df = context["validation"]
    test_df = context["test"]
    x_validation = context["x_validation"]
    x_test = context["x_test"]
    theta_grid = np.linspace(0.0, 1.0, 101)
    rows = []

    for tau in TAUS:
        model = models[tau]
        validation_probabilities = model.predict_proba(x_validation)[:, 1]
        test_probabilities = model.predict_proba(x_test)[:, 1]
        for client_name in sorted(validation_df["Name"].unique()):
            validation_mask = (validation_df["Name"] == client_name).to_numpy()
            test_mask = (test_df["Name"] == client_name).to_numpy()
            validation_pnl = pnl_at_tau(validation_df, tau).to_numpy()[validation_mask]
            test_pnl = pnl_at_tau(test_df, tau).to_numpy()[test_mask]
            validation_client_probs = validation_probabilities[validation_mask]
            test_client_probs = test_probabilities[test_mask]
            pnl_by_theta = [float(validation_pnl[validation_client_probs <= theta].sum()) for theta in theta_grid]
            best_index = int(np.argmax(pnl_by_theta))
            theta_star = float(theta_grid[best_index])
            rows.append(
                {
                    "client": client_name,
                    "tau": tau,
                    "theta_star": round(theta_star, 2),
                    "validation_pnl": round(pnl_by_theta[best_index], 8),
                    "test_pnl": round(float(test_pnl[test_client_probs <= theta_star].sum()), 8),
                    "internalized_test_trades": int((test_client_probs <= theta_star).sum()),
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(output_path, index=False)
    return result


if __name__ == "__main__":
    write_results()

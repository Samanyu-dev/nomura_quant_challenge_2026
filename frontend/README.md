# Nomura Quant Dashboard

Static frontend for visualising and explaining the Q2 pricing and Q3 market-making outputs.

## Run

From the repository root:

```bash
python3 -m http.server 8080
```

Then open:

```text
http://localhost:8080/frontend/
```

## Data sources

- `Question2/Input.csv`
- `Question2/Output.csv`
- `Question3/task1_results.csv`
- `Question3/task2_results.csv`
- `Question3/task3_results.csv`
- `Question3/task4_results.csv`
- `Question3/task5_results.csv`

Re-run `Question2/q2_pricing.py` or `Question3/market_making.py`, refresh the browser, and the dashboard will load the latest CSV outputs.

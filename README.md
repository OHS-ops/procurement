# Procurement Optimization Agent

This repository provides a lightweight AI agent that scores suppliers from the [Procurement KPI Analysis dataset](https://www.kaggle.com/datasets/shahriarkabir/procurement-kpi-analysis-dataset) and produces an optimized procurement mix.

The agent uses normalized KPI weights and linear programming to recommend how many units to source from each supplier while respecting demand, budget, and diversification limits.

## Setup

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the agent

Download the Kaggle CSV locally (for example `procurement_kpis.csv`) and run:

```bash
python -m procurement_agent.cli procurement_kpis.csv --demand 1000 --budget 12000
```

Key arguments:

- `--supplier-col`, `--cost-col`, `--quality-col`, `--delivery-col`, `--risk-col`, `--lead-time-col` map dataset columns to the agent.
- `--demand` sets total units to allocate; `--budget` caps total spend (optional).
- `--min-share` / `--max-share` prevent over-reliance on a single supplier.
- Add `--to-json` to emit machine-readable JSON.

## Development

Run the unit tests:

```bash
pytest
```

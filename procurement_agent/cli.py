from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .agent import ProcurementAgent, ProcurementConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize procurement allocations with an AI agent")
    parser.add_argument("csv_path", type=Path, help="Path to the Kaggle procurement KPI CSV file")
    parser.add_argument("--demand", type=float, default=1000.0, help="Target units to allocate across suppliers")
    parser.add_argument("--budget", type=float, default=None, help="Optional max budget for the procurement mix")
    parser.add_argument(
        "--supplier-col",
        dest="supplier_col",
        default="Supplier Name",
        help="Column containing supplier names",
    )
    parser.add_argument("--cost-col", dest="cost_col", default="Unit Price", help="Column with unit cost")
    parser.add_argument("--quality-col", dest="quality_col", default="Quality Score", help="Quality metric column")
    parser.add_argument(
        "--delivery-col",
        dest="delivery_col",
        default="On Time Delivery Rate",
        help="On-time delivery percentage column",
    )
    parser.add_argument("--risk-col", dest="risk_col", default="Risk Score", help="Risk score column")
    parser.add_argument(
        "--lead-time-col",
        dest="lead_time_col",
        default="Lead Time (days)",
        help="Lead time column in days",
    )
    parser.add_argument(
        "--min-share",
        dest="min_share",
        type=float,
        default=0.05,
        help="Minimum percentage of demand each supplier must receive",
    )
    parser.add_argument(
        "--max-share",
        dest="max_share",
        type=float,
        default=0.6,
        help="Maximum percentage of demand each supplier can receive",
    )
    parser.add_argument("--to-json", action="store_true", help="Print the result as JSON instead of a table")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ProcurementConfig(
        supplier_col=args.supplier_col,
        cost_col=args.cost_col,
        quality_col=args.quality_col,
        delivery_col=args.delivery_col,
        risk_col=args.risk_col,
        lead_time_col=args.lead_time_col,
        demand_units=args.demand,
        budget=args.budget,
        min_share=args.min_share,
        max_share=args.max_share,
    )
    agent = ProcurementAgent(config)
    summary = agent.run(str(args.csv_path))
    if args.to_json:
        print(summary.to_json(orient="records", indent=2))
    else:
        pd.set_option("display.float_format", "{:.2f}".format)
        print(summary)


if __name__ == "__main__":
    main()

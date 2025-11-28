from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from pulp import LpMaximize, LpProblem, LpStatus, LpVariable, lpSum, value


@dataclass
class ProcurementConfig:
    """Configuration describing how to interpret the KPI dataset.

    The Kaggle dataset ships KPI-style columns. Provide the relevant column names
    from the CSV so the agent can map them to the optimization model. For any
    optional KPI that is missing in the CSV, pass ``None`` and the agent will
    ignore that dimension while scoring suppliers.
    """

    supplier_col: str = "Supplier Name"
    cost_col: str = "Unit Price"
    quality_col: Optional[str] = "Quality Score"
    delivery_col: Optional[str] = "On Time Delivery Rate"
    risk_col: Optional[str] = "Risk Score"
    lead_time_col: Optional[str] = "Lead Time (days)"
    demand_units: float = 1000.0
    budget: Optional[float] = None
    min_share: float = 0.05
    max_share: float = 0.6
    weights: Dict[str, float] = field(
        default_factory=lambda: {
            "cost": 0.3,
            "quality": 0.25,
            "delivery": 0.25,
            "risk": 0.1,
            "lead_time": 0.1,
        }
    )

    def required_columns(self) -> List[str]:
        columns = [self.supplier_col, self.cost_col]
        optional = [
            self.quality_col,
            self.delivery_col,
            self.risk_col,
            self.lead_time_col,
        ]
        columns.extend(col for col in optional if col)
        return columns


class ProcurementAgent:
    """End-to-end agent that scores suppliers and optimizes allocations."""

    def __init__(self, config: ProcurementConfig):
        self.config = config

    def load_dataset(self, csv_path: str) -> pd.DataFrame:
        df = pd.read_csv(csv_path)
        missing = [col for col in self.config.required_columns() if col not in df.columns]
        if missing:
            raise ValueError(f"Dataset is missing required columns: {missing}")
        return df

    def _normalize(self, series: pd.Series, higher_is_better: bool = True) -> pd.Series:
        values = series.astype(float)
        if values.std() == 0:
            return pd.Series(np.ones_like(values), index=series.index)
        normalized = (values - values.min()) / (values.max() - values.min())
        return normalized if higher_is_better else 1 - normalized

    def score_suppliers(self, df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config
        scored = df.copy()
        scores: List[pd.Series] = []

        scores.append(self._normalize(scored[cfg.cost_col], higher_is_better=False) * cfg.weights["cost"])

        if cfg.quality_col and cfg.quality_col in scored:
            scores.append(self._normalize(scored[cfg.quality_col]) * cfg.weights["quality"])
        if cfg.delivery_col and cfg.delivery_col in scored:
            scores.append(self._normalize(scored[cfg.delivery_col]) * cfg.weights["delivery"])
        if cfg.risk_col and cfg.risk_col in scored:
            scores.append(self._normalize(scored[cfg.risk_col], higher_is_better=False) * cfg.weights["risk"])
        if cfg.lead_time_col and cfg.lead_time_col in scored:
            scores.append(self._normalize(scored[cfg.lead_time_col], higher_is_better=False) * cfg.weights["lead_time"])

        scored["agent_score"] = sum(scores)
        return scored

    def optimize_allocations(self, df: pd.DataFrame) -> pd.DataFrame:
        cfg = self.config
        scored = self.score_suppliers(df)
        suppliers = scored[cfg.supplier_col].tolist()
        score_lookup = scored.set_index(cfg.supplier_col)["agent_score"].to_dict()
        cost_lookup = scored.set_index(cfg.supplier_col)[cfg.cost_col].to_dict()

        model = LpProblem("procurement_mix", LpMaximize)
        allocation = {name: LpVariable(f"alloc_{i}", lowBound=0) for i, name in enumerate(suppliers)}

        model += lpSum(allocation[s] * score_lookup[s] for s in suppliers)
        model += lpSum(allocation[s] for s in suppliers) == cfg.demand_units

        if cfg.budget:
            model += lpSum(allocation[s] * cost_lookup[s] for s in suppliers) <= cfg.budget

        for s in suppliers:
            model += allocation[s] >= cfg.demand_units * cfg.min_share
            model += allocation[s] <= cfg.demand_units * cfg.max_share

        result_status = model.solve()
        if LpStatus[result_status] != "Optimal":
            raise RuntimeError(f"Optimization failed: {LpStatus[result_status]}")

        allocations = {
            s: {
                "units": value(allocation[s]),
                "spend": value(allocation[s]) * cost_lookup[s],
                "score": score_lookup[s],
            }
            for s in suppliers
        }

        total_units = sum(a["units"] for a in allocations.values())
        total_spend = sum(a["spend"] for a in allocations.values())

        records = [
            {
                cfg.supplier_col: s,
                "units": round(values["units"], 2),
                "spend": round(values["spend"], 2),
                "score": round(values["score"], 4),
                "share_of_demand": round(values["units"] / total_units, 4) if total_units else 0,
            }
            for s, values in allocations.items()
        ]
        summary = pd.DataFrame(records).sort_values("score", ascending=False)
        summary["total_units"] = total_units
        summary["total_spend"] = total_spend
        return summary

    def run(self, csv_path: str) -> pd.DataFrame:
        df = self.load_dataset(csv_path)
        return self.optimize_allocations(df)


__all__ = ["ProcurementAgent", "ProcurementConfig"]

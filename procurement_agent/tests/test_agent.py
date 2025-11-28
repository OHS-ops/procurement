import pandas as pd

from procurement_agent.agent import ProcurementAgent, ProcurementConfig


def sample_frame():
    return pd.DataFrame(
        {
            "Supplier Name": ["A", "B", "C"],
            "Unit Price": [10, 12, 9],
            "Quality Score": [0.92, 0.85, 0.9],
            "On Time Delivery Rate": [0.95, 0.9, 0.88],
            "Risk Score": [0.1, 0.3, 0.2],
            "Lead Time (days)": [5, 7, 6],
        }
    )


def test_score_suppliers_rankings():
    agent = ProcurementAgent(ProcurementConfig())
    scored = agent.score_suppliers(sample_frame())
    assert "agent_score" in scored
    assert scored.loc[0, "agent_score"] > scored.loc[1, "agent_score"]


def test_optimize_allocations_matches_demand():
    cfg = ProcurementConfig(demand_units=500, budget=6000, min_share=0.1, max_share=0.8)
    agent = ProcurementAgent(cfg)
    summary = agent.optimize_allocations(sample_frame())
    assert abs(summary["units"].sum() - cfg.demand_units) < 1e-6
    assert summary["spend"].sum() <= cfg.budget
    assert all(summary["share_of_demand"] >= cfg.min_share - 1e-6)
    assert all(summary["share_of_demand"] <= cfg.max_share + 1e-6)

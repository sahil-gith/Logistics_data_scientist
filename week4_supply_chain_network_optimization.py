"""Week 4 - Supply Chain Network Optimization Using Python

A reproducible mixed-integer linear programming (MILP) case study.

Scenario: monthly distribution planning across three suppliers, four candidate
warehouses (distribution centres), and six demand zones in India.

The model decides:
  1. Which distribution centres to open (binary variables).
  2. How many pallet-equivalent units to send on each supplier-to-DC lane.
  3. How many pallet-equivalent units to send on each DC-to-market lane.

The model minimizes procurement, freight, handling, facility fixed cost, and a
monetized delivery-time term, subject to demand, capacity, flow-balance,
facility-count, lane-capacity, and weighted-average delivery-time constraints.

All data are illustrative and synthetic. Replace the input dictionaries with
validated company data before operational use.

Run:
    python week4_supply_chain_network_optimization.py

Dependencies:
    numpy, pandas, scipy, matplotlib
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Optional
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix, csr_matrix


# ---------------------------------------------------------------------------
# 1. Scenario inputs (monthly planning horizon; all quantities are pallet-
#    equivalent units and all monetary values are Indian rupees, INR).
# ---------------------------------------------------------------------------
SUPPLIERS = ["North Supplier", "West Supplier", "South Supplier"]
DCS = ["Delhi NCR DC", "Jaipur DC", "Nagpur DC", "Hyderabad DC"]
ZONES = ["Delhi NCR", "Jaipur", "Lucknow", "Bhopal", "Hyderabad", "Ahmedabad"]

SUPPLY_CAPACITY = {
    "North Supplier": 460,
    "West Supplier": 440,
    "South Supplier": 450,
}
PROCUREMENT_COST = {
    "North Supplier": 7800,
    "West Supplier": 7550,
    "South Supplier": 7900,
}

DC_CAPACITY = {
    "Delhi NCR DC": 680,
    "Jaipur DC": 520,
    "Nagpur DC": 620,
    "Hyderabad DC": 700,
}
DC_FIXED_COST = {
    "Delhi NCR DC": 410000,
    "Jaipur DC": 250000,
    "Nagpur DC": 275000,
    "Hyderabad DC": 390000,
}
DC_HANDLING_COST = {
    "Delhi NCR DC": 95,
    "Jaipur DC": 105,
    "Nagpur DC": 100,
    "Hyderabad DC": 110,
}

INBOUND_FREIGHT = {
    "North Supplier": {"Delhi NCR DC": 100, "Jaipur DC": 300, "Nagpur DC": 500, "Hyderabad DC": 850},
    "West Supplier": {"Delhi NCR DC": 750, "Jaipur DC": 550, "Nagpur DC": 400, "Hyderabad DC": 750},
    "South Supplier": {"Delhi NCR DC": 900, "Jaipur DC": 700, "Nagpur DC": 550, "Hyderabad DC": 150},
}

# Maximum monthly volume available on each supplier-to-DC lane.
INBOUND_LANE_CAPACITY = {
    "North Supplier": {"Delhi NCR DC": 440, "Jaipur DC": 350, "Nagpur DC": 260, "Hyderabad DC": 180},
    "West Supplier": {"Delhi NCR DC": 280, "Jaipur DC": 350, "Nagpur DC": 380, "Hyderabad DC": 200},
    "South Supplier": {"Delhi NCR DC": 180, "Jaipur DC": 200, "Nagpur DC": 300, "Hyderabad DC": 430},
}

MONTHLY_DEMAND = {
    "Delhi NCR": 230,
    "Jaipur": 160,
    "Lucknow": 190,
    "Bhopal": 145,
    "Hyderabad": 250,
    "Ahmedabad": 180,
}

OUTBOUND_FREIGHT = {
    "Delhi NCR DC": {"Delhi NCR": 120, "Jaipur": 400, "Lucknow": 500, "Bhopal": 750, "Hyderabad": 1350, "Ahmedabad": 1000},
    "Jaipur DC": {"Delhi NCR": 420, "Jaipur": 110, "Lucknow": 350, "Bhopal": 550, "Hyderabad": 1250, "Ahmedabad": 600},
    "Nagpur DC": {"Delhi NCR": 850, "Jaipur": 600, "Lucknow": 700, "Bhopal": 380, "Hyderabad": 650, "Ahmedabad": 550},
    "Hyderabad DC": {"Delhi NCR": 1450, "Jaipur": 1250, "Lucknow": 1350, "Bhopal": 700, "Hyderabad": 130, "Ahmedabad": 850},
}

# Planned road transit time from DC dispatch to market delivery, in hours.
OUTBOUND_TRANSIT_HOURS = {
    "Delhi NCR DC": {"Delhi NCR": 3, "Jaipur": 7, "Lucknow": 8, "Bhopal": 15, "Hyderabad": 30, "Ahmedabad": 22},
    "Jaipur DC": {"Delhi NCR": 7, "Jaipur": 3, "Lucknow": 6, "Bhopal": 10, "Hyderabad": 27, "Ahmedabad": 12},
    "Nagpur DC": {"Delhi NCR": 16, "Jaipur": 12, "Lucknow": 13, "Bhopal": 7, "Hyderabad": 12, "Ahmedabad": 10},
    "Hyderabad DC": {"Delhi NCR": 30, "Jaipur": 26, "Lucknow": 27, "Bhopal": 14, "Hyderabad": 3, "Ahmedabad": 17},
}

# Maximum monthly volume on each DC-to-market lane.
OUTBOUND_LANE_CAPACITY = {
    "Delhi NCR DC": {"Delhi NCR": 400, "Jaipur": 250, "Lucknow": 250, "Bhopal": 220, "Hyderabad": 100, "Ahmedabad": 180},
    "Jaipur DC": {"Delhi NCR": 180, "Jaipur": 300, "Lucknow": 250, "Bhopal": 220, "Hyderabad": 100, "Ahmedabad": 220},
    "Nagpur DC": {"Delhi NCR": 180, "Jaipur": 180, "Lucknow": 180, "Bhopal": 300, "Hyderabad": 300, "Ahmedabad": 300},
    "Hyderabad DC": {"Delhi NCR": 100, "Jaipur": 100, "Lucknow": 100, "Bhopal": 220, "Hyderabad": 450, "Ahmedabad": 180},
}

BASELINE_SLA_HOURS = {
    "Delhi NCR": 14,
    "Jaipur": 14,
    "Lucknow": 16,
    "Bhopal": 16,
    "Hyderabad": 14,
    "Ahmedabad": 16,
}

BASELINE_TIME_VALUE = 20.0  # INR per pallet-hour (illustrative business penalty)
MAX_OPEN_DCS = 3


@dataclass
class Scenario:
    name: str
    time_value: float = BASELINE_TIME_VALUE
    sla_multiplier: float = 1.0
    demand_multiplier: float = 1.0
    max_open_dcs: int = MAX_OPEN_DCS
    enforce_sla: bool = True


@dataclass
class OptimizationResult:
    scenario: Scenario
    solver_result: object
    inbound: Dict[Tuple[str, str], float]
    outbound: Dict[Tuple[str, str], float]
    opened: Dict[str, int]
    demand: Dict[str, float]
    operating_cost: float
    procurement_cost: float
    inbound_freight_cost: float
    outbound_freight_cost: float
    handling_cost: float
    fixed_cost: float
    time_hours: float
    time_penalty: float
    objective_value: float
    average_delivery_hours: Dict[str, float]


# ---------------------------------------------------------------------------
# 2. MILP builder and solver.
# ---------------------------------------------------------------------------
def solve_scenario(scenario: Scenario) -> OptimizationResult:
    """Build and solve the MILP for one scenario using scipy.optimize.milp."""
    demand = {z: q * scenario.demand_multiplier for z, q in MONTHLY_DEMAND.items()}

    # Variable order is deliberate and retained in index dictionaries.
    # x[s,d] = monthly flow from supplier s to DC d.
    # y[d,z] = monthly flow from DC d to market z.
    # open[d] = 1 if DC d is opened, else 0.
    variable_keys = []
    objective = []
    integrality = []
    lower_bounds = []
    upper_bounds = []
    x_index: Dict[Tuple[str, str], int] = {}
    y_index: Dict[Tuple[str, str], int] = {}
    open_index: Dict[str, int] = {}

    for supplier in SUPPLIERS:
        for dc in DCS:
            x_index[(supplier, dc)] = len(variable_keys)
            variable_keys.append(("inbound", supplier, dc))
            objective.append(PROCUREMENT_COST[supplier] + INBOUND_FREIGHT[supplier][dc])
            integrality.append(0)  # continuous pallet-equivalent flow
            lower_bounds.append(0.0)
            upper_bounds.append(float(INBOUND_LANE_CAPACITY[supplier][dc]))

    for dc in DCS:
        for zone in ZONES:
            y_index[(dc, zone)] = len(variable_keys)
            variable_keys.append(("outbound", dc, zone))
            unit_cost = OUTBOUND_FREIGHT[dc][zone] + DC_HANDLING_COST[dc]
            monetized_time = scenario.time_value * OUTBOUND_TRANSIT_HOURS[dc][zone]
            objective.append(unit_cost + monetized_time)
            integrality.append(0)
            lower_bounds.append(0.0)
            upper_bounds.append(float(OUTBOUND_LANE_CAPACITY[dc][zone]))

    for dc in DCS:
        open_index[dc] = len(variable_keys)
        variable_keys.append(("open", dc))
        objective.append(float(DC_FIXED_COST[dc]))
        integrality.append(1)  # binary because bounds are 0 and 1
        lower_bounds.append(0.0)
        upper_bounds.append(1.0)

    # Each row represents one equality or inequality. The two-sided
    # LinearConstraint format supports <=, >=, and = constraints.
    rows = []
    constraint_lower = []
    constraint_upper = []
    constraint_labels = []

    # (1) Exact demand satisfaction in every market.
    for zone in ZONES:
        rows.append({y_index[(dc, zone)]: 1.0 for dc in DCS})
        constraint_lower.append(demand[zone])
        constraint_upper.append(demand[zone])
        constraint_labels.append(f"Demand: {zone}")

    # (2) Flow conservation at each DC: inbound = outbound.
    for dc in DCS:
        row = {x_index[(supplier, dc)]: 1.0 for supplier in SUPPLIERS}
        for zone in ZONES:
            row[y_index[(dc, zone)]] = -1.0
        rows.append(row)
        constraint_lower.append(0.0)
        constraint_upper.append(0.0)
        constraint_labels.append(f"Flow balance: {dc}")

    # (3) Supplier capacity.
    for supplier in SUPPLIERS:
        rows.append({x_index[(supplier, dc)]: 1.0 for dc in DCS})
        constraint_lower.append(-np.inf)
        constraint_upper.append(float(SUPPLY_CAPACITY[supplier]))
        constraint_labels.append(f"Supplier capacity: {supplier}")

    # (4) DC throughput is limited by capacity and the open/closed decision.
    for dc in DCS:
        row = {y_index[(dc, zone)]: 1.0 for zone in ZONES}
        row[open_index[dc]] = -float(DC_CAPACITY[dc])
        rows.append(row)
        constraint_lower.append(-np.inf)
        constraint_upper.append(0.0)
        constraint_labels.append(f"DC capacity/open link: {dc}")

    # (5) Maximum number of operating DCs.
    rows.append({open_index[dc]: 1.0 for dc in DCS})
    constraint_lower.append(-np.inf)
    constraint_upper.append(float(scenario.max_open_dcs))
    constraint_labels.append("Maximum open DC count")

    # (6) Weighted-average delivery-time SLA by market.
    # This permits split sourcing, but the demand-weighted average for each
    # market must remain below its service threshold.
    if scenario.enforce_sla:
        for zone in ZONES:
            row = {
                y_index[(dc, zone)]: float(OUTBOUND_TRANSIT_HOURS[dc][zone])
                for dc in DCS
            }
            allowed_pallet_hours = (
                BASELINE_SLA_HOURS[zone]
                * scenario.sla_multiplier
                * demand[zone]
            )
            rows.append(row)
            constraint_lower.append(-np.inf)
            constraint_upper.append(float(allowed_pallet_hours))
            constraint_labels.append(f"Average delivery SLA: {zone}")

    matrix = lil_matrix((len(rows), len(variable_keys)), dtype=float)
    for row_number, row in enumerate(rows):
        for column_number, coefficient in row.items():
            matrix[row_number, column_number] = coefficient

    model_constraints = LinearConstraint(
        csr_matrix(matrix),
        np.asarray(constraint_lower, dtype=float),
        np.asarray(constraint_upper, dtype=float),
    )

    solver_result = milp(
        c=np.asarray(objective, dtype=float),
        integrality=np.asarray(integrality, dtype=int),
        bounds=Bounds(
            np.asarray(lower_bounds, dtype=float),
            np.asarray(upper_bounds, dtype=float),
        ),
        constraints=model_constraints,
        options={"time_limit": 60, "mip_rel_gap": 0.0},
    )

    if not solver_result.success or solver_result.x is None:
        raise RuntimeError(
            f"Scenario '{scenario.name}' did not solve to an optimal solution. "
            f"Status={solver_result.status}; message={solver_result.message}"
        )

    solution = solver_result.x
    inbound = {key: (0.0 if abs(float(solution[index])) < 1e-7 else float(solution[index])) for key, index in x_index.items()}
    outbound = {key: (0.0 if abs(float(solution[index])) < 1e-7 else float(solution[index])) for key, index in y_index.items()}
    opened = {dc: int(round(solution[index])) for dc, index in open_index.items()}

    # Transparent cost breakdown (the time penalty is shown separately).
    procurement_cost = sum(
        inbound[(s, d)] * PROCUREMENT_COST[s] for s in SUPPLIERS for d in DCS
    )
    inbound_freight_cost = sum(
        inbound[(s, d)] * INBOUND_FREIGHT[s][d] for s in SUPPLIERS for d in DCS
    )
    outbound_freight_cost = sum(
        outbound[(d, z)] * OUTBOUND_FREIGHT[d][z] for d in DCS for z in ZONES
    )
    handling_cost = sum(
        outbound[(d, z)] * DC_HANDLING_COST[d] for d in DCS for z in ZONES
    )
    fixed_cost = sum(DC_FIXED_COST[d] * opened[d] for d in DCS)
    operating_cost = (
        procurement_cost + inbound_freight_cost + outbound_freight_cost
        + handling_cost + fixed_cost
    )
    time_hours = sum(
        outbound[(d, z)] * OUTBOUND_TRANSIT_HOURS[d][z]
        for d in DCS for z in ZONES
    )
    time_penalty = scenario.time_value * time_hours
    objective_value = operating_cost + time_penalty
    average_delivery_hours = {
        z: sum(
            outbound[(d, z)] * OUTBOUND_TRANSIT_HOURS[d][z] for d in DCS
        ) / demand[z]
        for z in ZONES
    }

    result = OptimizationResult(
        scenario=scenario,
        solver_result=solver_result,
        inbound=inbound,
        outbound=outbound,
        opened=opened,
        demand=demand,
        operating_cost=operating_cost,
        procurement_cost=procurement_cost,
        inbound_freight_cost=inbound_freight_cost,
        outbound_freight_cost=outbound_freight_cost,
        handling_cost=handling_cost,
        fixed_cost=fixed_cost,
        time_hours=time_hours,
        time_penalty=time_penalty,
        objective_value=objective_value,
        average_delivery_hours=average_delivery_hours,
    )
    validate_solution(result)
    return result


# ---------------------------------------------------------------------------
# 3. Independent post-solve checks. These do not replace solver constraints;
#    they provide a second layer of implementation verification.
# ---------------------------------------------------------------------------
def validate_solution(result: OptimizationResult, tolerance: float = 1e-5) -> None:
    """Raise an error if any major business constraint is violated."""
    for zone in ZONES:
        shipped = sum(result.outbound[(dc, zone)] for dc in DCS)
        if abs(shipped - result.demand[zone]) > tolerance:
            raise AssertionError(f"Demand mismatch for {zone}: {shipped} vs {result.demand[zone]}")

    for dc in DCS:
        inbound_qty = sum(result.inbound[(s, dc)] for s in SUPPLIERS)
        outbound_qty = sum(result.outbound[(dc, z)] for z in ZONES)
        if abs(inbound_qty - outbound_qty) > tolerance:
            raise AssertionError(f"Flow imbalance at {dc}: in={inbound_qty}, out={outbound_qty}")
        if outbound_qty > DC_CAPACITY[dc] * result.opened[dc] + tolerance:
            raise AssertionError(f"DC capacity/open constraint violated at {dc}")

    if sum(result.opened.values()) > result.scenario.max_open_dcs:
        raise AssertionError("Maximum open DC count violated")

    for supplier in SUPPLIERS:
        shipped = sum(result.inbound[(supplier, dc)] for dc in DCS)
        if shipped > SUPPLY_CAPACITY[supplier] + tolerance:
            raise AssertionError(f"Supplier capacity violated for {supplier}")

    if result.scenario.enforce_sla:
        for zone in ZONES:
            limit = BASELINE_SLA_HOURS[zone] * result.scenario.sla_multiplier
            if result.average_delivery_hours[zone] > limit + tolerance:
                raise AssertionError(f"Delivery-time SLA violated for {zone}")


# ---------------------------------------------------------------------------
# 4. Reporting helpers.
# ---------------------------------------------------------------------------
def scenario_to_row(result: OptimizationResult) -> dict:
    total_demand = sum(result.demand.values())
    return {
        "Scenario": result.scenario.name,
        "Open DCs": ", ".join(dc for dc, is_open in result.opened.items() if is_open),
        "Open DC Count": sum(result.opened.values()),
        "Demand (pallet-equivalent units)": total_demand,
        "Operating Cost (INR)": result.operating_cost,
        "Delivery Time (pallet-hours)": result.time_hours,
        "Average Delivery Time (hours)": result.time_hours / total_demand,
        "Time Penalty (INR)": result.time_penalty,
        "Objective Value (INR)": result.objective_value,
        "Solver Status": result.solver_result.message,
        "MIP Gap": getattr(result.solver_result, "mip_gap", np.nan),
    }


def save_solution_tables(results: Dict[str, OptimizationResult], output_dir: Path) -> None:
    comparison = pd.DataFrame([scenario_to_row(r) for r in results.values()])
    comparison.to_csv(output_dir / "scenario_comparison.csv", index=False)

    baseline = results["Balanced baseline"]
    outbound_rows = []
    for dc in DCS:
        for zone in ZONES:
            outbound_rows.append({
                "Distribution Centre": dc,
                "Demand Zone": zone,
                "Flow (pallet-equivalent units)": baseline.outbound[(dc, zone)],
                "Transit Time (hours)": OUTBOUND_TRANSIT_HOURS[dc][zone],
                "Freight Cost per Unit (INR)": OUTBOUND_FREIGHT[dc][zone],
                "DC Open": baseline.opened[dc],
            })
    pd.DataFrame(outbound_rows).to_csv(output_dir / "baseline_outbound_flows.csv", index=False)

    inbound_rows = []
    for supplier in SUPPLIERS:
        for dc in DCS:
            inbound_rows.append({
                "Supplier": supplier,
                "Distribution Centre": dc,
                "Flow (pallet-equivalent units)": baseline.inbound[(supplier, dc)],
                "Procurement Cost per Unit (INR)": PROCUREMENT_COST[supplier],
                "Inbound Freight per Unit (INR)": INBOUND_FREIGHT[supplier][dc],
            })
    pd.DataFrame(inbound_rows).to_csv(output_dir / "baseline_supplier_to_dc_flows.csv", index=False)

    service_rows = []
    for zone in ZONES:
        service_rows.append({
            "Demand Zone": zone,
            "Demand": baseline.demand[zone],
            "Average Delivery Time (hours)": baseline.average_delivery_hours[zone],
            "SLA Limit (hours)": BASELINE_SLA_HOURS[zone],
            "SLA Headroom (hours)": BASELINE_SLA_HOURS[zone] - baseline.average_delivery_hours[zone],
        })
    pd.DataFrame(service_rows).to_csv(output_dir / "baseline_service_levels.csv", index=False)


def make_figures(results: Dict[str, OptimizationResult], output_dir: Path) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 12,
        "axes.labelsize": 9,
        "figure.dpi": 150,
    })

    # Figure 1: Network structure and baseline flow allocations.
    baseline = results["Balanced baseline"]
    fig, ax = plt.subplots(figsize=(11, 6.1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    supplier_x, dc_x, zone_x = 0.12, 0.50, 0.88
    supplier_y = [0.78, 0.50, 0.22]
    dc_y = [0.82, 0.60, 0.38, 0.16]
    zone_y = [0.90, 0.74, 0.58, 0.42, 0.26, 0.10]

    def node(x, y, label, color, width=0.18, height=0.10):
        from matplotlib.patches import FancyBboxPatch
        box = FancyBboxPatch((x-width/2, y-height/2), width, height,
                             boxstyle="round,pad=0.012,rounding_size=0.018",
                             linewidth=1.1, edgecolor="#29445D", facecolor=color)
        ax.add_patch(box)
        ax.text(x, y, label, ha="center", va="center", fontsize=8, weight="bold", color="#16324F")

    for y, s in zip(supplier_y, SUPPLIERS):
        node(supplier_x, y, s.replace(" Supplier", "\nSupplier"), "#E8EFF6", width=0.19, height=0.10)
    for y, dc in zip(dc_y, DCS):
        is_open = baseline.opened[dc]
        fill = "#BFE3DC" if is_open else "#F0F1F3"
        label = dc.replace(" DC", "\nDC") + ("\nOPEN" if is_open else "\nCLOSED")
        node(dc_x, y, label, fill, width=0.19, height=0.12)
    for y, zone in zip(zone_y, ZONES):
        node(zone_x, y, zone, "#FFF0D6", width=0.17, height=0.09)

    # Inbound arrows: only meaningful positive flows are drawn.
    for i, s in enumerate(SUPPLIERS):
        for j, dc in enumerate(DCS):
            q = baseline.inbound[(s, dc)]
            if q > 0.5:
                ax.annotate("", xy=(dc_x-0.10, dc_y[j]), xytext=(supplier_x+0.10, supplier_y[i]),
                            arrowprops=dict(arrowstyle="->", color="#527B9B", lw=0.6 + q/180,
                                            alpha=0.75, shrinkA=2, shrinkB=2))
                ax.text((supplier_x+dc_x)/2, (supplier_y[i]+dc_y[j])/2,
                        f"{q:.0f}", fontsize=7, color="#31516B", ha="center", va="center")
    # Outbound arrows.
    for j, dc in enumerate(DCS):
        for k, zone in enumerate(ZONES):
            q = baseline.outbound[(dc, zone)]
            if q > 0.5:
                ax.annotate("", xy=(zone_x-0.09, zone_y[k]), xytext=(dc_x+0.10, dc_y[j]),
                            arrowprops=dict(arrowstyle="->", color="#1B8A7A", lw=0.6 + q/180,
                                            alpha=0.78, shrinkA=2, shrinkB=2))
                ax.text((dc_x+zone_x)/2, (dc_y[j]+zone_y[k])/2,
                        f"{q:.0f}", fontsize=7, color="#12675D", ha="center", va="center")

    ax.text(supplier_x, 0.98, "SUPPLIERS", ha="center", weight="bold", color="#16324F")
    ax.text(dc_x, 0.98, "CANDIDATE DISTRIBUTION CENTRES", ha="center", weight="bold", color="#16324F")
    ax.text(zone_x, 0.98, "DEMAND ZONES", ha="center", weight="bold", color="#16324F")
    ax.text(0.5, 0.015, "Arrow labels show baseline pallet-equivalent flows; closed DCs receive no planned flow.",
            ha="center", fontsize=8, color="#566573")
    fig.tight_layout()
    fig.savefig(output_dir / "fig_network_architecture.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Baseline outbound flow heatmap.
    matrix = np.array([[baseline.outbound[(dc, z)] for z in ZONES] for dc in DCS])
    fig, ax = plt.subplots(figsize=(10.4, 4.6))
    image = ax.imshow(matrix, aspect="auto", cmap="Blues")
    ax.set_xticks(range(len(ZONES)), ZONES, rotation=20, ha="right")
    ax.set_yticks(range(len(DCS)), DCS)
    ax.set_title("Baseline outbound allocation by distribution centre and demand zone", pad=12, weight="bold")
    ax.set_xlabel("Demand zone")
    ax.set_ylabel("Distribution centre")
    for i in range(len(DCS)):
        for j in range(len(ZONES)):
            ax.text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max()*0.48 else "#16324F", fontsize=8)
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("Pallet-equivalent units per month")
    fig.tight_layout()
    fig.savefig(output_dir / "fig_outbound_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Objective cost decomposition for the baseline.
    components = {
        "Procurement": baseline.procurement_cost,
        "Inbound freight": baseline.inbound_freight_cost,
        "Outbound freight": baseline.outbound_freight_cost,
        "Handling": baseline.handling_cost,
        "Fixed DC cost": baseline.fixed_cost,
        "Time penalty": baseline.time_penalty,
    }
    labels = list(components.keys())
    values = np.array(list(components.values())) / 1_000_000
    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    bars = ax.barh(labels, values, color=["#24476B", "#4E79A7", "#59A5A0", "#84C3B5", "#E3A64B", "#D9795B"])
    ax.invert_yaxis()
    ax.set_xlabel("Cost contribution (million INR)")
    ax.set_title("Baseline objective-function cost components", weight="bold", pad=12)
    ax.grid(axis="x", alpha=0.22)
    for bar, value in zip(bars, values):
        ax.text(value + max(values)*0.015, bar.get_y()+bar.get_height()/2, f"{value:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_cost_decomposition.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Scenario cost vs delivery-time trade-off.
    scenario_names = list(results.keys())
    operating = np.array([results[n].operating_cost for n in scenario_names]) / 1_000_000
    avg_time = np.array([
        results[n].time_hours / sum(results[n].demand.values()) for n in scenario_names
    ])
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    markers = ["o", "s", "D", "^", "P"]
    for i, name in enumerate(scenario_names):
        ax.scatter(operating[i], avg_time[i], s=95, marker=markers[i % len(markers)],
                   edgecolor="#16324F", linewidth=0.7, label=name)
        if name == "Cost-first":
            offset = (-8, 17)
            align = "right"
        elif name == "Balanced baseline":
            offset = (12, -16)
            align = "left"
        else:
            offset = (7, 6)
            align = "left"
        ax.annotate(name, (operating[i], avg_time[i]), xytext=offset,
                    textcoords="offset points", fontsize=8, ha=align)
    ax.set_xlabel("Operating cost (million INR; excludes monetized time penalty)")
    ax.set_ylabel("Average outbound transit time (hours per pallet-equivalent unit)")
    ax.set_title("Scenario trade-off: operating cost versus average delivery time", weight="bold", pad=12)
    ax.grid(alpha=0.24)
    ax.legend(loc="best", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_scenario_tradeoff.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 5: Sensitivity of network design to the time-value parameter.
    time_values = [0, 20, 30, 60, 100, 150]
    sensitivity_rows = []
    for value in time_values:
        test = solve_scenario(Scenario(
            name=f"Time value {value}", time_value=float(value),
            sla_multiplier=1.0, demand_multiplier=1.0,
        ))
        sensitivity_rows.append({
            "Time Value (INR per pallet-hour)": value,
            "Open DCs": ", ".join(dc for dc, is_open in test.opened.items() if is_open),
            "Operating Cost (INR)": test.operating_cost,
            "Total Pallet-hours": test.time_hours,
            "Objective (INR)": test.objective_value,
        })
    pd.DataFrame(sensitivity_rows).to_csv(output_dir / "time_value_sensitivity.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.8, 4.7))
    ax.plot(time_values, [r["Total Pallet-hours"] for r in sensitivity_rows], marker="o", linewidth=2)
    ax.set_xlabel("Time value (INR per pallet-hour)")
    ax.set_ylabel("Total pallet-hours")
    ax.set_title("Sensitivity of network transit time to the time-value assumption", weight="bold", pad=12)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_time_value_sensitivity.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    output_dir = Path(__file__).resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)

    # Scenario definitions used in the report.
    scenarios = [
        Scenario(
            name="Cost-first",
            time_value=0.0,
            sla_multiplier=2.0,
            demand_multiplier=1.0,
        ),
        Scenario(
            name="Balanced baseline",
            time_value=BASELINE_TIME_VALUE,
            sla_multiplier=1.0,
            demand_multiplier=1.0,
        ),
        Scenario(
            name="Service-priority",
            time_value=BASELINE_TIME_VALUE,
            sla_multiplier=0.8,
            demand_multiplier=1.0,
        ),
        Scenario(
            name="Demand surge +15%",
            time_value=BASELINE_TIME_VALUE,
            sla_multiplier=1.0,
            demand_multiplier=1.15,
        ),
    ]

    results = {scenario.name: solve_scenario(scenario) for scenario in scenarios}
    save_solution_tables(results, output_dir)
    make_figures(results, output_dir)

    # A compact machine-readable run summary.
    summary = {
        name: {
            "open_dcs": [dc for dc, is_open in r.opened.items() if is_open],
            "monthly_demand": r.demand,
            "operating_cost_inr": r.operating_cost,
            "time_hours": r.time_hours,
            "time_penalty_inr": r.time_penalty,
            "objective_value_inr": r.objective_value,
            "average_delivery_hours": r.average_delivery_hours,
            "solver_status": r.solver_result.message,
            "mip_gap": getattr(r.solver_result, "mip_gap", None),
        }
        for name, r in results.items()
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nSUPPLY CHAIN NETWORK OPTIMIZATION - RUN SUMMARY")
    print("=" * 62)
    for name, result in results.items():
        open_dcs = [dc for dc, is_open in result.opened.items() if is_open]
        print(f"{name:22s} | DCs: {', '.join(open_dcs)}")
        print(
            f"  Operating cost: INR {result.operating_cost:,.0f} | "
            f"Pallet-hours: {result.time_hours:,.0f} | "
            f"Objective: INR {result.objective_value:,.0f}"
        )
    print(f"\nFiles saved to: {output_dir}")


if __name__ == "__main__":
    main()

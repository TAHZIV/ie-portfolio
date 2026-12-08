"""
Steel Transshipment Network Design Under Uncertainty
====================================================

Business question
-----------------
A steel distributor ships from 2 mills and 1 import port to 20 construction and
fabrication customers across the Midwest. Today every order ships direct.
Should some steel pass through regional hubs (cross-docks), where it arrives
consolidated by rail and leaves by local truck? If so, how many hubs, where,
and does the answer still hold when demand swings week to week? What does it
do to CO2?

What this script does
---------------------
1. Baseline: cost of shipping everything direct.
2. Deterministic design: mixed-integer program (MILP) that picks hubs using
   average demand.
3. Stochastic design: two-stage stochastic MILP. Stage 1 picks hubs once;
   stage 2 routes freight separately in each of 25 demand scenarios. The
   model minimizes hub cost + AVERAGE routing cost over the scenarios.
4. Out-of-sample test: freezes each design and re-routes freight in 300 NEW
   demand scenarios the models never saw. Reports average and worst-5% cost.
5. Cost vs number of hubs.
6. Cost-CO2 Pareto frontier (epsilon-constraint method): the cheapest network
   for each emissions cap, and the implied cost per ton of CO2 avoided.

All data is SIMULATED. City coordinates are approximate; demand, costs,
capacities and emission factors are assumptions in CONFIG. Change them and
rerun to test other scenarios.

Run:   python transshipment_model.py
Needs: numpy, pandas, scipy>=1.9 (uses the HiGHS solver via scipy.optimize.milp),
       matplotlib
"""

from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

HERE = Path(__file__).parent
DATA, RESULTS = HERE / "data", HERE / "results"
DATA.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
rng = np.random.default_rng(42)
T0 = time.time()

# ================================================================ CONFIG ====
SUPPLIERS = {                       # lat, lon, tons available per week
    "Gary, IN (mill)":       (41.60, -87.35, 2600),
    "Pittsburgh, PA (mill)": (40.44, -79.99, 1800),
    "Houston, TX (port)":    (29.76, -95.37, 1500),
}
HUBS = {                            # lat, lon, fixed $/week, capacity tons/week
    "Chicago, IL":      (41.88, -87.63, 11000, 1800),
    "St. Louis, MO":    (38.63, -90.20,  9000, 1800),
    "Indianapolis, IN": (39.77, -86.16,  8500, 1500),
    "Memphis, TN":      (35.15, -90.05,  8000, 1500),
    "Kansas City, MO":  (39.10, -94.58,  8500, 1500),
    "Columbus, OH":     (39.96, -83.00,  8500, 1500),
}
CUSTOMERS = {                       # lat, lon
    "Milwaukee, WI": (43.04, -87.91), "Madison, WI": (43.07, -89.40),
    "Peoria, IL": (40.69, -89.59), "Springfield, IL": (39.80, -89.65),
    "Champaign, IL": (40.12, -88.24), "Edwardsville, IL": (38.81, -89.95),
    "Evansville, IN": (37.97, -87.57), "Fort Wayne, IN": (41.08, -85.14),
    "Louisville, KY": (38.25, -85.76), "Lexington, KY": (38.04, -84.50),
    "Nashville, TN": (36.16, -86.78), "Little Rock, AR": (34.75, -92.29),
    "Des Moines, IA": (41.59, -93.62), "Omaha, NE": (41.26, -95.93),
    "Wichita, KS": (37.69, -97.34), "Tulsa, OK": (36.15, -95.99),
    "Cincinnati, OH": (39.10, -84.51), "Dayton, OH": (39.76, -84.19),
    "Detroit, MI": (42.33, -83.05), "Grand Rapids, MI": (42.96, -85.67),
}
DEMAND_RANGE = (80, 320)     # average tons/week per customer (drawn once)

ROAD_FACTOR = 1.20           # roads run ~20% longer than straight lines
# Freight cost, $ per ton-mile
COST_DIRECT = 0.19           # small direct truckloads, mill -> customer
COST_INBOUND = 0.055         # consolidated rail / full truck, mill -> hub
COST_OUTBOUND = 0.12         # local truck, hub -> customer
HANDLING = 4.00              # $ per ton to unload, sort and reload at a hub
SPOT_PENALTY = 350.0         # $ per ton bought on the spot market if we can't serve demand
# CO2, kg per ton-mile (illustrative assumptions)
CO2_DIRECT = 0.20            # partly empty trucks emit more per ton
CO2_INBOUND = 0.03           # rail-heavy consolidated moves
CO2_OUTBOUND = 0.16          # local truck
SPOT_CO2 = 100.0             # kg CO2 per spot-market ton (long-haul truck from a distant seller)

# Demand uncertainty: weekly demand = average x market shock x customer shock
MARKET_SIGMA = 0.12          # shared swing (construction season, prices)
CUSTOMER_SIGMA = 0.30        # customer-specific swing
N_TRAIN = 25                 # scenarios the stochastic model optimizes over
N_TEST = 300                 # fresh scenarios for the out-of-sample test
# ============================================================================


def miles(lat1, lon1, lat2, lon2):
    """Road miles: great-circle (haversine) distance times the road factor."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 3958.8 * 2 * np.arcsin(np.sqrt(a)) * ROAD_FACTOR


# ============================================================ data ==========
sup = pd.DataFrame([(k, *v) for k, v in SUPPLIERS.items()],
                   columns=["name", "lat", "lon", "capacity_tons"])
hub = pd.DataFrame([(k, *v) for k, v in HUBS.items()],
                   columns=["name", "lat", "lon", "fixed_cost", "capacity_tons"])
cus = pd.DataFrame([(k, *v) for k, v in CUSTOMERS.items()], columns=["name", "lat", "lon"])
cus["avg_demand_tons"] = rng.integers(*DEMAND_RANGE, size=len(cus))
S, H, C = len(sup), len(hub), len(cus)
mean_d = cus.avg_demand_tons.to_numpy(float)


def sample_demand(n):
    """n weekly demand scenarios (n x C). Lognormal shocks keep demand positive;
    the -sigma^2/2 term keeps each scenario's AVERAGE equal to the base demand."""
    market = rng.lognormal(-MARKET_SIGMA**2 / 2, MARKET_SIGMA, size=(n, 1))
    own = rng.lognormal(-CUSTOMER_SIGMA**2 / 2, CUSTOMER_SIGMA, size=(n, C))
    return np.round(mean_d * market * own)


train = sample_demand(N_TRAIN)
test = sample_demand(N_TEST)

d_sh = np.array([[miles(a.lat, a.lon, b.lat, b.lon) for b in hub.itertuples()] for a in sup.itertuples()])
d_hc = np.array([[miles(a.lat, a.lon, b.lat, b.lon) for b in cus.itertuples()] for a in hub.itertuples()])
d_sc = np.array([[miles(a.lat, a.lon, b.lat, b.lon) for b in cus.itertuples()] for a in sup.itertuples()])

lane_cost = [COST_INBOUND * d_sh, COST_OUTBOUND * d_hc + HANDLING, COST_DIRECT * d_sc]
lane_co2 = [CO2_INBOUND * d_sh, CO2_OUTBOUND * d_hc, CO2_DIRECT * d_sc]

sup.to_csv(DATA / "suppliers.csv", index=False)
hub.to_csv(DATA / "candidate_hubs.csv", index=False)
cus.to_csv(DATA / "customers.csv", index=False)
pd.DataFrame(train, columns=cus.name).to_csv(DATA / "demand_scenarios_train.csv", index=False)
pd.DataFrame(test, columns=cus.name).to_csv(DATA / "demand_scenarios_test.csv", index=False)

# ============================================================ model =========
# Variables: y[h] (open hub h?) once, then for every scenario k a block of
#   x[s,h] mill->hub tons, z[h,c] hub->customer tons, w[s,c] direct tons,
#   u[c] tons bought on the spot market (unmet demand).
B = S * H + H * C + S * C + C


def solve(demands, fixed_y=None, n_hubs=None, co2_cap=None, minimize="cost", allow_spot=True):
    """Build and solve the (two-stage) model for the given demand scenarios.

    demands : array (K x C). K=1 gives a deterministic model.
    fixed_y : 0/1 array to freeze which hubs are open (routing-only LP).
    n_hubs  : force exactly this many hubs open.
    co2_cap : cap on expected kg CO2 per week.
    minimize: "cost" or "co2".
    allow_spot: allow spot-market purchases (needed only when demand can exceed supply).
    """
    demands = np.atleast_2d(demands)
    K = len(demands)
    p = 1.0 / K                                    # each scenario equally likely
    N = H + K * B
    off = lambda k: H + k * B
    ix = lambda k, s, h: off(k) + s * H + h
    iz = lambda k, h, c: off(k) + S * H + h * C + c
    iw = lambda k, s, c: off(k) + S * H + H * C + s * C + c
    iu = lambda k, c: off(k) + S * H + H * C + S * C + c

    blk_cost = np.concatenate([m.ravel() for m in lane_cost] + [np.full(C, SPOT_PENALTY)])
    blk_co2 = np.concatenate([m.ravel() for m in lane_co2] + [np.full(C, SPOT_CO2)])
    cost = np.concatenate([hub.fixed_cost.to_numpy(float), np.tile(p * blk_cost, K)])
    co2 = np.concatenate([np.zeros(H), np.tile(p * blk_co2, K)])

    r, c_, v, lo, hi = [], [], [], [], []
    row = 0

    def add(entries, lower, upper):
        nonlocal row
        for j, val in entries:
            r.append(row); c_.append(j); v.append(val)
        lo.append(lower); hi.append(upper); row += 1

    for k in range(K):
        for s in range(S):     # mill capacity
            add([(ix(k, s, h), 1) for h in range(H)] + [(iw(k, s, c), 1) for c in range(C)],
                -np.inf, sup.capacity_tons[s])
        for c in range(C):     # meet demand (spot market fills any gap, at a penalty)
            add([(iz(k, h, c), 1) for h in range(H)] + [(iw(k, s, c), 1) for s in range(S)]
                + [(iu(k, c), 1)], demands[k, c], demands[k, c])
        for h in range(H):     # flow in = flow out at each hub
            add([(ix(k, s, h), 1) for s in range(S)] + [(iz(k, h, c), -1) for c in range(C)], 0, 0)
        for h in range(H):     # only open hubs carry freight, up to capacity
            add([(ix(k, s, h), 1) for s in range(S)] + [(h, -hub.capacity_tons[h])], -np.inf, 0)
    if n_hubs is not None:
        add([(h, 1) for h in range(H)], n_hubs, n_hubs)
    if co2_cap is not None:
        add([(j, co2[j]) for j in np.nonzero(co2)[0]], -np.inf, co2_cap)

    A = coo_matrix((v, (r, c_)), shape=(row, N)).tocsr()
    lb, ub = np.zeros(N), np.full(N, np.inf)
    ub[:H] = 1
    if fixed_y is not None:
        lb[:H] = ub[:H] = fixed_y
    if not allow_spot:
        for k in range(K):
            ub[iu(k, 0):iu(k, 0) + C] = 0
    integrality = np.zeros(N)
    if fixed_y is None:
        integrality[:H] = 1
    obj = cost if minimize == "cost" else co2 + 1e-6 * cost   # tiny cost term breaks ties
    res = milp(obj, constraints=LinearConstraint(A, lo, hi), integrality=integrality,
               bounds=Bounds(lb, ub), options={"mip_rel_gap": 1e-6})
    if not res.success:
        raise RuntimeError(res.message)
    xv = res.x
    blocks = xv[H:].reshape(K, B)
    return {
        "y": np.round(xv[:H]).astype(int),
        "cost": float(cost @ xv), "co2": float(co2 @ xv),
        "x": blocks[:, :S * H].reshape(K, S, H),
        "z": blocks[:, S * H:S * H + H * C].reshape(K, H, C),
        "w": blocks[:, S * H + H * C:S * H + H * C + S * C].reshape(K, S, C),
        "u": blocks[:, -C:],
    }


def components(sol):
    """Average weekly cost broken into parts (over the solution's scenarios)."""
    x, z, w, u = (sol[k].mean(axis=0) for k in ("x", "z", "w", "u"))
    tons = z.sum() + w.sum() + u.sum()
    return {
        "direct": (lane_cost[2] * w).sum(),
        "inbound": (lane_cost[0] * x).sum(),
        "outbound": (COST_OUTBOUND * d_hc * z).sum(),
        "handling": HANDLING * z.sum(),
        "hub_fixed": float(hub.fixed_cost.to_numpy() @ sol["y"]),
        "spot_market": SPOT_PENALTY * u.sum(),
        "total": sol["cost"], "co2_tons": sol["co2"] / 1000,
        "cost_per_ton": sol["cost"] / tons, "share_via_hubs": z.sum() / tons,
        "hubs_open": int(sol["y"].sum()),
    }


names = lambda y: ", ".join(hub.name[y == 1]) or "none"

# 1. Baseline and deterministic design (average demand)
direct = solve(mean_d, fixed_y=np.zeros(H))
det = solve(mean_d)
# 2. Two-stage stochastic design
sto = solve(train)
# Evaluate both designs on average demand for a like-for-like snapshot
det_avg, sto_avg = det, solve(mean_d, fixed_y=sto["y"])

# 3. Out-of-sample test: freeze each design, re-route freight in each new week
same_design = bool((det["y"] == sto["y"]).all())
designs = {"Direct only": np.zeros(H, int)}
if same_design:
    designs["Hub network (both models agree)"] = sto["y"]
else:
    designs["Deterministic design"] = det["y"]
    designs["Stochastic design"] = sto["y"]
oos = {name: np.array([solve(d, fixed_y=y)["cost"] for d in test]) for name, y in designs.items()}
oos_df = pd.DataFrame(oos)
oos_df.to_csv(RESULTS / "out_of_sample_weekly_costs.csv", index=False)
oos_stats = pd.DataFrame({
    "hubs": [names(y) for y in designs.values()],
    "avg_weekly_cost": oos_df.mean(), "p95_weekly_cost": oos_df.quantile(0.95),
    "worst_week": oos_df.max(), "std_dev": oos_df.std(),
}).round(0)
oos_stats.to_csv(RESULTS / "out_of_sample_summary.csv")

# Value of the stochastic solution, measured on the training scenarios
det_on_train = solve(train, fixed_y=det["y"])["cost"]
vss = det_on_train - sto["cost"]

# 3b. Disruption stress test: each open hub shut for a week (average demand)
outage = []
for h in np.nonzero(sto["y"])[0]:
    y_out = sto["y"].copy(); y_out[h] = 0
    c_out = solve(mean_d, fixed_y=y_out)["cost"]
    outage.append((hub.name[h], c_out, c_out / sto_avg["cost"] - 1))
outage = pd.DataFrame(outage, columns=["hub_shut_down", "weekly_cost", "increase_vs_normal"])
outage = outage.sort_values("increase_vs_normal", ascending=False)
outage.round(4).to_csv(RESULTS / "hub_outage_stress_test.csv", index=False)

# 4. Cost vs number of hubs (average demand)
curve = pd.DataFrame([(k, solve(mean_d, n_hubs=k)["cost"]) for k in range(H + 1)],
                     columns=["hubs_open", "weekly_cost"])
curve.round(0).to_csv(RESULTS / "cost_vs_hubs.csv", index=False)

# 5. Cost-CO2 Pareto frontier (epsilon-constraint on average demand)
greenest = solve(mean_d, minimize="co2", allow_spot=False)
co2_hi, co2_lo = det["co2"], greenest["co2"]
pareto = []
for cap in np.linspace(co2_hi, co2_lo, 9):
    s_ = solve(mean_d, co2_cap=cap * (1 + 1e-9), allow_spot=False)
    pareto.append((s_["co2"] / 1000, s_["cost"], int(s_["y"].sum()), names(s_["y"])))
pareto = pd.DataFrame(pareto, columns=["co2_tons_per_week", "weekly_cost", "hubs_open", "hubs"])
pareto = pareto.loc[~pareto.co2_tons_per_week.round(2).duplicated()].reset_index(drop=True)
pareto["co2_cut_vs_cost_optimal"] = 1 - pareto.co2_tons_per_week / pareto.co2_tons_per_week.iloc[0]
pareto["extra_cost_vs_cost_optimal"] = pareto.weekly_cost / pareto.weekly_cost.iloc[0] - 1
dc = pareto.weekly_cost.diff()
dco2 = -pareto.co2_tons_per_week.diff()
pareto["marginal_cost_per_ton_co2"] = (dc / dco2).round(1)
pareto.round(4).to_csv(RESULTS / "pareto_cost_co2.csv", index=False)

# Summary table (average demand)
summary = pd.DataFrame([components(direct), components(det_avg), components(sto_avg)],
                       index=["direct_only", "deterministic_design", "stochastic_design"]).round(3)
summary.to_csv(RESULTS / "summary_average_week.csv")

# Lanes used by the recommended (stochastic) design in an average week
lanes = []
for h in range(H):
    for s in range(S):
        if sto_avg["x"][0, s, h] > 0.5:
            lanes.append(("mill->hub", sup.name[s], hub.name[h], sto_avg["x"][0, s, h]))
    for c in range(C):
        if sto_avg["z"][0, h, c] > 0.5:
            lanes.append(("hub->customer", hub.name[h], cus.name[c], sto_avg["z"][0, h, c]))
for s in range(S):
    for c in range(C):
        if sto_avg["w"][0, s, c] > 0.5:
            lanes.append(("direct", sup.name[s], cus.name[c], sto_avg["w"][0, s, c]))
pd.DataFrame(lanes, columns=["type", "from", "to", "tons_per_week"]).round(1).to_csv(
    RESULTS / "recommended_lanes.csv", index=False)

# ============================================================ charts ========
NAVY, BLUE, LIGHT, RED, GREY = "#1f4e79", "#5b9bd5", "#9dc3e6", "#c00000", "#8c8c8c"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "text.parse_math": False})   # treat "$" as a dollar sign, not math
b_dir, b_sto = components(direct), components(sto_avg)
saving = b_dir["total"] - b_sto["total"]

# Map
pos = {**dict(zip(sup.name, zip(sup.lat, sup.lon))), **dict(zip(hub.name, zip(hub.lat, hub.lon))),
       **dict(zip(cus.name, zip(cus.lat, cus.lon)))}
fig, ax = plt.subplots(figsize=(9, 7))
for t, f, to, tons in lanes:
    (la1, lo1), (la2, lo2) = pos[f], pos[to]
    col, ls = {"mill->hub": (NAVY, "-"), "hub->customer": (BLUE, "-"), "direct": (RED, "--")}[t]
    ax.plot([lo1, lo2], [la1, la2], color=col, ls=ls, lw=0.5 + tons / 350, alpha=0.75, zorder=1)
ax.scatter(cus.lon, cus.lat, s=cus.avg_demand_tons / 1.6, c=GREY, label="Customer (size = demand)", zorder=2)
closed, opened = hub[sto["y"] == 0], hub[sto["y"] == 1]
ax.scatter(closed.lon, closed.lat, marker="s", s=70, facecolors="none", edgecolors=GREY, label="Candidate hub, not opened", zorder=3)
ax.scatter(opened.lon, opened.lat, marker="s", s=120, c=BLUE, edgecolors="k", label="Hub opened", zorder=4)
ax.scatter(sup.lon, sup.lat, marker="^", s=170, c=NAVY, edgecolors="k", label="Mill / port", zorder=5)
for r_ in opened.itertuples():
    ax.annotate(r_.name, (r_.lon, r_.lat), xytext=(6, 6), textcoords="offset points", fontsize=9, weight="bold")
for r_ in sup.itertuples():
    ax.annotate(r_.name, (r_.lon, r_.lat), xytext=(6, -13), textcoords="offset points", fontsize=8)
ax.plot([], [], color=NAVY, label="Mill to hub (rail, consolidated)")
ax.plot([], [], color=BLUE, label="Hub to customer (local truck)")
ax.plot([], [], color=RED, ls="--", label="Direct shipment")
ax.set_title(f"Recommended network: {b_sto['hubs_open']} hubs cut weekly freight cost "
             f"{saving / b_dir['total']:.0%} vs. shipping direct", loc="left")
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
ax.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.9)
ax.set_ylim(28.5, 45.5)
ax.grid(alpha=0.2)
fig.tight_layout(); fig.savefig(RESULTS / "1_network_map.png", dpi=160); plt.close(fig)

# Cost breakdown
parts = ["direct", "inbound", "outbound", "handling", "hub_fixed", "spot_market"]
labels = ["Direct shipping", "Mill to hub", "Hub to customer", "Hub handling", "Hub fixed cost", "Spot market"]
cols = [RED, NAVY, BLUE, LIGHT, GREY, "#ffc000"]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
left = np.zeros(2)
for p_, lab, col in zip(parts, labels, cols):
    vals = np.array([b_dir[p_], b_sto[p_]]) / 1000
    if vals.sum() < 0.01:
        continue
    ax.barh(["Direct only", "Recommended"], vals, left=left, color=col, label=lab)
    left += vals
for i, tot in enumerate([b_dir["total"], b_sto["total"]]):
    ax.text(tot / 1000 + 2, i, f"${tot / 1000:,.0f}k / week", va="center")
ax.set_xlim(0, b_dir["total"] / 1000 * 1.28)
ax.set_xlabel("Average weekly cost ($ thousands)")
ax.set_title("Hubs trade a fixed cost for much cheaper miles", loc="left")
ax.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25))
fig.tight_layout(); fig.savefig(RESULTS / "2_cost_breakdown.png", dpi=160); plt.close(fig)

# Out-of-sample distributions
fig, ax = plt.subplots(figsize=(7.5, 4))
order = list(oos_df.columns)
bp = ax.boxplot([oos_df[c] / 1000 for c in order], vert=False, tick_labels=order, widths=0.5,
                patch_artist=True, showfliers=True, flierprops={"markersize": 3, "alpha": 0.5},
                medianprops={"color": "black"})
for patch, col in zip(bp["boxes"], [RED, LIGHT, BLUE] if len(order) == 3 else [RED, BLUE]):
    patch.set_facecolor(col); patch.set_alpha(0.8)
x_txt = oos_df.max().max() / 1000 * 1.04
for i, c in enumerate(order, start=1):
    ax.text(x_txt, i, f"avg ${oos_df[c].mean() / 1000:,.0f}k\n95th pct ${oos_df[c].quantile(.95) / 1000:,.0f}k",
            va="center", fontsize=8.5)
ax.set_xlim(oos_df.min().min() / 1000 * 0.9, oos_df.max().max() / 1000 * 1.3)
wins = (oos_df.iloc[:, -1] < oos_df["Direct only"]).mean()
ax.set_xlabel("Weekly cost in 300 unseen demand scenarios ($ thousands)")
ax.set_title(f"The hub network was cheaper in {wins:.0%} of 300 unseen weeks", loc="left")
fig.tight_layout(); fig.savefig(RESULTS / "3_out_of_sample_test.png", dpi=160); plt.close(fig)

# Hub outage stress test
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.barh(outage.hub_shut_down, outage.increase_vs_normal * 100, color=BLUE)
for i, (v, c_) in enumerate(zip(outage.increase_vs_normal, outage.weekly_cost)):
    ax.text(v * 100 + 0.2, i, f"+{v:.1%}  (${c_ / 1000:,.0f}k)", va="center", fontsize=9)
gap = b_dir["total"] / sto_avg["cost"] - 1
ax.axvline(gap * 100, color=RED, ls="--", lw=1)
ax.text(gap * 100, len(outage) - 0.45, " direct-only cost", color=RED, fontsize=8.5, va="bottom")
ax.invert_yaxis()
ax.set_xlim(0, gap * 100 * 1.35)
ax.set_xlabel("Weekly cost increase if this hub shuts for a week (%)")
ax.set_title("Losing any one hub still beats shipping everything direct", loc="left")
fig.tight_layout(); fig.savefig(RESULTS / "6_hub_outage_stress_test.png", dpi=160); plt.close(fig)

# Cost vs hubs
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(curve.hubs_open, curve.weekly_cost / 1000, marker="o", color=NAVY)
kb = int(det["y"].sum())
ax.scatter([kb], [det["cost"] / 1000], s=160, facecolors="none", edgecolors=RED, lw=2, zorder=3)
ax.annotate(f"Lowest cost: {kb} hubs", (kb, det["cost"] / 1000), xytext=(8, 14), textcoords="offset points", color=RED)
ax.set_xlabel("Number of hubs opened"); ax.set_ylabel("Weekly cost ($ thousands)")
ax.set_title("Each extra hub saves less, until fixed cost wins", loc="left")
ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(RESULTS / "4_cost_vs_hubs.png", dpi=160); plt.close(fig)

# Pareto frontier
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(pareto.co2_tons_per_week, pareto.weekly_cost / 1000, marker="o", color=NAVY)
ax.scatter([b_dir["co2_tons"]], [b_dir["total"] / 1000], marker="X", s=120, color=RED, zorder=3)
ax.annotate("Direct only (today)", (b_dir["co2_tons"], b_dir["total"] / 1000), xytext=(-10, -16),
            textcoords="offset points", ha="right", color=RED, fontsize=9)
first, last = pareto.iloc[0], pareto.iloc[-1]
ax.annotate("Cheapest network", (first.co2_tons_per_week, first.weekly_cost / 1000), xytext=(10, 6),
            textcoords="offset points", fontsize=9)
ax.annotate(f"Greenest: {last.co2_cut_vs_cost_optimal:.0%} less CO2\nfor {last.extra_cost_vs_cost_optimal:.1%} more cost",
            (last.co2_tons_per_week, last.weekly_cost / 1000), xytext=(10, 4), textcoords="offset points", fontsize=9)
ax.set_xlabel("CO2 emitted (tons per week)"); ax.set_ylabel("Weekly cost ($ thousands)")
ax.set_title("Cost vs. CO2: the efficient frontier", loc="left")
ax.grid(alpha=0.25)
ax.set_xlim(last.co2_tons_per_week * 0.85, b_dir["co2_tons"] * 1.08)
ax.set_ylim(first.weekly_cost / 1000 * 0.97, b_dir["total"] / 1000 * 1.03)
fig.tight_layout(); fig.savefig(RESULTS / "5_pareto_cost_co2.png", dpi=160); plt.close(fig)

# ============================================================ report ========
print("=== Steel transshipment network design (simulated data) ===")
print(f"Average demand: {mean_d.sum():,.0f} tons/week, {C} customers, {S} supply points, {H} candidate hubs")
print(f"Direct only           : ${b_dir['total']:>10,.0f}/week  CO2 {b_dir['co2_tons']:.0f} t/week")
print(f"Deterministic design  : ${det['cost']:>10,.0f}/week  hubs: {names(det['y'])}")
print(f"Stochastic design     : ${b_sto['total']:>10,.0f}/week  hubs: {names(sto['y'])}  (avg week)")
print(f"Saving vs direct      : ${saving:,.0f}/week = {saving / b_dir['total']:.1%} (~${saving * 52 / 1e6:.2f}M/yr)")
print(f"CO2 cut vs direct     : {1 - b_sto['co2_tons'] / b_dir['co2_tons']:.0%}")
print(f"Value of stochastic solution (training scenarios): ${vss:,.0f}/week")
print("\nOut-of-sample test (300 unseen weeks):")
print(oos_stats.to_string())
print("Models agree on hubs:", same_design)
print("\nHub outage stress test:")
print(outage.round(4).to_string(index=False))
print("\nCost vs number of hubs:")
print(curve.round(0).to_string(index=False))
print("\nCost-CO2 frontier:")
print(pareto[["co2_tons_per_week", "weekly_cost", "hubs_open", "co2_cut_vs_cost_optimal",
              "extra_cost_vs_cost_optimal", "marginal_cost_per_ton_co2"]].round(3).to_string(index=False))
print(f"\nRuntime: {time.time() - T0:.1f}s")

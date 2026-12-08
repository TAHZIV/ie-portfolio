"""
AI Data Center Spare Parts: Fleet-Aware Forecasting and Inventory Policy
=======================================================================

Business question
-----------------
An AI company runs GPU server clusters in three data centers and keeps adding
new clusters. Parts fail (GPU modules, power supplies, fans, network cards...).
Every failed part leaves a server idle until a spare arrives, and an idle GPU
server wastes about $500 of compute a day. But spares are expensive to hold:
one GPU module costs $25,000. How should we forecast part failures, how many
spares should each site hold, and should sites share one central pool?

What this script does
---------------------
1. Simulates 2 years of weekly failures for 8 parts x 3 sites. Failures grow
   with the installed base, and brand-new hardware fails more often in its
   first weeks ("infant mortality").
2. Compares four forecasts on the last 26 weeks (held out):
   moving average, exponential smoothing, Croston (built for spare parts with
   many zero weeks) and a FLEET-AWARE model that uses the known deployment
   schedule and hardware age.
3. Sets inventory with an order-up-to policy and tests four strategies in a
   Monte Carlo simulation (500 runs of the 26 test weeks):
     A. 95% service everywhere, exponential-smoothing forecast (common default)
     B. 95% service everywhere, fleet-aware forecast
     C. Service level set per part by the newsvendor critical ratio
     D. C plus one shared spare pool for all three sites (risk pooling)

All data is SIMULATED; parts, failure rates, prices and lead times are
illustrative assumptions in CONFIG.

Run:   python spare_parts_model.py
Needs: numpy, pandas, scipy, matplotlib
"""

from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).parent
DATA, RESULTS = HERE / "data", HERE / "results"
DATA.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
rng = np.random.default_rng(11)
T0 = time.time()

# ================================================================ CONFIG ====
WEEKS, TEST = 104, 26                    # 2 years; last 26 weeks held out
SITES = ["DC-North", "DC-Central", "DC-South"]
START_SERVERS = {"DC-North": 3000, "DC-Central": 2000, "DC-South": 1200}
DEPLOYMENTS = [                          # (week, site, new GPU servers)
    (14, "DC-North", 800), (30, "DC-South", 1000), (47, "DC-Central", 900),
    (63, "DC-North", 1200), (80, "DC-South", 1200), (88, "DC-Central", 1000),
    (96, "DC-North", 1500),
]
# part: (units per server, annual failure rate, unit cost $, lead time weeks)
PARTS = {
    "GPU module":         (8, 0.025, 25000, 6),
    "NVLink switch tray": (1, 0.015, 8000, 8),
    "Power supply":       (4, 0.015, 600, 3),
    "Fan module":         (6, 0.020, 120, 2),
    "400G network card":  (4, 0.010, 1200, 4),
    "NVMe SSD":           (2, 0.012, 400, 2),
    "Memory DIMM":        (32, 0.003, 250, 2),
    "Coolant pump":       (1, 0.030, 900, 4),
}
INFANT_WEEKS, INFANT_MULT = 8, 3.0       # new hardware fails 3x as often for 8 weeks
DOWNTIME_PER_DAY = 500.0                 # $ of idle GPU compute per server-day
HOLDING_RATE = 0.25                      # annual holding cost, share of unit cost
POOL_DELAY_DAYS = 1.0                    # extra downtime when a spare ships from the pool
N_REPS = 500                             # Monte Carlo runs of the test period
# ============================================================================

P = list(PARTS)
NP_, NS = len(P), len(SITES)

# ============================================================ 1. simulate ====
# Installed servers per site per week, split into "new" (< 8 weeks) and mature
new_srv = np.zeros((WEEKS, NS))
for wk, site, n in DEPLOYMENTS:
    new_srv[wk:wk + INFANT_WEEKS, SITES.index(site)] += n
total_srv = np.tile([START_SERVERS[s] for s in SITES], (WEEKS, 1)).astype(float)
for wk, site, n in DEPLOYMENTS:
    total_srv[wk:, SITES.index(site)] += n
mature_srv = total_srv - new_srv

# Expected weekly failures = units x weekly failure rate x (3 if new)
upp = np.array([PARTS[p][0] for p in P])
afr = np.array([PARTS[p][1] for p in P])
cost = np.array([PARTS[p][2] for p in P])
lead = np.array([PARTS[p][3] for p in P])
weekly_rate = afr / 52
# shape (weeks, parts, sites)
lam = (mature_srv[:, None, :] + INFANT_MULT * new_srv[:, None, :]) * upp[None, :, None] * weekly_rate[None, :, None]
fail = rng.poisson(lam)

rows = []
for w in range(WEEKS):
    for j, p in enumerate(P):
        for k, s in enumerate(SITES):
            rows.append((w, s, p, int(total_srv[w, k]), int(new_srv[w, k]), fail[w, j, k]))
pd.DataFrame(rows, columns=["week", "site", "part", "servers", "new_servers", "failures"]).to_csv(
    DATA / "weekly_failures.csv", index=False)
pd.DataFrame(DEPLOYMENTS, columns=["week", "site", "new_servers"]).to_csv(DATA / "deployment_schedule.csv", index=False)
pd.DataFrame([(p, *v) for p, v in PARTS.items()],
             columns=["part", "units_per_server", "annual_failure_rate", "unit_cost", "lead_time_weeks"]).to_csv(
    DATA / "parts.csv", index=False)

train, test = slice(0, WEEKS - TEST), slice(WEEKS - TEST, WEEKS)
tr_w = WEEKS - TEST


# ============================================================ 2. forecasts ===
def moving_average(y, n=8):
    """Forecast for each week = average of the previous n weeks."""
    f = np.full(len(y), np.nan)
    for t in range(n, len(y)):
        f[t] = y[t - n:t].mean()
    return f


def exp_smoothing(y, alpha=0.2):
    """Simple exponential smoothing: new level = alpha x actual + (1-alpha) x old level."""
    f = np.full(len(y), np.nan)
    level = y[:8].mean()
    for t in range(len(y)):
        f[t] = level
        level = alpha * y[t] + (1 - alpha) * level
    return f


def croston(y, alpha=0.1):
    """Croston's method for intermittent demand: smooth the SIZE of non-zero
    demands and the GAP between them separately; forecast = size / gap."""
    f = np.full(len(y), np.nan)
    nz = np.nonzero(y[:16])[0]
    size = y[nz].mean() if len(nz) else 1.0
    gap = 16 / max(len(nz), 1)
    since = 1
    for t in range(len(y)):
        f[t] = size / gap
        if y[t] > 0:
            size = alpha * y[t] + (1 - alpha) * size
            gap = alpha * since + (1 - alpha) * gap
            since = 1
        else:
            since += 1
    return f


def fleet_aware(y, mature, new, train_weeks):
    """Failures = a x mature units + b x new units (least squares, no intercept,
    fitted on training weeks only). The deployment plan is known ahead of time,
    so future installed base, and therefore future failures, can be projected."""
    X = np.column_stack([mature, new])[:train_weeks]
    coef, *_ = np.linalg.lstsq(X, y[:train_weeks], rcond=None)
    coef = np.maximum(coef, 0)
    return np.column_stack([mature, new]) @ coef


methods = ["Moving average", "Exponential smoothing", "Croston", "Fleet-aware"]
fc = {m: np.zeros((WEEKS, NP_, NS)) for m in methods}
for j in range(NP_):
    for k in range(NS):
        y = fail[:, j, k].astype(float)
        units_m = mature_srv[:, k] * upp[j]
        units_n = new_srv[:, k] * upp[j]
        fc["Moving average"][:, j, k] = moving_average(y)
        fc["Exponential smoothing"][:, j, k] = exp_smoothing(y)
        fc["Croston"][:, j, k] = croston(y)
        fc["Fleet-aware"][:, j, k] = fleet_aware(y, units_m, units_n, tr_w)

# Two yardsticks: error vs ACTUAL failures (includes pure luck: Poisson noise no
# model can predict) and error vs the TRUE expected failure rate (forecast skill only).
acc = []
for m in methods:
    for j, p in enumerate(P):
        a = fail[test, j, :].astype(float)
        true = lam[test, j, :]
        e = fc[m][test, j, :] - a
        e_true = fc[m][test, j, :] - true
        acc.append((m, p, np.abs(e).sum() / max(a.sum(), 1), np.abs(e_true).sum() / true.sum(),
                    e.sum() / max(a.sum(), 1)))
acc = pd.DataFrame(acc, columns=["method", "part", "wape_vs_actual", "error_vs_true_rate", "bias"])
acc_tot = acc.groupby("method").agg(wape_vs_actual=("wape_vs_actual", "mean"),
                                    error_vs_true_rate=("error_vs_true_rate", "mean"),
                                    bias=("bias", "mean")).reindex(methods)
acc.round(4).to_csv(RESULTS / "forecast_accuracy_by_part.csv", index=False)
acc_tot.round(4).to_csv(RESULTS / "forecast_accuracy_summary.csv")

# ============================================================ 3. inventory ===
# Order-up-to (base-stock) policy, reviewed weekly:
#   S = expected failures over (lead time + 1 week) + z x sigma x sqrt(lead time + 1)
# sigma = std of one-week forecast errors on the TRAINING weeks.
crit_ratio = DOWNTIME_PER_DAY * 7 / (DOWNTIME_PER_DAY * 7 + cost * HOLDING_RATE / 52)
opt_service = np.clip(crit_ratio, 0.80, 0.999)


def sigma_err(m, j, k=None):
    f = fc[m][8:tr_w, j] if k is None else fc[m][8:tr_w, j, k]
    a = fail[8:tr_w, j] if k is None else fail[8:tr_w, j, k]
    if k is None:
        f, a = f.sum(axis=1), a.sum(axis=1)
    return max(np.std(a - f), 0.5)


def run_policy(method, service, pooled=False):
    """Monte Carlo of the 26 test weeks. Returns average holding cost, downtime
    cost and fill rate per part (totals over sites)."""
    out = []
    for j in range(NP_):
        L = lead[j]
        groups = [list(range(NS))] if pooled else [[k] for k in range(NS)]
        hold = down = filled = demanded = 0.0
        for g in groups:
            z = norm.ppf(service[j])
            sig = sigma_err(method, j) if pooled else sigma_err(method, j, g[0])
            f_all = fc[method][:, j, g].sum(axis=1)
            lam_g = lam[:, j, g].sum(axis=1)
            # base-stock level each week, using the forecast for the next L+1 weeks
            def S_at(t):
                window = f_all[t:t + L + 1]
                if len(window) < L + 1:                      # beyond the data, repeat last forecast
                    window = np.concatenate([window, np.full(L + 1 - len(window), f_all[-1])])
                return np.ceil(window.sum() + z * sig * np.sqrt(L + 1))
            onhand = np.full(N_REPS, S_at(tr_w))
            pipeline = np.zeros((L + 1, N_REPS))             # orders arriving in 0..L weeks
            backlog = np.zeros(N_REPS)
            for t in range(tr_w, WEEKS):
                onhand += pipeline[0]; pipeline = np.roll(pipeline, -1, axis=0); pipeline[-1] = 0
                d = rng.poisson(lam_g[t], N_REPS)            # fresh failures each run
                need = d + backlog
                served = np.minimum(onhand, need)
                onhand -= served
                backlog = need - served
                demanded += d.sum(); filled += np.minimum(served, d).sum()
                # downtime: each part still missing at week end idles a server 7 days;
                # in a shared pool every failure also waits for a 1-day shipment
                down += (backlog.sum() * 7 + (served.sum() * POOL_DELAY_DAYS if pooled else 0)) * DOWNTIME_PER_DAY
                hold += onhand.sum() * cost[j] * HOLDING_RATE / 52
                position = onhand + pipeline.sum(axis=0) - backlog
                pipeline[L - 1 if L >= 1 else 0] += np.maximum(S_at(t + 1) - position, 0)
        out.append((P[j], hold / N_REPS, down / N_REPS, filled / max(demanded, 1)))
    return pd.DataFrame(out, columns=["part", "holding_cost", "downtime_cost", "fill_rate"])


uniform95 = np.full(NP_, 0.95)
strategies = {
    "A. 95% everywhere, smoothing forecast": run_policy("Exponential smoothing", uniform95),
    "B. 95% everywhere, fleet-aware forecast": run_policy("Fleet-aware", uniform95),
    "C. Per-part service levels, fleet-aware": run_policy("Fleet-aware", opt_service),
    "D. C + one shared pool": run_policy("Fleet-aware", opt_service, pooled=True),
}
summ = pd.DataFrame({
    name: {"holding_cost": df.holding_cost.sum(), "downtime_cost": df.downtime_cost.sum(),
           "total_cost": df.holding_cost.sum() + df.downtime_cost.sum(),
           "fill_rate": np.average(df.fill_rate, weights=lam[test].sum(axis=(0, 2)))}
    for name, df in strategies.items()}).T
summ.round(3).to_csv(RESULTS / "strategy_comparison_26_weeks.csv")
per_part = pd.concat({n: d.set_index("part") for n, d in strategies.items()}, axis=1)
per_part.round(3).to_csv(RESULTS / "strategy_by_part.csv")
svc_df = pd.DataFrame({"part": P, "unit_cost": cost, "lead_time_weeks": lead,
                       "critical_ratio": crit_ratio, "service_level_used": opt_service})
svc_df.round(4).to_csv(RESULTS / "service_level_by_part.csv", index=False)

# Safety stock value: separate sites vs one pool (risk pooling)
ss = []
for j, p in enumerate(P):
    z = norm.ppf(opt_service[j]); L = lead[j]
    sep = sum(z * sigma_err("Fleet-aware", j, k) * np.sqrt(L + 1) for k in range(NS))
    pool = z * sigma_err("Fleet-aware", j) * np.sqrt(L + 1)
    ss.append((p, sep, pool, sep * cost[j], pool * cost[j]))
ss = pd.DataFrame(ss, columns=["part", "safety_units_separate", "safety_units_pooled", "value_separate", "value_pooled"])
# Break-even: pooling saves holding cost but every failure waits for a shipment.
# Pooling pays only if the shipment takes less than this many hours.
fails_test = lam[test].sum(axis=(0, 2))
ss["holding_saved_26wk"] = (ss.value_separate - ss.value_pooled) * HOLDING_RATE * TEST / 52
ss["breakeven_delay_hours"] = ss.holding_saved_26wk / (fails_test * DOWNTIME_PER_DAY / 24)
ss.round(2).to_csv(RESULTS / "safety_stock_pooling.csv", index=False)

# ============================================================ charts ========
NAVY, BLUE, LIGHT, RED, GREY, GOLD = "#1f4e79", "#5b9bd5", "#9dc3e6", "#c00000", "#8c8c8c", "#bf9000"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "text.parse_math": False})
gi = P.index("GPU module")
wk = np.arange(WEEKS)

# Chart 1: installed base and GPU failures
fig, ax1 = plt.subplots(figsize=(9, 4))
ax1.bar(wk, fail[:, gi, :].sum(axis=1), color=LIGHT, label="GPU module failures (all sites)")
ax1.set_xlabel("Week"); ax1.set_ylabel("GPU failures per week")
ax2 = ax1.twinx()
ax2.plot(wk, total_srv.sum(axis=1), color=NAVY, lw=2, label="Installed GPU servers")
ax2.set_ylabel("Installed GPU servers", color=NAVY); ax2.spines["right"].set_visible(True)
for w_, s_, n_ in DEPLOYMENTS:
    ax1.axvline(w_, color=GREY, ls=":", lw=0.8)
ax1.axvspan(tr_w - 0.5, WEEKS - 0.5, color=GOLD, alpha=0.08)
ax1.text(tr_w + 1, ax1.get_ylim()[1] * 0.93, "test period", color=GOLD, fontsize=9)
ax1.set_title("Every new cluster brings a burst of early failures", loc="left")
h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(RESULTS / "1_failures_and_installed_base.png", dpi=160); plt.close(fig)

# Chart 2: forecast vs actual, GPU, test period, all sites
fig, ax = plt.subplots(figsize=(9, 3.8))
tw = wk[test]
ax.bar(tw, fail[test, gi, :].sum(axis=1), color=LIGHT, label="Actual failures")
cols = {"Moving average": GREY, "Exponential smoothing": GOLD, "Croston": BLUE, "Fleet-aware": RED}
for m in methods:
    ax.plot(tw, fc[m][test, gi, :].sum(axis=1), color=cols[m], lw=2 if m == "Fleet-aware" else 1.2, label=m)
for w_, s_, n_ in DEPLOYMENTS:
    if w_ >= tr_w:
        ax.axvline(w_, color=GREY, ls=":", lw=0.8)
        ax.text(w_ + 0.2, ax.get_ylim()[1] * 0.95, f"+{n_:,} servers", fontsize=8, color=GREY, va="top")
ax.set_xlabel("Week"); ax.set_ylabel("GPU failures per week")
ax.set_title("Only the fleet-aware forecast sees the next deployment coming", loc="left")
ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
fig.tight_layout(); fig.savefig(RESULTS / "2_gpu_forecast_vs_actual.png", dpi=160); plt.close(fig)

# Chart 3: forecast error by method (two yardsticks)
fig, ax = plt.subplots(figsize=(7.5, 4))
yy = np.arange(len(methods))
ax.barh(yy - 0.2, acc_tot.error_vs_true_rate * 100, height=0.38, color=[cols[m] for m in methods], label="vs true failure rate (skill)")
ax.barh(yy + 0.2, acc_tot.wape_vs_actual * 100, height=0.38, color=LIGHT, label="vs actual failures (skill + luck)")
for i, (v1, v2) in enumerate(zip(acc_tot.error_vs_true_rate, acc_tot.wape_vs_actual)):
    ax.text(v1 * 100 + 0.5, i - 0.2, f"{v1:.1%}", va="center", fontsize=8.5)
    ax.text(v2 * 100 + 0.5, i + 0.2, f"{v2:.1%}", va="center", fontsize=8.5, color=GREY)
ax.set_yticks(yy, methods); ax.invert_yaxis()
ax.set_xlim(0, acc_tot.wape_vs_actual.max() * 100 * 1.2)
ax.set_xlabel("Average weekly forecast error across 8 parts, test weeks (%)")
ax.set_title("Fleet-aware forecasting has the most skill", loc="left")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=RED, label="vs true failure rate (forecast skill)"),
                   Patch(color=LIGHT, label="vs actual failures (skill + random luck)")],
          frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
fig.tight_layout(); fig.savefig(RESULTS / "3_forecast_error_by_method.png", dpi=160); plt.close(fig)

# Chart 4: strategy cost (pooling shown separately: its delay cost dwarfs the rest)
fig, ax = plt.subplots(figsize=(8, 3.4))
names = [n for n in summ.index if not n.startswith("D.")]
summ_c = summ.loc[names]
ax.barh(names, summ_c.holding_cost / 1000, color=BLUE, label="Holding spares")
ax.barh(names, summ_c.downtime_cost / 1000, left=summ_c.holding_cost / 1000, color=RED, label="Idle-server downtime")
for i, (tc, fr) in enumerate(zip(summ_c.total_cost, summ_c.fill_rate)):
    ax.text(tc / 1000 + summ_c.total_cost.max() / 1000 * 0.01, i, f"${tc / 1000:,.0f}k · fill {fr:.1%}", va="center", fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0, summ_c.total_cost.max() / 1000 * 1.35)
ax.set_xlabel("Expected cost over 26 weeks ($ thousands, 500 simulated runs)")
ax.set_title("Smarter forecasts and per-part targets cut total cost", loc="left")
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(RESULTS / "4_strategy_cost.png", dpi=160); plt.close(fig)

# Chart 5: service level by part
fig, ax = plt.subplots(figsize=(7.5, 3.6))
order = np.argsort(cost)
ax.barh([P[i] for i in order], [opt_service[i] * 100 for i in order], color=NAVY)
for n_, i in enumerate(order):
    ax.text(opt_service[i] * 100 + 0.05, n_, f"{opt_service[i]:.1%}  (${cost[i]:,})", va="center", fontsize=8.5)
ax.set_xlim(min(opt_service) * 100 - 1, 100.6)
ax.set_xlabel("Target chance of having a spare when a part fails (%)")
ax.set_title("Cheap parts get near-certain availability; GPUs get a little less", loc="left")
fig.tight_layout(); fig.savefig(RESULTS / "5_service_level_by_part.png", dpi=160); plt.close(fig)

# Chart 6: pooling break-even
fig, ax = plt.subplots(figsize=(7.5, 3.6))
o = ss.sort_values("breakeven_delay_hours", ascending=True)
ax.barh(o.part, o.breakeven_delay_hours, color=[NAVY if v >= 1 else LIGHT for v in o.breakeven_delay_hours])
for i, v in enumerate(o.breakeven_delay_hours):
    ax.text(v + 0.04, i, f"{v * 60:.0f} min" if v < 1 else f"{v:.1f} h", va="center", fontsize=8.5)
ax.set_xlim(0, o.breakeven_delay_hours.max() * 1.25)
ax.set_xlabel("Longest shipping time at which a shared pool still pays off (hours)")
ax.set_title("Sharing spares pays only for GPUs and switch trays, within 2-3 hours", loc="left")
fig.tight_layout(); fig.savefig(RESULTS / "6_pooling_breakeven.png", dpi=160); plt.close(fig)

# ============================================================ report ========
print("=== AI data center spare parts (simulated) ===")
print(f"Failures simulated: {fail.sum():,} over {WEEKS} weeks; GPU servers {total_srv[0].sum():,.0f} -> {total_srv[-1].sum():,.0f}")
print("\nForecast accuracy (test weeks):")
print(acc_tot.round(4).to_string())
print("\nService levels by part:")
print(svc_df.round(4).to_string(index=False))
print("\nStrategies (26 test weeks, 500 runs):")
print(summ.round(3).to_string())
print("\nSafety stock, separate vs pooled:")
print(ss.round(1).to_string(index=False))
print(f"Pooled safety stock value: ${ss.value_pooled.sum():,.0f} vs separate ${ss.value_separate.sum():,.0f}")
print(f"\nRuntime: {time.time() - T0:.1f}s")

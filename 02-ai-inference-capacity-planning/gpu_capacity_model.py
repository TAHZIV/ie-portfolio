"""
AI Inference Capacity Planning and Autoscaling for an LLM GPU Fleet
===================================================================

Business question
-----------------
A company serves a large language model (LLM) to users from a fleet of GPUs.
Traffic swings through the day, and every idle GPU-hour costs money, while
too few GPUs make users wait. How many GPUs do we need each hour, how big
should each GPU's batch be, and what control policy keeps latency within the
service-level agreement (SLA) at the lowest cost?

Service-level agreement (SLA)
-----------------------------
* Time to first token (TTFT): 95% of requests start answering within 2.0 s.
* Streaming speed: every user gets at least 20 tokens per second.

What this script does
---------------------
1. Batch-size trade-off: bigger batches serve more users per GPU but slow
   each user's stream. Pick the largest batch that still meets 20 tokens/s.
2. Queueing model: Erlang C (M/M/c) formula for how many GPUs each hour
   needs, validated against a discrete-event simulation (M/G/c reality).
3. Autoscaling plan: integer program that picks GPUs per hour to cover the
   forecast at minimum cost, with ramp limits (GPUs take time to load the model).
4. Full-day simulation (about 2 million requests) comparing four control policies:
   Static (sized for peak), Reactive (scales on live utilization, 10-minute
   warm-up), Predictive (follows the optimized plan), and Hybrid (plan +
   reactive top-up). The day includes forecast error and a surprise traffic spike.

All numbers are SIMULATED, using illustrative assumptions in CONFIG
(token counts, GPU speed, price). The methods are what matter.

Run:   python gpu_capacity_model.py
Needs: numpy, pandas, scipy>=1.9, matplotlib
"""

from collections import deque
from heapq import heappop, heappush
from math import ceil, exp
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = Path(__file__).parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
rng = np.random.default_rng(7)
T_START = time.time()

# ================================================================ CONFIG ====
PEAK_RPS = 40.0            # forecast peak traffic, requests per second
PROMPT_MEAN, PROMPT_CV = 800, 0.8     # prompt (input) tokens: mean, coefficient of variation
OUTPUT_MEAN, OUTPUT_CV = 200, 0.9     # generated (output) tokens
PREFILL_TPS = 6000         # prompt tokens a GPU reads per second for one request
STEP_BASE = 0.012          # seconds per decode step with a batch of 1
STEP_PER_SEQ = 0.0009      # extra seconds per step for each additional request in the batch
SLA_TTFT = 2.0             # seconds, measured at the 95th percentile
SLA_TPS = 20.0             # minimum tokens per second per user
GPU_HOUR_COST = 3.00       # $ per GPU-hour (illustrative cloud price)
MIN_GPUS = 3               # always keep a few for redundancy
RAMP_UP, RAMP_DOWN = 4, 3  # max GPUs added / removed per hour in the plan
WARMUP_S = 900             # seconds for a new GPU to start and load the model weights
PLAN_BUFFER = 1.08         # plan for 8% more traffic than forecast
CONTROL_EVERY_S = 60       # reactive controller checks every minute
LOG_EVERY_S = 300          # results are logged in 5-minute windows
TARGET_UTIL = 0.80         # reactive controller aims to keep GPUs 80% busy
MAX_ADD_PER_TICK = 4       # most GPUs the controller requests in one check
SPIKE = (17.0, 17.5, 1.6)  # surprise: 17:00-17:30 traffic runs 1.6x forecast
HOURLY_NOISE = 0.07        # actual vs forecast, lognormal sigma per hour
# ============================================================================


def step_time(b):
    """Seconds per decode step when b requests share the GPU. Every request in
    the batch gets one new token per step, so per-user speed = 1 / step_time."""
    return STEP_BASE + STEP_PER_SEQ * b


def lognormal(mean, cv, n):
    s = np.sqrt(np.log(1 + cv**2))
    return rng.lognormal(np.log(mean) - s**2 / 2, s, n)


def _shape(h):
    sig = lambda x: 1 / (1 + np.exp(-x))
    work = sig((h - 9.0) / 0.12) * (1 - sig((h - 18.0) / 0.5))      # work day: sharp 9:00 jump
    return (0.22 + 0.38 * work + 0.30 * np.exp(-((h - 14) / 2.2) ** 2)
            + 0.30 * np.exp(-((h - 20.5) / 1.6) ** 2))


_GMAX = _shape(np.linspace(0, 24, 4801)).max()


def forecast_rate(hour):
    """Forecast requests/second at a given hour (0-24): quiet night, a sharp
    jump when the work day starts at 9:00, an afternoon peak and an evening
    peak. Scaled so the maximum equals PEAK_RPS."""
    return PEAK_RPS * _shape(np.asarray(hour, float)) / _GMAX


MEAN_PREFILL = PROMPT_MEAN / PREFILL_TPS


def mean_service(b):
    """Average seconds a request occupies a batch slot: read the prompt, then generate."""
    return MEAN_PREFILL + OUTPUT_MEAN * step_time(b)


# ---------------------------------------------------------- Erlang C -------
def erlang_c(c, a):
    """Probability an arriving request must wait (M/M/c queue).
    c = number of slots, a = offered load = arrival rate x mean service time.
    Uses the numerically stable Erlang B recursion."""
    if a >= c:
        return 1.0
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    return c * b / (c - a * (1 - b))


def p_wait_exceeds(t, c, a, es):
    """P(wait > t) in an M/M/c queue: Erlang C x exponential tail."""
    if a >= c:
        return 1.0
    return erlang_c(c, a) * exp(-(c - a) * t / es)


def gpus_needed(rps, b, wait_budget=SLA_TTFT - 0.5, target=0.05):
    """Fewest GPUs so that at most 5% of requests wait longer than the budget
    (2.0 s SLA minus 0.5 s reserved for reading the prompt)."""
    es = mean_service(b)
    a = rps * es
    n = max(MIN_GPUS, int(a // b))
    while p_wait_exceeds(wait_budget, n * b, a, es) > target:
        n += 1
    return n


# ---------------------------------------------------------- traffic --------
def make_traffic(hours=24, actual=True):
    """Arrival times (s) for a day, minute by minute. Actual traffic = forecast
    x hourly noise x surprise spike."""
    minutes = np.arange(hours * 60)
    h = minutes / 60
    rate = forecast_rate(h)
    if actual:
        noise = rng.lognormal(-HOURLY_NOISE**2 / 2, HOURLY_NOISE, hours + 1)
        rate = rate * np.interp(h, np.arange(hours + 1), noise)   # smooth hour-to-hour drift
        rate = np.where((h >= SPIKE[0]) & (h < SPIKE[1]), rate * SPIKE[2], rate)
    counts = rng.poisson(rate * 60)
    arr = np.concatenate([m * 60 + np.sort(rng.uniform(0, 60, k)) for m, k in zip(minutes, counts)])
    return arr, rate


def make_requests(n, b):
    prompt = np.clip(lognormal(PROMPT_MEAN, PROMPT_CV, n), 20, 16000)
    out = np.clip(lognormal(OUTPUT_MEAN, OUTPUT_CV, n), 5, 4000)
    prefill = prompt / PREFILL_TPS
    return prefill, prefill + out * step_time(b)


# ---------------------------------------------------------- simulator ------
def simulate(arr, prefill, svc, b, plan=None, n_static=None, reactive=False, warm=0, horizon=None, warmup=None):
    """Discrete-event simulation of a GPU fleet with b batch slots per GPU.

    plan     : list of GPUs per hour that the fleet follows (pre-warmed)
    n_static : fixed fleet size
    reactive : add GPUs (after WARMUP_S) when busy; remove when idle
    warm     : spare GPUs kept loaded; the controller can switch them on at once,
               and a replacement spare starts warming up
    Returns per-request TTFT and a 5-minute log of fleet size and latency.
    """
    n = len(arr)
    horizon = horizon or arr[-1] + 1
    warmup = WARMUP_S if warmup is None else warmup
    base = lambda t: (plan[min(int(t // 3600), len(plan) - 1)] if plan is not None
                      else (n_static if n_static is not None else MIN_GPUS))
    extra = 0                      # GPUs added by the reactive controller
    pending = []                   # activation times of GPUs warming up (go live)
    refill = []                    # times when replacement spares finish warming
    pool = warm                    # loaded spares ready to switch on
    gpus = base(0)
    slots = gpus * b
    busy = 0
    queue = deque()
    deps = []
    ttft = np.empty(n)
    i = 0
    i_last_tick = 0
    es_b = mean_service(b)
    t_next_tick = CONTROL_EVERY_S
    t_next_log = LOG_EVERY_S
    t_next_hour = 3600.0
    gpu_seconds, t_last = 0.0, 0.0
    log = []

    def start(j, t):
        nonlocal busy
        busy += 1
        ttft[j] = t - arr[j] + prefill[j]
        heappush(deps, t + svc[j])

    def set_capacity(t):
        nonlocal gpus, slots
        gpus = base(t) + extra
        slots = gpus * b
        while queue and busy < slots:
            start(queue.popleft(), t)

    INF = float("inf")
    while True:
        ta = arr[i] if i < n else INF
        td = deps[0] if deps else INF
        tp = pending[0] if pending else INF
        tr = refill[0] if refill else INF
        t = min(ta, td, tp, tr, t_next_tick, t_next_log, t_next_hour)
        if t == INF or t > horizon:
            break
        # every GPU that is running, warming up or standing by is billed
        gpu_seconds += (gpus + len(pending) + len(refill) + pool) * (t - t_last)
        t_last = t
        if t == td:
            heappop(deps); busy -= 1
            if queue and busy < slots:
                start(queue.popleft(), t)
        elif t == ta:
            if busy < slots and not queue:
                start(i, t)
            else:
                queue.append(i)
            i += 1
        elif t == tp:
            heappop(pending); extra += 1
            set_capacity(t)
        elif t == tr:
            heappop(refill); pool += 1
        elif t == t_next_hour:
            t_next_hour += 3600
            set_capacity(t)
        elif t == t_next_log:
            t_next_log += LOG_EVERY_S
            log.append((t, gpus, len(pending), busy, len(queue)))
        else:                                   # control tick
            t_next_tick += CONTROL_EVERY_S
            lam = (i - i_last_tick) / CONTROL_EVERY_S          # recent arrivals per second
            i_last_tick = i
            if reactive:
                # target tracking: enough GPUs to run 80% busy at the recent arrival
                # rate, plus one more if a backlog has formed
                target = max(MIN_GPUS, ceil(lam * es_b / (b * TARGET_UTIL)) + (1 if len(queue) > b else 0))
                short = target - gpus - len(pending)
                if short > 0:
                    use = min(short, pool)                     # warm spares go live at once
                    if use:
                        pool -= use; extra += use
                        for _ in range(use):
                            heappush(refill, t + warmup)     # start warming replacements
                        set_capacity(t)
                    for _ in range(min(short - use, MAX_ADD_PER_TICK)):
                        heappush(pending, t + warmup)
                elif gpus > target + 1 and extra > 0 and not pending:
                    drop = min(2, gpus - target, extra)
                    extra -= drop
                    back = min(drop, warm - pool - len(refill))
                    pool += max(0, back)                       # idle GPUs refill the spare pool first
                    set_capacity(t)
    return ttft, pd.DataFrame(log, columns=["t", "gpus", "warming", "busy_slots", "queue"]), gpu_seconds


def policy_metrics(name, arr, ttft, gpu_s):
    df = pd.DataFrame({"bucket": (arr // 300).astype(int), "ttft": ttft})
    p95 = df.groupby("bucket").ttft.quantile(0.95)
    return {
        "policy": name,
        "gpu_hours": gpu_s / 3600,
        "cost_per_day": gpu_s / 3600 * GPU_HOUR_COST,
        "requests": len(arr),
        "share_ttft_within_sla": float((ttft <= SLA_TTFT).mean()),
        "p95_ttft_day": float(np.quantile(ttft, 0.95)),
        "p99_ttft_day": float(np.quantile(ttft, 0.99)),
        "minutes_p95_over_sla": int((p95 > SLA_TTFT).sum() * 5),
        "worst_5min_p95_ttft": float(p95.max()),
    }, p95


# ======================================================== 1. batch size ======
batch_sizes = [4, 8, 16, 24, 32, 40, 48, 64]
bt = pd.DataFrame({
    "batch_size": batch_sizes,
    "tokens_per_sec_per_user": [1 / step_time(b) for b in batch_sizes],
    "tokens_per_sec_per_gpu": [b / step_time(b) for b in batch_sizes],
    "mean_seconds_per_request": [mean_service(b) for b in batch_sizes],
    "gpus_needed_at_peak": [gpus_needed(PEAK_RPS, b) for b in batch_sizes],
})
bt["meets_speed_sla"] = bt.tokens_per_sec_per_user >= SLA_TPS
bt["cost_per_day_if_static"] = bt.gpus_needed_at_peak * 24 * GPU_HOUR_COST
ok = bt[bt.meets_speed_sla]
B = int(ok.loc[ok.gpus_needed_at_peak == ok.gpus_needed_at_peak.min(), "batch_size"].min())
bt.round(3).to_csv(RESULTS / "batch_size_tradeoff.csv", index=False)

# ======================================================== 2. validation ======
# Peak hour, constant rate: Erlang C formula vs discrete-event simulation
n_peak = gpus_needed(PEAK_RPS, B)
val_rows = []
arr_v = np.sort(rng.uniform(0, 3600, rng.poisson(PEAK_RPS * 3600)))
pre_v, svc_v = make_requests(len(arr_v), B)
es = mean_service(B)
for n in range(n_peak - 2, n_peak + 4):
    a = PEAK_RPS * es
    # formula: smallest t with P(wait > t) <= 5%, plus average prefill
    if a < n * B:
        cw = erlang_c(n * B, a)
        t95 = max(0.0, np.log(cw / 0.05) * es / (n * B - a)) if cw > 0.05 else 0.0
        formula = t95 + np.quantile(pre_v, 0.95)
    else:
        formula = np.nan
    ttft_v, _, _ = simulate(arr_v, pre_v, svc_v, B, n_static=n, horizon=3600)
    warm = arr_v > 600                      # skip the first 10 minutes (empty system)
    val_rows.append((n, a / (n * B), formula, np.quantile(ttft_v[warm], 0.95)))
val = pd.DataFrame(val_rows, columns=["gpus", "utilization", "p95_ttft_erlang_c", "p95_ttft_simulated"])
val.round(3).to_csv(RESULTS / "erlang_c_vs_simulation.csv", index=False)

# ======================================================== 3. the plan ========
hours = np.arange(24)
peak_in_hour = np.array([forecast_rate(np.linspace(h, h + 1, 61)).max() for h in hours])
need = np.array([gpus_needed(r * PLAN_BUFFER, B) for r in peak_in_hour])

# Integer program: minimize total GPU-hours subject to coverage and ramp limits
#   min  sum_t N_t
#   s.t. N_t >= need_t                     (cover forecast each hour)
#        N_t - N_{t-1} <= RAMP_UP          (can't add too many at once)
#        N_{t-1} - N_t <= RAMP_DOWN        (drain gracefully)
#        N_0 - N_23 within ramp limits     (the day repeats)
T = 24
rows, lo, hi = [], [], []
for t in range(T):
    r = np.zeros(T); r[t] = 1; r[t - 1] -= 1        # t-1 wraps to 23 at t=0
    rows.append(r); lo.append(-RAMP_DOWN); hi.append(RAMP_UP)
res = milp(np.full(T, GPU_HOUR_COST), constraints=LinearConstraint(np.array(rows), lo, hi),
           integrality=np.ones(T), bounds=Bounds(need, np.full(T, 1000)))
plan = np.round(res.x).astype(int)
plan_df = pd.DataFrame({"hour": hours, "forecast_peak_rps": peak_in_hour.round(1),
                        "gpus_needed_forecast": need, "gpus_planned": plan})
plan_df.to_csv(RESULTS / "hourly_gpu_plan.csv", index=False)

# ======================================================== 4. the day =========
arr, actual_rate = make_traffic(actual=True)
prefill, svc = make_requests(len(arr), B)
n_static = int(gpus_needed(PEAK_RPS * PLAN_BUFFER, B))

# How many warm spares should the hybrid policy keep? Sweep 0..6.
sweep = []
for w in range(0, 7):
    ttft, _, gs = simulate(arr, prefill, svc, B, plan=list(plan), reactive=True, warm=w, horizon=24 * 3600)
    m, _ = policy_metrics(f"warm={w}", arr, ttft, gs)
    sweep.append((w, m["cost_per_day"], m["share_ttft_within_sla"], m["minutes_p95_over_sla"]))
sweep = pd.DataFrame(sweep, columns=["warm_spares", "cost_per_day", "share_ttft_within_sla", "minutes_p95_over_sla"])
sweep.round(4).to_csv(RESULTS / "warm_spare_sweep.csv", index=False)
ok_w = sweep[sweep.minutes_p95_over_sla == 0]
W_BEST = int(ok_w.warm_spares.min()) if len(ok_w) else int(sweep.loc[sweep.minutes_p95_over_sla.idxmin(), "warm_spares"])
HYB = f"Hybrid (plan + reactive + {W_BEST} warm spares)"

# Biggest lever? How fast a new GPU can load the model (warm-up time)
sens = []
for wu in [900, 600, 300, 180, 60]:
    for nm, kw in [("Reactive", dict(reactive=True)), ("Hybrid, no spares", dict(plan=list(plan), reactive=True))]:
        ttft, _, gs = simulate(arr, prefill, svc, B, horizon=24 * 3600, warmup=wu, **kw)
        m, _ = policy_metrics(nm, arr, ttft, gs)
        sens.append((wu / 60, nm, m["cost_per_day"], m["share_ttft_within_sla"], m["minutes_p95_over_sla"]))
sens = pd.DataFrame(sens, columns=["warmup_minutes", "policy", "cost_per_day", "share_ttft_within_sla", "minutes_p95_over_sla"])
sens.round(4).to_csv(RESULTS / "warmup_time_sensitivity.csv", index=False)

runs = {
    "Static (peak-sized)": dict(n_static=n_static),
    "Reactive (live utilization)": dict(reactive=True),
    "Predictive (optimized plan)": dict(plan=list(plan)),
    HYB: dict(plan=list(plan), reactive=True, warm=W_BEST),
}
metrics, p95s, logs = [], {}, {}
for name, kw in runs.items():
    ttft, log, gs = simulate(arr, prefill, svc, B, horizon=24 * 3600, **kw)
    m, p95 = policy_metrics(name, arr, ttft, gs)
    metrics.append(m); p95s[name] = p95; logs[name] = log
met = pd.DataFrame(metrics).set_index("policy")
met.round(4).to_csv(RESULTS / "policy_comparison.csv")

# ======================================================== charts ============
NAVY, BLUE, LIGHT, RED, GREY, GOLD = "#1f4e79", "#5b9bd5", "#9dc3e6", "#c00000", "#8c8c8c", "#bf9000"
COL = {"Static (peak-sized)": GREY, "Reactive (live utilization)": GOLD,
       "Predictive (optimized plan)": BLUE, HYB: NAVY}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "text.parse_math": False})

# Chart 1: batch-size trade-off
fig, ax1 = plt.subplots(figsize=(7.5, 4))
ax1.plot(bt.batch_size, bt.gpus_needed_at_peak, marker="o", color=NAVY, label="GPUs needed at peak")
ax1.set_xlabel("Batch size (requests sharing one GPU)"); ax1.set_ylabel("GPUs needed at peak", color=NAVY)
ax2 = ax1.twinx()
ax2.plot(bt.batch_size, bt.tokens_per_sec_per_user, marker="s", color=RED, label="Tokens/s per user")
ax2.axhline(SLA_TPS, color=RED, ls="--", lw=1)
ax2.text(bt.batch_size.max(), SLA_TPS + 1, "20 tokens/s SLA", color=RED, ha="right", fontsize=8.5)
ax2.set_ylabel("Streaming speed per user (tokens/s)", color=RED)
ax2.spines["right"].set_visible(True)
ax1.axvline(B, color=GREY, ls=":", lw=1)
ax1.text(B + 0.8, bt.gpus_needed_at_peak.max() * 0.95, f"Chosen: batch {B}", fontsize=9)
ax1.set_title("Bigger batches need fewer GPUs but slow every user", loc="left")
fig.tight_layout(); fig.savefig(RESULTS / "1_batch_size_tradeoff.png", dpi=160); plt.close(fig)

# Chart 2: Erlang C vs simulation
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(val.gpus, val.p95_ttft_simulated, marker="s", color=NAVY, label="Simulation (real token mix)")
ax.plot(val.gpus, val.p95_ttft_erlang_c, marker="o", ms=12, mfc="none", mew=1.8, lw=0, color=RED,
        label="Erlang C formula (M/M/c)")
over = val[val.utilization >= 1]
if len(over):
    ax.text(over.gpus.mean(), over.p95_ttft_simulated.min() * 0.25, "over 100% busy:\nqueue grows without limit",
            ha="center", fontsize=8.5, color=GREY)
ax.axhline(SLA_TTFT, color=RED, ls="--", lw=1)
ax.text(val.gpus.max(), SLA_TTFT * 1.06, "2 s SLA", color=RED, ha="right", fontsize=8.5)
ax.set_yscale("log"); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_xlabel(f"GPUs at peak hour ({PEAK_RPS:.0f} requests/s, batch {B})")
ax.set_ylabel("95th percentile time to first token (s)")
ax.set_title("The formula and the simulation agree on where latency breaks", loc="left")
ax.legend(frameon=False, fontsize=8.5)
fig.tight_layout(); fig.savefig(RESULTS / "2_erlang_c_vs_simulation.png", dpi=160); plt.close(fig)

# Chart 3: GPUs over the day by policy, with traffic
fig, (ax_t, ax_g) = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
mins = np.arange(len(actual_rate)) / 60
ax_t.plot(mins, actual_rate, color=GREY, lw=0.8, label="Actual traffic")
ax_t.plot(mins, forecast_rate(mins), color=NAVY, lw=1.2, ls="--", label="Forecast")
ax_t.axvspan(SPIKE[0], SPIKE[1], color=RED, alpha=0.12)
ax_t.text(SPIKE[0] + 0.1, actual_rate.max() * 0.92, "surprise spike", color=RED, fontsize=8.5)
ax_t.set_ylabel("Requests/s"); ax_t.legend(frameon=False, fontsize=8, loc="upper left")
for name, log in logs.items():
    ax_g.step(log.t / 3600, log.gpus, where="post", color=COL[name], lw=1.6 if "Hybrid" in name else 1.1, label=name)
ax_g.set_ylabel("Active GPUs"); ax_g.set_xlabel("Hour of day")
ax_g.set_xticks(range(0, 25, 2)); ax_g.legend(frameon=False, fontsize=8, loc="upper left")
ax_t.set_title("Each policy's fleet size through a simulated day", loc="left")
fig.tight_layout(); fig.savefig(RESULTS / "3_fleet_size_by_policy.png", dpi=160); plt.close(fig)

# Chart 4: latency over the day
fig, ax = plt.subplots(figsize=(9, 3.8))
for name, p95 in p95s.items():
    ax.plot(p95.index * 5 / 60, p95.values, color=COL[name], lw=1.5 if "Hybrid" in name else 1.0, label=name)
ax.axhline(SLA_TTFT, color=RED, ls="--", lw=1)
ax.text(0.2, SLA_TTFT * 1.15, "2 s SLA", color=RED, fontsize=8.5)
ax.axvspan(SPIKE[0], SPIKE[1], color=RED, alpha=0.08)
ax.set_yscale("log"); ax.set_xticks(range(0, 25, 2))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_xlabel("Hour of day"); ax.set_ylabel("p95 time to first token (s), 5-min windows")
ax.set_title("Reactive breaks at the 9:00 jump; the plan alone breaks at the 17:00 surge", loc="left")
ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
fig.tight_layout(); fig.savefig(RESULTS / "4_latency_by_policy.png", dpi=160); plt.close(fig)

# Chart 5: cost vs SLA
fig, ax = plt.subplots(figsize=(7, 4))
for name, r in met.iterrows():
    ax.scatter(r.cost_per_day, r.share_ttft_within_sla * 100, s=120, color=COL[name], zorder=3)
    off = (-12, 10) if name.startswith("Hybrid") else (8, -14) if name.startswith("Static") else (8, -4)
    ax.annotate(name.split(" (")[0], (r.cost_per_day, r.share_ttft_within_sla * 100), xytext=off,
                textcoords="offset points", fontsize=9, ha="right" if name.startswith("Hybrid") else "left")
ax.set_xlabel("GPU cost per day ($)"); ax.set_ylabel("Requests meeting the 2 s TTFT SLA (%)")
ax.set_title("Cost vs. service: the policy trade-off", loc="left")
ax.grid(alpha=0.25)
xr = met.cost_per_day
ax.set_xlim(xr.min() * 0.9, xr.max() * 1.15)
fig.tight_layout(); fig.savefig(RESULTS / "5_cost_vs_sla.png", dpi=160); plt.close(fig)

# Chart 6: warm spare sweep
fig, ax1 = plt.subplots(figsize=(7, 3.8))
ax1.bar(sweep.warm_spares, sweep.minutes_p95_over_sla, color=LIGHT, label="Minutes over SLA")
ax1.set_xlabel("Warm spare GPUs kept loaded (hybrid policy)")
ax1.set_ylabel("Minutes with p95 TTFT over 2 s", color=NAVY)
ax2 = ax1.twinx()
ax2.plot(sweep.warm_spares, sweep.cost_per_day, marker="o", color=RED)
ax2.set_ylabel("GPU cost per day ($)", color=RED)
ax2.spines["right"].set_visible(True)
ax2.axhline(met.loc["Static (peak-sized)", "cost_per_day"], color=GREY, ls="--", lw=1)
ax2.text(sweep.warm_spares.max(), met.loc["Static (peak-sized)", "cost_per_day"] * 1.01, "static fleet cost",
         ha="right", va="bottom", fontsize=8.5, color=GREY)
ax1.axvline(W_BEST, color=NAVY, ls=":", lw=1)
ax1.set_title(f"{W_BEST} warm spares absorb the surprise spike for less than a static fleet", loc="left")
fig.tight_layout(); fig.savefig(RESULTS / "6_warm_spare_sweep.png", dpi=160); plt.close(fig)

# Chart 7: warm-up time sensitivity
fig, ax = plt.subplots(figsize=(7, 3.8))
for nm, col in [("Reactive", GOLD), ("Hybrid, no spares", NAVY)]:
    d = sens[sens.policy == nm]
    ax.plot(d.warmup_minutes, d.share_ttft_within_sla * 100, marker="o", color=col, label=nm)
ax.axhline(met.loc["Static (peak-sized)", "share_ttft_within_sla"] * 100, color=GREY, ls="--", lw=1)
r1 = sens[(sens.policy == "Reactive") & (sens.warmup_minutes == 1)].iloc[0]
st = met.loc["Static (peak-sized)"]
ax.text(14.8, st.share_ttft_within_sla * 100 + 0.05,
        f"static fleet: {st.share_ttft_within_sla:.0%} on time at ${st.cost_per_day:,.0f}/day", ha="left", va="bottom", fontsize=8.5, color=GREY)
ax.annotate(f"1-min warm-up: {r1.share_ttft_within_sla:.1%} on time\nat ${r1.cost_per_day:,.0f}/day",
            (1, r1.share_ttft_within_sla * 100), xytext=(6.5, 96.0), textcoords="data", fontsize=8.5,
            arrowprops={"arrowstyle": "-", "color": GREY})
ax.set_ylim(None, 100.6)
ax.invert_xaxis()
ax.set_xlabel("Minutes for a new GPU to load the model")
ax.set_ylabel("Requests meeting 2 s TTFT SLA (%)")
ax.set_title("Faster model loading is the biggest lever", loc="left")
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(RESULTS / "7_warmup_time_sensitivity.png", dpi=160); plt.close(fig)

# ======================================================== report ============
print("=== AI inference capacity planning (simulated) ===")
print(bt.round(2).to_string(index=False))
print(f"\nChosen batch size: {B}  (per-user speed {1 / step_time(B):.1f} tokens/s)")
print("\nErlang C vs simulation at peak:")
print(val.round(3).to_string(index=False))
print("\nHourly plan:")
print(plan_df.to_string(index=False))
print(f"\nPlanned GPU-hours: {plan.sum()}  vs static {n_static * 24}")
print(f"\nDay simulated: {len(arr):,} requests")
print(met.round(4).to_string())
print("\nWarm-up sensitivity:")
print(sens.round(4).to_string(index=False))
print("\nWarm spare sweep:")
print(sweep.round(4).to_string(index=False))
print(f"\nRuntime: {time.time() - T_START:.1f}s")

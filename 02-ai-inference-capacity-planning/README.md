# AI Inference Capacity Planning and Autoscaling for an LLM GPU Fleet

**Queueing theory, discrete-event simulation and integer programming applied to the back end of AI: how many GPUs a large language model service needs each hour, how to batch requests, and which autoscaling policy meets a latency SLA at the lowest cost. In a simulated day of 1.74 million requests, the analysis shows that a 15-minute GPU warm-up forces a choice between overspending and missing the SLA. Cutting model-load time to 1 minute lets simple autoscaling hit 99.8% on-time at 37% below the cost of a fixed fleet.**

> All data is simulated. Token counts, GPU speed and price are illustrative assumptions listed at the top of `gpu_capacity_model.py`. The methods carry over to real telemetry.

![Fleet size by policy](results/3_fleet_size_by_policy.png)

## Results at a glance

| Policy | GPU cost per day | Requests meeting the 2 s SLA | Minutes over SLA |
| --- | --- | --- | --- |
| Static, sized for peak (12 GPUs all day) | $864 | 100.0% | 0 |
| Reactive, scales on live traffic | $546 | 95.0% | 55 |
| Predictive, follows the optimized hourly plan | **$495** | 93.6% | 65 |
| **Hybrid: plan + reactive + 4 warm spares** | $834 | **99.99%** | **0** |
| Reactive with a **1-minute** warm-up (what-if) | **$541** | **99.8%** | 5 |

- **Batch size 32** serves each GPU's users at 24.5 tokens/s (SLA: 20) and needs **3x fewer GPUs** than batch size 4.
- The **Erlang C formula matches the simulation** within 1% at the operating point: 0.88 s vs 0.89 s p95 time-to-first-token with 11 GPUs at 94% busy.
- The **optimized hourly plan** uses 165 GPU-hours instead of 288 (**-43%**), but by itself it can't absorb surprises.
- **The biggest lever isn't the scheduler, it's warm-up time.** At fleet scale (1,000 GPUs) the 37% saving would be worth roughly $10M a year (an extrapolation).

## The business problem

An LLM service gets about 10 requests per second at night, a sharp jump to about 27 per second when the work day starts at 9:00, a 40-per-second afternoon peak and an evening bump. Actual traffic drifts from the forecast, and at 17:00 an unannounced surge runs at 1.6x forecast for 30 minutes.

Each GPU costs $3 an hour. A new GPU takes **15 minutes** to start and load the model's weights before it can serve anyone. The SLA:

- **Time to first token (TTFT):** 95% of requests start answering within **2 seconds**.
- **Streaming speed:** each user receives at least **20 tokens per second**.

## How LLM serving works here (the service model)

A request has two phases:

1. **Prefill:** the GPU reads the prompt. Time = prompt tokens ÷ 6,000 tokens/s (about 0.13 s for an 800-token prompt).
2. **Decode:** the GPU generates the answer one token per step. Up to **b** requests share each step, which is called batching:

$$
\text{step time}(b) = 0.012 + 0.0009\,b \ \text{ seconds}
$$

- 0.012 s is the fixed cost of a step, and each extra request in the batch adds 0.0009 s.
- Every request in the batch gets one token per step, so **each user's speed = 1 ÷ step time**, and **GPU throughput = b ÷ step time**.
- Bigger batches mean more total throughput (good for cost) but slower streaming for each user (bad for experience). That's the trade-off in chart 1.

![Batch size trade-off](results/1_batch_size_tradeoff.png)

## Method

### 1. Queueing model: how many GPUs at a given traffic level?

Each GPU has b "slots," so a fleet of N GPUs has **c = N × b** slots. A request holds a slot for its service time S (prefill + decode).

- **Offered load** a = λ × E[S]: arrivals per second × average seconds per request = the number of slots busy on average. This is **Little's Law**: items in a system = arrival rate × time each one spends there.
- **Utilization** = a ÷ c. Above 100%, the queue grows without limit.
- The **Erlang C formula** gives the probability that an arriving request has to wait, for a queue with c servers (the M/M/c model). The chance a request waits longer than t seconds is:

$$
P(\text{wait} > t) = C(c, a)\; e^{-(c - a)\,t / E[S]}
$$

C(c, a) is the Erlang C probability that all slots are busy. The exponential term says waits beyond t become rare quickly when spare capacity (c − a) is large. The model picks the fewest GPUs so that **at most 5% of requests wait more than 1.5 s**, leaving 0.5 s of the 2 s budget for prefill.

The formula assumes exponential service times, but real token counts aren't exponential. So a discrete-event simulation with realistic lognormal token counts checks it. They agree almost exactly at the operating point, and both show latency jumping from under 1 s to minutes once the fleet passes 100% busy:

![Erlang C vs simulation](results/2_erlang_c_vs_simulation.png)

### 2. Optimized hourly plan (integer program)

For each hour t, the required GPUs need_t come from the queueing model using the forecast peak × 1.08 (an 8% buffer). Then:

$$
\min \sum_{t=0}^{23} 3 \cdot N_t
\quad \text{subject to} \quad
N_t \ge \text{need}_t,\;\;
N_t - N_{t-1} \le 4,\;\;
N_{t-1} - N_t \le 3,\;\;
N_t \in \mathbb{Z}
$$

- N_t = GPUs running in hour t (a whole number, hence *integer* program).
- Cover the forecast every hour, add at most 4 GPUs per hour (model-loading limits) and remove at most 3 (drain gracefully).
- Hour 0 follows hour 23, so the plan repeats daily.

### 3. Discrete-event simulation of the full day

About 1.74 million requests are simulated one at a time: each arrives, waits in a first-in-first-out queue if every slot is busy, then occupies a slot for its prefill + decode time. GPUs that are running, warming up or standing by are all billed. Four control policies are compared:

| Policy | How it decides fleet size |
| --- | --- |
| Static | Fixed at the peak requirement, all day |
| Reactive | Every minute: target = ⌈recent arrivals/s × E[S] ÷ (b × 0.80)⌉, plus one if a backlog forms. New GPUs take 15 minutes to become live |
| Predictive | Follows the optimized hourly plan, pre-warmed before each hour |
| Hybrid | The plan as a floor, the reactive controller on top, plus **warm spares** (GPUs kept loaded and idle that can go live within seconds) |

The reactive rule is target tracking, the logic behind common cloud autoscalers: keep GPUs about 80% busy.

![Latency by policy](results/4_latency_by_policy.png)

## What the results say

1. **Reactive scaling breaks when traffic jumps faster than GPUs warm up.** At 9:00, traffic nearly triples in about 30 minutes. A 15-minute warm-up means the reactive fleet is always late, and p95 TTFT climbs above 100 s.
2. **The optimized plan is the cheapest, but it's blind to surprises.** It handles the 9:00 jump perfectly because it was pre-warmed, then misses the 17:00 surge for an hour.
3. **Reliability costs money while warm-up is slow.** Keeping 4 warm spares lets the hybrid policy absorb the surge with zero minutes over SLA. But that costs $834 a day, only 3.5% less than the static fleet.

![Warm spare sweep](results/6_warm_spare_sweep.png)

4. **The real fix is engineering, not scheduling.** If a GPU can load the model in 1 minute (weights cached on local NVMe, preloaded containers, snapshot restore), plain reactive scaling reaches 99.8% on-time at $541 a day, 37% below static, with no plan and no spares.

![Warm-up sensitivity](results/7_warmup_time_sensitivity.png)

### Recommendation

- Serve at **batch size 32**.
- **Today, with 15-minute warm-up:** run the hybrid policy with 4 warm spares. It meets the SLA for less than a fixed fleet.
- **Invest in fast model loading.** Each minute of warm-up removed is worth more than any scheduling refinement, and at 1 minute the cheapest policy is also the most reliable.

![Cost vs SLA](results/5_cost_vs_sla.png)

## Limitations and next steps

- Service time uses the configured batch size even when the GPU is less busy, a conservative simplification. Real servers with continuous batching run faster when lightly loaded.
- One model and one GPU type. Next: route long and short prompts to different pools, or mix GPU generations.
- One simulated day. Next: many days with different surge timing, and a forecast that learns from recent traffic (rolling horizon) instead of a fixed plan.
- Costs ignore power and cooling limits, which matter in real data centers.

## How to run

```bash
pip install numpy pandas scipy matplotlib
python gpu_capacity_model.py
```

It takes about one minute: it simulates 1.74 million requests under 4 policies, plus 17 what-if runs.

## Files

```
gpu_capacity_model.py                  service model, Erlang C, plan optimizer, simulator, charts
results/batch_size_tradeoff.csv
results/erlang_c_vs_simulation.csv
results/hourly_gpu_plan.csv            optimized GPUs per hour
results/policy_comparison.csv
results/warm_spare_sweep.csv
results/warmup_time_sensitivity.csv
results/*.png
```

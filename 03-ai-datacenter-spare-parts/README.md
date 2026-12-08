# AI Data Center Spare Parts: Fleet-Aware Forecasting and Inventory Policy

**A forecasting and inventory model for the parts that keep GPU clusters running. Forecasting failures from the deployment schedule and hardware age is 3x more accurate than standard time-series methods. Combined with service levels set per part by the newsvendor critical ratio, it cuts expected spare-parts cost by 56%: from $1.13M to $0.49M over 26 weeks, with fill rate up from 98.0% to 99.9%. It also shows when sharing one spare pool across sites pays off, and when it backfires.**

> All data is simulated. Parts, failure rates, prices and lead times are illustrative assumptions listed at the top of `spare_parts_model.py`.

![Failures and installed base](results/1_failures_and_installed_base.png)

## Results at a glance

| Strategy (26 test weeks, 500 simulated runs) | Holding spares | Idle-server downtime | **Total** | Fill rate |
| --- | --- | --- | --- | --- |
| A. 95% service everywhere, exponential-smoothing forecast | $403k | $726k | **$1,129k** | 98.0% |
| B. 95% service everywhere, fleet-aware forecast | $447k | $56k | **$504k** | 99.8% |
| **C. Per-part service levels, fleet-aware forecast** | $475k | $16k | **$491k** | **99.9%** |
| D. C + one shared pool for all sites (1-day shipping) | $393k | $2,135k | $2,528k | 100% |

- **Fleet-aware forecast error: 7.8%**, vs 23.5% to 26.8% for moving average, exponential smoothing and Croston (error measured against the true failure rate).
- **A → C saves $638k per 26 weeks** (about $1.3M a year). Most of it comes from avoiding idle GPU servers.
- **A shared pool cuts safety stock 39%** ($0.95M vs $1.57M) but **loses money** when spares take a day to arrive. It only pays for GPUs and switch trays, and only if shipping takes under 2 to 3 hours.

## The business problem

An AI company runs GPU clusters in three data centers and adds a new cluster every few months. The fleet grows from 6,200 to 13,800 GPU servers over two years, and 11,839 parts fail. A failed part takes its server offline until a spare is installed, which wastes about **$500 of GPU compute per server per day**. Spares cost money to hold (25% of their value per year), and a GPU module costs $25,000.

| Part | Per server | Annual failure rate | Unit cost | Lead time |
| --- | --- | --- | --- | --- |
| GPU module | 8 | 2.5% | $25,000 | 6 weeks |
| NVLink switch tray | 1 | 1.5% | $8,000 | 8 weeks |
| Power supply | 4 | 1.5% | $600 | 3 weeks |
| Fan module | 6 | 2.0% | $120 | 2 weeks |
| 400G network card | 4 | 1.0% | $1,200 | 4 weeks |
| NVMe SSD | 2 | 1.2% | $400 | 2 weeks |
| Memory DIMM | 32 | 0.3% | $250 | 2 weeks |
| Coolant pump | 1 | 3.0% | $900 | 4 weeks |

Brand-new hardware fails **3x as often for its first 8 weeks** (infant mortality), so every deployment brings a burst of failures, visible in the chart above.

## Method

### 1. Forecasting failures: four methods

The first 78 weeks are training data and the last 26 weeks are held out for testing.

| Method | How it works |
| --- | --- |
| Moving average | Next week = average of the last 8 weeks |
| Exponential smoothing | New level = 0.2 × this week's actual + 0.8 × old level. Recent weeks count more |
| Croston | Built for spare parts with many zero weeks: it smooths the size of non-zero demands and the gap between them separately, and forecasts size ÷ gap |
| **Fleet-aware** | Failures = a × (mature units installed) + b × (brand-new units installed), fitted by least squares on training weeks |

Fleet-aware forecasting wins for a simple reason: **the deployment schedule is known in advance**. Time-series methods only look backward, so they lag every new cluster. The fleet-aware model sees it coming.

![Forecast vs actual](results/2_gpu_forecast_vs_actual.png)

**Two ways to score a forecast.** Even a perfect forecast misses weekly counts, because failures are random (Poisson). So error is reported both against actual failures (skill + luck) and against the true expected failure rate (skill only). Against the true rate, the fleet-aware forecast is **3x more accurate**.

![Forecast error](results/3_forecast_error_by_method.png)

### 2. How many spares: the order-up-to policy

Each week, each site orders enough to bring its inventory position (on hand + on order − backorders) up to a target level S:

$$
S = \underbrace{\text{forecast failures over } (L + 1) \text{ weeks}}_{\text{expected need}} \;+\; \underbrace{z \cdot \sigma \cdot \sqrt{L + 1}}_{\text{safety stock}}
$$

- **L** = supplier lead time in weeks. An order placed now arrives after L weeks, and the next chance to order is 1 week away, so the spares must cover **L + 1** weeks.
- **σ** = typical size of a one-week forecast miss (standard deviation of forecast errors in training).
- **√(L + 1)**: uncertainty grows with the *square root* of time, not in proportion, because independent weekly misses partly cancel out.
- **z** = how many σ's of buffer to hold, set by the target service level (for example, 95% → z = 1.645, from the normal distribution).

### 3. What service level for each part: the newsvendor critical ratio

Holding a 95% target for every part treats a $120 fan the same as a $25,000 GPU. The newsvendor model sets each part's target from two costs:

$$
\text{service level} = \frac{C_u}{C_u + C_o}
$$

- **C_u** (cost of being *under*, short one spare for a week) = $500/day × 7 = $3,500 of idle GPU server.
- **C_o** (cost of being *over*, holding one spare too many for a week) = unit cost × 25% ÷ 52.
- For a GPU module: C_o = $25,000 × 0.25 ÷ 52 = $120, so the target = 3,500 ÷ 3,620 = **96.7%**.
- For a fan: C_o = $0.58, so the target ≈ 99.98% (capped at 99.9%).

The rule says to stock cheap parts so you almost never run out, and to accept a slightly lower target on parts that are expensive to hold.

![Service level by part](results/5_service_level_by_part.png)

### 4. Monte Carlo test

Each strategy runs through the 26 test weeks **500 times** with fresh random failures, including deployment bursts. The simulation tracks orders in the pipeline, backorders, holding cost and idle-server downtime. A backordered part idles a server for the week.

![Strategy cost](results/4_strategy_cost.png)

### 5. Should the three sites share one pool? (risk pooling)

Pooling demand from several sites lowers total safety stock, because one site's bad week often coincides with another's good week. The combined σ is smaller than the sum of the three. Here, pooling cuts safety stock **39%**.

But every failure then waits for a shipment. At $500 per server-day, a 1-day delay on roughly 4,100 failures over 26 weeks costs far more than the inventory saved. The break-even shipping time for each part = holding cost saved ÷ (failures × downtime cost per hour):

![Pooling break-even](results/6_pooling_breakeven.png)

## What I'd tell a manager

1. **Forecast from the deployment plan, not from history.** Build the forecast on installed base and hardware age. It sees new-cluster failure bursts before they happen, which time-series methods can't.
2. **Set service targets by part, not one number for everything.** Cheap parts: about 99.9%. GPUs: about 97%. Total cost drops 56% compared with a flat 95% on a smoothing forecast.
3. **Keep spares on site.** Pooling saves 39% of safety stock, but idle GPUs cost far more than the inventory. A shared pool for GPU modules and switch trays makes sense only if a spare can reach any server within about 2 hours, for example sites on one campus.
4. **Watch new clusters closely for 8 weeks.** That's when failure rates triple.

## Limitations and next steps

- Failure rates are constant after burn-in. Real hardware has wear-out at end of life (a bathtub curve), which could be modeled with a Weibull distribution.
- Lead times are fixed. Variable supplier lead times would add to safety stock.
- One repair option. Next: model repair-and-return loops, since many failed parts can be refurbished.
- Next: a multi-echelon model (central warehouse → sites) with emergency transfers only for high-value parts.

## How to run

```bash
pip install numpy pandas scipy matplotlib
python spare_parts_model.py
```

It runs in about 1 second.

## Files

```
spare_parts_model.py                    simulation, forecasts, inventory policy, Monte Carlo, charts
data/weekly_failures.csv                104 weeks x 8 parts x 3 sites
data/deployment_schedule.csv
data/parts.csv
results/forecast_accuracy_*.csv
results/service_level_by_part.csv
results/strategy_comparison_26_weeks.csv
results/strategy_by_part.csv
results/safety_stock_pooling.csv        includes break-even shipping time
results/*.png
```

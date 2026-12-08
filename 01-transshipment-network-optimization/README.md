# Steel Transshipment Network Design Under Uncertainty

**A two-stage stochastic optimization model that redesigns a Midwest steel distribution network. Routing freight through 4 regional hubs cuts weekly freight cost by 20.7% and CO2 by 39% compared with shipping direct. The design holds up in 300 demand scenarios the model never saw and still wins when any one hub goes down.**

> All data is simulated. City locations are real (approximate coordinates). Demand, costs, capacities and emission factors are assumptions listed at the top of `transshipment_model.py`, so you can change them and rerun.

![Recommended network](results/1_network_map.png)

## Results at a glance

| Metric | Ship everything direct | Recommended hub network |
| --- | --- | --- |
| Average weekly cost | $259,670 | **$205,939** (-20.7%, about $2.8M a year) |
| Cost per ton delivered | $62.21 | **$49.34** |
| CO2 per week | 273 t | **166 t** (-39%) |
| Average cost, 300 unseen weeks | $261,587 | **$206,754** |
| 95th-percentile week (bad weeks) | $339,996 | **$257,189** |
| Weeks where the hub network was cheaper | | **300 of 300** (savings of 12% to 29% a week) |
| Worst single-hub outage | | +5.2% for that week, still far below direct |

Hubs opened: **Chicago, Memphis, Kansas City, Columbus.**

## The business problem

A distributor supplies 20 construction and fabrication customers (about 4,200 tons a week) from two mills (Gary, IN and Pittsburgh, PA) and an import port (Houston, TX). Today every order ships direct, on small, partly empty truckloads.

The alternative is **transshipment**. Steel moves in bulk by rail to a regional hub, where it's unloaded, sorted and reloaded onto local trucks for the last leg. Bulk moves cost far less per ton-mile, but each hub has a weekly fixed cost and a handling charge. The questions:

1. Is a hub network cheaper than shipping direct?
2. How many hubs should we open, and where?
3. Does the answer survive week-to-week demand swings?
4. What happens if a hub goes down?
5. How much CO2 can we cut, and at what cost?

## Approach

| Step | Method | What it answers |
| --- | --- | --- |
| 1 | Linear program with no hubs allowed | Baseline cost of shipping direct |
| 2 | Mixed-integer program (MILP) on average demand | Best hubs if demand were predictable |
| 3 | **Two-stage stochastic MILP** on 25 demand scenarios | Best hubs when demand is uncertain |
| 4 | **Out-of-sample test** on 300 new scenarios | Whether the design holds up on data it never saw |
| 5 | Hub outage stress test | Resilience if any one hub shuts for a week |
| 6 | Cost vs number of hubs | Where adding hubs stops paying off |
| 7 | **Epsilon-constraint Pareto frontier** | The cheapest network at each CO2 limit |

Solver: HiGHS, through `scipy.optimize.milp`. The full analysis runs in about 3 seconds.

## The model in plain words

### What the model decides

| Symbol | Meaning |
| --- | --- |
| y_h | 1 if we open hub h, 0 if not. A yes-or-no decision, which makes this an *integer* program |
| x_sh | Tons per week moved from mill s to hub h |
| z_hc | Tons per week moved from hub h to customer c |
| w_sc | Tons per week shipped direct from mill s to customer c |
| u_c | Tons bought on the spot market when we can't serve customer c (an emergency backup at a high penalty) |

### What it minimizes

$$
\text{Weekly cost} = \sum_h F_h\,y_h + \sum_{s,h} a_{sh}\,x_{sh} + \sum_{h,c} b_{hc}\,z_{hc} + \sum_{s,c} d_{sc}\,w_{sc} + \sum_c P\,u_c
$$

- **F_h**: weekly fixed cost of hub h (lease and labor). It applies only if the hub is open, because y_h = 1.
- **a_sh**: cost per ton from mill to hub = rail rate ($0.055 per ton-mile) × miles.
- **b_hc**: cost per ton from hub to customer = local truck rate ($0.12 per ton-mile) × miles + $4 handling.
- **d_sc**: cost per ton shipped direct = small-truckload rate ($0.19 per ton-mile) × miles.
- **P**: spot-market penalty ($350 per ton), so the model only buys outside when it truly can't deliver.

Each term is just (price per ton) × (tons on that lane), added up over every lane.

### The rules it must follow (constraints)

1. **Mill capacity.** A mill can't ship more than it produces: Σ_h x_sh + Σ_c w_sc ≤ capacity_s.
2. **Meet demand.** Each customer receives exactly what it ordered: Σ_h z_hc + Σ_s w_sc + u_c = demand_c.
3. **Flow balance.** A hub ships out exactly what came in. Steel doesn't pile up or vanish: Σ_s x_sh = Σ_c z_hc.
4. **Open hubs only.** A closed hub handles nothing, and an open one handles at most its capacity: Σ_s x_sh ≤ capacity_h × y_h. When y_h = 0 the right side is 0, so no freight can go there. This one line ties the yes-or-no decision to the tonnage.

### Why "two-stage stochastic"

Demand changes every week, but hubs can't be opened and closed weekly. So the decision splits in two:

- **Stage 1 (now, once):** pick the hubs (y).
- **Stage 2 (every week, after demand is known):** route the freight (x, z, w, u) as cheaply as possible.

The model looks at 25 possible weeks at once. It must pick **one** set of hubs, but it can route freight differently in each week. It minimizes:

$$
\text{Hub fixed cost} + \frac{1}{25}\sum_{k=1}^{25} \text{routing cost in week } k
$$

The fraction 1/25 just means each scenario counts equally, so the second term is the **average** routing cost.

Weekly demand is simulated as *average × market swing × customer swing*. Both swings are lognormal: they're always positive, can occasionally spike, and average out to 1.

### Testing on unseen data

A model can look good on the 25 weeks it was built on and still fail on others, the same overfitting problem as in machine learning. So each design is frozen and freight is re-routed in **300 new weeks**. The hub network was cheaper in all 300.

**Value of the stochastic solution: $0.** The stochastic model picked the same four hubs as the average-demand model. That's a finding, not a failure: it means **the decision is robust**. Demand swings change how freight is routed each week, not which hubs to build. Management can commit to these hubs with confidence.

### The cost-CO2 frontier (epsilon-constraint)

To compare two goals, cost and CO2, the model minimizes cost repeatedly, each time with a tighter CO2 cap ε:

$$
\min \ \text{cost} \quad \text{subject to} \quad \text{CO2} \le \varepsilon
$$

Each run gives the cheapest network at that emissions level. Together they trace the **efficient frontier**: no point on it can cut CO2 without raising cost.

![Pareto frontier](results/5_pareto_cost_co2.png)

## What I'd tell a manager

1. **Open hubs in Chicago, Memphis, Kansas City and Columbus.** That saves about $54k a week ($2.8M a year), and 99.6% of tons flow through hubs.
2. **The case doesn't depend on a good forecast.** In 300 simulated weeks of booms and slumps, the hub network won every time, saving 12% to 29% a week.
3. **Three hubs are nearly as good as four** ($205,958 vs $205,939 a week). If capital is tight, start with three and add the fourth later; the cost penalty is negligible.
4. **The sustainability win comes nearly free.** Moving to hubs already cuts CO2 39%. Swapping Chicago for St. Louis cuts another 6% for 0.5% more cost, about $105 to $115 per ton of CO2 avoided. Deeper cuts need a fifth or sixth hub and get expensive fast.
5. **Watch Columbus and Kansas City.** They're the hubs whose outage hurts most, so they're where backup carrier contracts matter.

![Cost breakdown](results/2_cost_breakdown.png)
![Out-of-sample test](results/3_out_of_sample_test.png)
![Hub outage stress test](results/6_hub_outage_stress_test.png)
![Cost vs number of hubs](results/4_cost_vs_hubs.png)

## Limitations and next steps

- Costs are linear. Real freight rates have volume discounts and minimum charges, which could be modeled with piecewise-linear costs.
- Distances are straight-line × 1.2 rather than real road and rail routes.
- One product. Steel grades (rebar, coil, plate) could be added as separate commodities.
- Weekly averages only. A multi-period version could add hub inventory and seasonal capacity.
- Next: a minimax-regret design that guards against the worst disruption, and a real rate table.

## How to run

```bash
pip install numpy pandas scipy matplotlib
python transshipment_model.py
```

Outputs go to `data/` (simulated inputs and demand scenarios) and `results/` (CSVs and charts).

## Files

```
transshipment_model.py           full model, simulation and charts
data/                            suppliers, hubs, customers, demand scenarios
results/summary_average_week.csv cost breakdown by design
results/out_of_sample_*.csv      300-week stress test
results/hub_outage_stress_test.csv
results/cost_vs_hubs.csv
results/pareto_cost_co2.csv
results/recommended_lanes.csv    every lane and its tons in the recommended network
results/*.png                    charts
```

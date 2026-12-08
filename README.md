# Industrial Engineering Portfolio: Operations, Supply Chain and AI Infrastructure

Tahzive Islam · M.S. Industrial Engineering candidate, Southern Illinois University Edwardsville

Three end-to-end projects that apply optimization, simulation, queueing theory and forecasting to real operating decisions, from moving steel to running AI data centers. Each one has runnable Python code, simulated data, charts and a plain-language explanation of the math.

| Project | Question it answers | Methods | Headline result |
| --- | --- | --- | --- |
| [**Steel Transshipment Network Design Under Uncertainty**](01-transshipment-network-optimization/) | Where should a steel distributor put regional hubs, and does the answer survive demand swings? | Mixed-integer programming, two-stage stochastic optimization, out-of-sample testing, cost-CO2 Pareto frontier | -20.7% freight cost, -39% CO2, cheaper in 300 of 300 unseen weeks |
| [**AI Inference Capacity Planning and Autoscaling**](02-ai-inference-capacity-planning/) | How many GPUs does an LLM service need each hour, and which autoscaling policy meets its latency SLA cheapest? | Queueing theory (Erlang C), discrete-event simulation of 1.7M requests, integer programming | Erlang C matches simulation within 1%; 1-minute model loading enables 99.8% on-time at 37% below a fixed fleet |
| [**AI Data Center Spare Parts**](03-ai-datacenter-spare-parts/) | How should GPU-cluster spare parts be forecast and stocked across sites? | Fleet-aware regression vs Croston and smoothing, order-up-to policy, newsvendor critical ratio, Monte Carlo, risk pooling | 3x more accurate forecast; -56% total spare-parts cost |

All data is simulated, with assumptions stated at the top of each script so anyone can change them and rerun.

## Run everything

```bash
pip install -r requirements.txt
python 01-transshipment-network-optimization/transshipment_model.py
python 02-ai-inference-capacity-planning/gpu_capacity_model.py
python 03-ai-datacenter-spare-parts/spare_parts_model.py
```

Python 3.10+, with numpy, pandas, scipy 1.9+ (HiGHS solver) and matplotlib. Together the scripts run in under 2 minutes.

# Multi-UAV urban delivery

This repository studies how assigning and ordering deliveries affects flight time, energy use and workload across a fleet. A Transformer scores the assignment and service order. A load-aware decoder builds a queue for each UAV. A separate heading-aware search plans each 3D flight leg, retaining alternative paths when cumulative cost and remaining energy favor different choices.

The experiments use simulated aircraft in synthetic environments and in environments reconstructed from city maps. The city experiment trains on Shenzhen, Chongqing and Shanghai, selects models in Guangzhou, and evaluates them in Beijing and Chengdu. The adaptive large neighborhood search (ALNS) baseline replaces the upper-level allocator and uses the same flight planner.

## Start with the recorded results

Run from the repository root with Python 3.11 or later. This first check uses only the standard library. It reads the archived records without running any experiments.

```sh
python verify_release.py
```

| Question | Files |
|---|---|
| How does allocation compare with greedy baselines? | [Allocation, paired statistics and strata](paper_evidence/) · [Original scores](experiments/logs/stage75_final_summary.json) |
| How well does the planner solve individual legs? | [300 synthetic scenes](paper_evidence/B_stage11a_planner_benchmark.csv) · [900 m city windows](paper_evidence/D1_stage13d_real_city_planner.csv) |
| How do assignments translate into completed deliveries? | [120 paired simulations](paper_evidence/I3_stage11c1r_per_scenario_long.csv) |
| How does the trained model transfer to other cities? | [Zero-shot](paper_evidence/I2_stage14_per_scenario_long.csv) · [Five methods in the two test cities](paper_evidence/I1_stage15_per_scenario_long.csv) |
| How does ALNS compare at 500 iterations? | [Results](experiments/results/alns_city/summary.csv) · [Paired tests](experiments/results/alns_city/paired.csv) |
| Which plans are ready by each dispatch deadline? | [Time budgets](experiments/results/dispatch_budget/summary.csv) · [Paired tests](experiments/results/dispatch_budget/paired.csv) · [Seeds and timings](experiments/results/dispatch_budget/timing.csv) |
| How sensitive is the score to the late-delivery penalty? | [Fixed-plan rescoring](docs/paper_revision/deadline_weight_sensitivity/summary.csv) |

### Beijing and Chengdu

The same 60 scenarios support both ALNS comparisons. The two budgets below use the same recorded search trajectories. Each scenario contributes equally to the mean delivery time. Delivered counts are summed over 1,200 assigned tasks.

| Allocator | Mean delivery time (s) | Makespan (s) | Delivered | Energy per assigned task (Wh) |
|---|---:|---:|---:|---:|
| TF-City | 275.38 | 698.78 | 1,180 | 24.4411 |
| ALNS, 500 iterations | 265.78 | 621.69 | 1,174 | 24.2414 |
| ALNS, 500 ms | 265.51 | 627.21 | 1,176 | 24.3245 |
| ALNS, 1,000 ms | 265.53 | 621.49 | 1,174 | 24.2793 |

Median time to the first complete set of task queues was 12.26 ms for TF-City and 162.81 ms for ALNS. This measures the allocation step alone. At 25, 50 and 100 ms only TF-City produced a complete plan in time. At 500 and 1,000 ms both methods did so in every scenario.

## Run the code

Use a fresh virtual environment. The CPU dispatch study recorded Python 3.12.13 and PyTorch 2.11.0+cu128. See [reproduction notes](REPRODUCING.md) for dependency versions, model files, input data and experiment commands.

```sh
python -m pip install -r requirements.txt
python main.py show-config
python -m pytest -q tests/test_stage10b2_resource_dominance.py tests/test_stage13b_energy_bound.py tests/test_stage13c_full_leg_battery.py
```

The optional checkpoint archive extracts into `experiments/checkpoints/`. Verify the 20 model files before loading them.

```sh
python verify_release.py --models
```

## Source map

- [Transformer](transformer/) and [task planning](task_planning/) implement scoring, service order, decoding and [ALNS](task_planning/alns.py).
- [Environment](environment/), [UAV](uav/) and [execution](execution/) define the maps, flight model, mission simulation and return checks.
- [Planner](planner/) implements 3D search. The learned heuristic appears in a separate benchmark comparison.
- [Evaluation](evaluation/), [manifests](experiments/manifests/), [configuration](configs/) and [tests](tests/) specify experiment protocols and checks.
- [Spatial rendering](paper_figures/) includes plotting utilities. The results tables and training records are available independently of the maps.

See [Reproducing the results](REPRODUCING.md) for metric definitions and third-party data sources. Raw map tiles, building caches, manuscript files and development history are excluded.

## Licensing

The project code is available under [MIT](LICENSE). Original results tables are available under [CC BY 4.0](DATA_LICENSE.md). See the [data and attribution notes](DATA_LICENSE.md) for the scope of these licenses.

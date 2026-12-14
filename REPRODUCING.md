# Reproducing the study

## 1. Inspect the archived measurements

Keep an unchanged copy of the download. Run `python verify_release.py` before running any application that writes files. It checks SHA-256 digests, inputs referenced by the evidence tables, the model identifiers, the complete allocation and deadline grids, scene identifiers, timing seeds and replayed queues. It does not train a network, rerun simulations or recompute significance tests.

- `paper_evidence/A*` uses the five training runs with seeds 17, 29, 43, 61 and 79. `experiments/logs/stage75_final_evaluation.json` contains the individual test scores. The late-delivery sensitivity analysis reuses the saved plans and varies the penalty from 100 to 200 to 400. See `docs/paper_revision/deadline_weight_sensitivity/rescore.py`.
- `B*` reports the planner benchmark over 300 synthetic scenes. An expansion cap is a search limit. A capped search does not establish infeasibility.
- `C*` and `I3*` use the corrected 120-pair delivery study under `experiments/results/stage11c1r_system_final/`. Energy per delivered task includes energy spent on unsuccessful attempts.
- `D*` covers the 900 m single-leg city experiment. `E*` and `I2*` cover zero-shot transfer. `F*`, `G*` and `I1*` cover the subsequent five-arm study. `H*` lists source provenance. Its small-window diagnostic measurements have their own scope.
- For the held-out city comparisons, task completion uses delivered / assigned. Energy per assigned task uses total energy spent / assigned. `M0` = Greedy, `M1` = TF-Synth, `M2` = TF-City, `M2b` = TF-AGL, `M3` = TF-Geom. The original synthetic city baseline uses `stage74a_lambda025_seed17_allocator_best.pt`, distinct from the five allocation test checkpoints.
- In the ALNS files, `ordinal` joins Beijing 57000–57029 and Chengdu 57100–57129 across runs. Each scenario seed is `900000000 + 7919 * ordinal`. ALNS uses the ordinal as its random seed. TF-City uses the selected M2 checkpoint from training seed 43. See `experiments/results/dispatch_budget/timing.csv` for all three repetitions.
- In the paired CSVs, wins and losses are relative to `arm_a` and account for metric direction. `delta_pair` is the number of positive minus negative within-scene differences (A minus B), divided by all pairs including ties. Positive means A was numerically larger more often. For delivery time this favors B. The paired Wilcoxon p-values are two-sided and unadjusted. Standard cross-sample Cliff's delta in the synthetic delivery study has a different definition.
- The fixed-iteration run and deadline study share scenarios. Deadline rows with no complete plan have missing delivery metrics. Only compare delivery quality on matched feasible deadlines.

## 2. Environment and inputs

The dependency pins in `requirements.txt` describe the release checking environment. Python 3.12.13 and PyTorch 2.11.0+cu128 are recorded by the deadline study, which times warm, serial, single-threaded CPU dispatch. Timings depend on hardware and software. The exact machine for an earlier planner benchmark is not inferred from this environment.

Extract `MT-BP-LHA-checkpoints.zip` in the repository root. Each file should be directly under `experiments/checkpoints/`. Check with `python verify_release.py --models`. The model index includes five allocation runs, one synthetic transfer baseline, nine city training runs and five static-feature heuristic runs. The model selection records are in `experiments/results/stage15_training/`. The selected city networks carry their training normalization. Only load model files from a trusted source.

The synthetic allocation and heuristic samples are under `data/`. For geographic experiments obtain the [external inputs](DATA_LICENSE.md) separately. `paper_evidence/H_city_data_provenance.csv` lists tile names, DEM hashes, projected coordinates and cache identifiers. The six city caches use 4,400 m GBA coverage around the registered centers. This is the input coverage, not the evaluation window size.

After reviewing the data terms and network requirements, the following example prepares the GBA cache for the two test cities. Downloads can be large.

```python
from evaluation.stage12b_gba_build import build_city
for city in ("beijing", "chengdu"):
    build_city(city, extent_m=4400)
```

Check the files under `data/real_city/<city>/raw/gba/`. The city importer in `evaluation/stage14_real_city_allocator.py` reads cached OSM data or queries Overpass, and uses `FabdemProvider` for bare-earth terrain. Without a GBA cache the importer can fall back to other height sources. Re-fetching live maps may change individual buildings. Check provenance against the archived records before comparing results. The original raw map snapshots and city training bundles are not distributed. Exact replay from current external data is not guaranteed.

## 3. Experiment entry points

Run experiments in a **separate working copy**. Existing files may cause the runners to resume, skip completed scenarios, reject a nonmatching environment or overwrite reports. Keep the archived version for verification. Several historical scripts enforce original run signatures including exact Python version and Windows path separators. The read-only verifier is independent of those platform-specific launch checks.

| Experiment | Entry point |
|---|---|
| Synthetic planning | `python -m evaluation.run_stage11a_benchmark` |
| Synthetic delivery | `evaluation.stage11c1r_system.run_all` |
| Larger city windows | `evaluation.stage13d_promotion.run_cohort` |
| Zero-shot city delivery | `evaluation.stage14_real_city_allocator.run_formal` |
| City datasets and fitting | `evaluation.stage15_dataset.run_split` and `evaluation.stage15_training.train_one` |
| Five-arm test | `evaluation.stage15_final_test.run_final` |

For a fresh ALNS comparison, start with empty `experiments/results/alns_city/` and `experiments/results/dispatch_budget/` in the working copy. Retain `experiments/results/stage15_final_test/` and the model files. Prepare the map inputs first. Run from the project root.

```sh
python -m evaluation.alns_city --workers 6
python -m evaluation.alns_city_summary
python -m evaluation.dispatch_budget
python -m evaluation.dispatch_replay --workers 6
python -m evaluation.dispatch_summary
```

The dispatch budget command records the CPU traces. The replay command simulates distinct decisions with the common flight planner. The worker count for replay does not set the number of timing threads.

Internal stage names and historical commit hashes in experiment files identify protocols in the research workspace. This distribution has independent version history. One historical validation launcher resolves its root relative to the release. Local root paths in six diagnostic JSON files were replaced by relative paths. The quantitative result tables and selected model bytes are preserved.

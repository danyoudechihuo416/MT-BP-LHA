"""Post-hoc rescoring of saved allocation plans. Run with Python and NumPy."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
LOG = OUT.parents[2] / "experiments" / "logs"
FIELDS = {
    "w_energy": "total_energy_wh", "w_time": "completion_time_s",
    "w_balance": "workload_imbalance", "w_risk": "battery_risk",
    "w_deadline_penalty": "deadline_violations", "w_infeasible_penalty": "unassigned",
}
GREEDY = ("greedy_nearest", "balanced_feasible_greedy")


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    inputs = {name: (LOG / f"stage75_final_{name}.json").read_bytes()
              for name in ("evaluation", "summary")}
    raw, final = (json.loads(inputs[name]) for name in ("evaluation", "summary"))
    prov = raw["provenance"]
    weights = prov["objective_weights"]
    assert weights == final["provenance"]["objective_weights"]
    assert weights["w_deadline_penalty"] == 200 and prov["training_seeds"] == [17, 29, 43, 61, 79]
    runs = [f"transformer_seed{s}" for s in prov["training_seeds"]]
    methods = [*runs, *GREEDY, "hybrid_expert"]
    records = raw["per_scenario"]
    ids = [row["seed"] for row in records[GREEDY[0]]]
    assert len(set(ids)) == len(ids) == prov["n_scenarios"] == 300
    base, late = {}, {}
    for name in methods:
        lookup = {row["seed"]: row for row in records[name]}
        assert len(records[name]) == len(ids) and set(lookup) == set(ids)
        rows = [lookup[s] for s in ids]
        base[name] = np.array([row["J"] for row in rows])
        rebuilt = [sum(weights[key] * row[field] for key, field in FIELDS.items()) for row in rows]
        np.testing.assert_allclose(rebuilt, base[name], rtol=0, atol=1e-9)
        late[name] = np.array([row["deadline_violations"] for row in rows])

    # The registered scenario order is kept for the paired bootstrap.
    draws = np.random.default_rng(2026).integers(0, len(ids), size=(10000, len(ids)))
    summary, detail = [], []
    for penalty in (200, 100, 400):  # verify the original setting first
        score = {name: base[name] + (penalty - 200) * late[name] for name in methods}
        transformer = np.stack([score[name] for name in runs]).mean(axis=0)
        means = {"transformer": transformer.mean(),
                 **{m: score[m].mean() for m in (*GREEDY, "hybrid_expert")}}
        if penalty == 200:
            expected = {"transformer": final["headline"]["transformer_5seed"]["J"]["mean"],
                        **{m: final["baselines"][m]["J"] for m in (*GREEDY, "hybrid_expert")}}
            np.testing.assert_allclose(list(means.values()), list(expected.values()), rtol=0, atol=1e-9)
        for name in GREEDY:
            diff = transformer - score[name]
            wins, losses = (diff < -1e-9).sum(), (diff > 1e-9).sum()
            ties = len(ids) - wins - losses
            mean, median = diff.mean(), np.median(diff)
            lo, hi = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
            if penalty == 200:
                ref = final["paired_statistics"][name]
                np.testing.assert_allclose([mean, median, lo, hi],
                    [ref["mean_diff"], ref["median_diff"], *ref["bootstrap_ci95_mean_diff"]],
                    rtol=0, atol=1e-9)
                assert (wins,ties,losses) == (ref["wins_first_better"],ref["ties"],ref["losses_first_worse"])
            summary.append(dict(deadline_weight=penalty, baseline=name, n=len(ids),
                **{"mean_"+m: v for m,v in means.items()},
                mean_paired_diff=mean, median_paired_diff=median, ci95_low=lo, ci95_high=hi,
                improvement_pct=-100*mean/means[name], wins=wins, ties=ties, losses=losses,
                mean_score_rank=" < ".join(sorted(means, key=means.get))))
        for i, seed in enumerate(ids):
            detail.append(dict(deadline_weight=penalty, scenario_seed=seed,
                transformer=transformer[i], **{m: score[m][i] for m in methods},
                **{"diff_vs_"+m: transformer[i]-score[m][i] for m in GREEDY}))
    save("summary.csv", sorted(summary, key=lambda r:r["deadline_weight"]))
    save("scenario_scores.csv", sorted(detail, key=lambda r:(r["deadline_weight"],r["scenario_seed"])))
    for key, data in inputs.items():
        print(key, hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()

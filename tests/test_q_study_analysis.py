from falling_blocks.q_study_report import METRICS, across_seeds, factorial, long_differences, panel_statistics


def episode(lines):
    return {key: lines for key in METRICS if key not in ("clear_episode", "multi_clear_episode")} | {
        "clears_1": lines, "clears_2": int(lines >= 2), "clears_3": 0, "clears_4": 0,
    }


def test_paired_analysis_uses_learning_runs_and_keeps_benchmark_budget_distinct():
    short = []
    for seed in range(5):
        offsets = (0, 1 + seed, 2, 5 + seed)
        for factor, offset in zip("ABCD", offsets):
            for split in "SL":
                for role in ("million", "selected"):
                    raw = [{**episode(offset + seed), "budget_reached": 1},
                           {**episode(0), "budget_reached": 0}]
                    short.append({"phase": "short", "seed": seed, "split": split, "role": role,
                                  "factor": factor, **panel_statistics(raw)})
    rows, summary = factorial(short)
    paired = [r for r in rows if (r["split"], r["role"], r["metric"], r["effect"])
              == ("S", "million", "lines", "PER")]
    assert [r["difference"] for r in paired] == [1, 1.5, 2, 2.5, 3]
    interaction = next(r for r in summary if (r["split"], r["role"], r["metric"], r["effect"])
                       == ("S", "million", "lines", "interaction"))
    assert interaction["mean"] == 1 and interaction["sd"] == 0
    budget = next(r for r in across_seeds(short) if r["metric"] == "budget_reached")
    assert budget["n_seeds"] == 5 and budget["mean"] == .5
    extended = {**short[0], "phase": "long", "role": "m1000000", "placements": 1_000_000}
    later = {**extended, "role": "m5000000", "placements": 5_000_000, "lines_mean": 7}
    assert next(r for r in long_differences([extended, later]) if r["metric"] == "lines")["difference"] == 7

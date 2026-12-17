import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from falling_blocks.phase21 import inputs, load, seed_directory
from falling_blocks.q_reproducibility import (
    METRICS, ROLES, aggregate, collapse_events, contrasts, exact_sign,
    rank_correlation, validation_panel,
)

ROOT = Path(__file__).resolve().parents[1]


def test_seed_roots_freeze_other_phase2_settings(tmp_path):
    config = load(ROOT / "configs/phase2.json")
    fixed = load(ROOT / "configs/phase2-execution.json")["selected"]
    settings = load(ROOT / "configs/phase21.json")
    original, output = tmp_path / "original", tmp_path / "reproduction"
    for name in config["conditions"]:
        path = original / name / "done.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"placements": config["pieces"],
                                    "metadata": {"config": config, **fixed}}))
    compare = original / "comparison"
    compare.mkdir()
    done = compare / "done.json"
    done.write_text(json.dumps({"episodes": 3000}))
    before = {path: path.read_bytes() for path in original.rglob("*.json")}
    manifest = inputs(settings, output, original)
    assert manifest["phase2"] == config
    for seed in settings["additional_seeds"]:
        assert load(seed_directory(output, seed) / "config.json") == config | {"seed": seed}
    assert set(path.name for path in output.glob("seed-*")) == {
        f"seed-{seed}" for seed in settings["additional_seeds"]
    }
    assert {path: path.read_bytes() for path in original.rglob("*.json")} == before
    with pytest.raises(ValueError, match="changed"):
        inputs(settings | {"concurrent_runs": 2}, output, original)


def test_seed_statistics_weight_roots_equally():
    rows = []
    for seed, score, episodes in ((1, 1, 200), (2, 3, 400), (3, 5, 800)):
        row = {"condition": "DQN-A", "role": "million", "split": "S",
               "seed": seed, "episodes": episodes}
        for metric in METRICS:
            row[f"{metric}_mean"] = score
            row[f"{metric}_median"] = score - 1
        rows.append(row)
    summary = aggregate(rows)
    score = next(r for r in summary if r["metric"] == "score" and r["within_seed"] == "mean")
    assert [score[k] for k in ("n_seeds", "mean", "sd", "min", "max")] == [3, 3, 2, 1, 5]
    score_median = next(r for r in summary if r["metric"] == "score" and r["within_seed"] == "median")
    assert score_median["median"] == 2
    with pytest.raises(ValueError, match="Duplicate"):
        aggregate(rows + rows[:1])


def test_collapse_detection_requires_a_peak_and_two_consecutive_drops():
    rules = load(ROOT / "configs/phase21.json")["collapse"]
    result = collapse_events(list(enumerate([0., 0.45, 0., 0., 0.6, 0.3, 0.5, 0.3, 0.15])), rules)
    assert result["collapse_events"] == 1
    assert result["first_collapse_at"] == 8
    assert result["collapsed_at_million"]
    assert result["improved_from_start"]
    recovered = collapse_events([(0, 0.), (1, 0.75), (2, 0.08), (3, 0.1), (4, 0.7)], rules)
    assert recovered["collapse_events"] == 1
    assert not recovered["collapsed_at_million"]


def test_paired_contrasts_and_rank_correlation():
    rows, diagnostics = [], []
    for seed in range(5):
        for algorithm in ("DQN", "DDQN"):
            for i, suffix in enumerate("ABC"):
                name = f"{algorithm}-{suffix}"
                diagnostics.append({"seed": seed, "condition": name, "reward_rate": 0.001 * seed})
                for role in ROLES:
                    for split in ("S", "L"):
                        rows.append({"seed": seed, "condition": name, "gamma": (0.95, 0.99, 0.995)[i],
                                     "role": role, "split": split,
                                     "lines_mean": seed + i + float(algorithm == "DQN")})
    pairs, trends, correlations = contrasts(rows, diagnostics)
    assert all(p["positive"] == 5 and p["two_sided_sign_p"] == 0.0625 for p in pairs)
    assert all(t["strictly_increasing"] == 5 and t["mean_high_minus_low"] == 2 for t in trends)
    assert all(r["spearman_reward_rate_vs_lines"] == pytest.approx(1) for r in correlations)
    assert exact_sign([0, 0])["two_sided_sign_p"] == 1
    assert rank_correlation([1, 1, 1], [0, 1, 2]) is None


def test_validation_q_panel_is_reproducible_and_legal():
    observation, mask = validation_panel(10000)
    again, legal = validation_panel(10000)
    assert observation.shape[1] == 222 and mask.shape[1] == 80
    assert len(mask) > 20 and mask.any(axis=1).all()
    np.testing.assert_array_equal(observation, again)
    np.testing.assert_array_equal(mask, legal)

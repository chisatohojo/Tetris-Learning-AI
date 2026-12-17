import json
from copy import deepcopy
from pathlib import Path

import pytest

pytest.importorskip("torch")

from falling_blocks.phase21 import load, seed_directory
from falling_blocks.phase22 import manifest_for, prepare
from falling_blocks.q_high_discount import PAIRS, paired_differences, validation_ranking
from falling_blocks.q_training import seeds_for

ROOT = Path(__file__).resolve().parents[1]


def fixture_manifest(tmp_path):
    settings = load(ROOT / "configs/phase22.json")
    previous = tmp_path / "phase21"
    (previous / "analysis").mkdir(parents=True)
    old_settings = load(ROOT / "configs/phase21.json")
    (previous / "manifest.json").write_text(json.dumps({
        "phase2": load(ROOT / "configs/phase2.json"),
        "execution": load(ROOT / "configs/phase2-execution.json")["selected"],
        "protocol": load(ROOT / "configs/phase1.json"),
        "source_hashes": {},
        "settings": old_settings,
    }))
    (previous / "analysis/done.json").write_text(json.dumps({
        "training_seeds": [old_settings["original_seed"], *old_settings["additional_seeds"]],
        "models": 30, "additional_placements": 24_000_000,
    }))
    return settings, previous


def test_new_training_changes_only_condition_slots_and_training_roots(tmp_path):
    settings, previous = fixture_manifest(tmp_path)
    manifest = manifest_for(settings, previous)
    original = manifest["base"]
    new = manifest["training"]
    assert {k: v for k, v in new.items() if k != "conditions"} == {
        k: v for k, v in original.items() if k != "conditions"
    }
    assert tuple(new["conditions"]) == (*original["conditions"], "DQN-D", "DQN-E")
    for seed in manifest["training_seeds"]:
        old_seeded = original | {"seed": seed}
        new_seeded = new | {"seed": seed}
        compare = seeds_for(old_seeded, "DQN-C", 8)
        for name in ("DQN-D", "DQN-E"):
            derived = seeds_for(new_seeded, name, 8)
            assert derived[0] != compare[0]
            assert derived[1:3] == compare[1:3]
            assert [s.state for s in derived[3]] == [s.state for s in compare[3]]
    output = tmp_path / "phase22"
    output.mkdir()
    prepare(output, manifest)
    for seed in manifest["training_seeds"]:
        assert load(seed_directory(output, seed) / "config.json") == new | {"seed": seed}
    with pytest.raises(ValueError, match="changed"):
        prepare(output, manifest | {"schema": 0})


def test_reserved_evaluation_remains_outside_benchmark_and_validation(tmp_path):
    settings, previous = fixture_manifest(tmp_path)
    manifest = manifest_for(settings, previous)
    assert manifest["inherited"]["protocol"]["seeds"]["final"] == [20000, 20199]
    assert settings["reserved_evaluation"]["seed_range"] == [30000, 30199]
    invalid = deepcopy(settings)
    invalid["reserved_evaluation"]["seed_range"] = [20000, 20199]
    with pytest.raises(ValueError, match="overlaps"):
        manifest_for(invalid, previous)
    invalid = deepcopy(settings)
    invalid["reserved_evaluation"]["status"] = "executed"
    with pytest.raises(ValueError, match="reserved"):
        manifest_for(invalid, previous)


def test_validation_ranking_uses_one_observation_per_seed_and_ignores_benchmark():
    rows = []
    for seed in range(5):
        for name, gamma, value in (("DQN-C", 0.995, 2), ("DQN-D", 0.9975, 3), ("DQN-E", 0.999, 3)):
            rows.append({"condition": name, "gamma": gamma, "seed": seed,
                         "lines": value, "pieces": value * 10, "score": value * 10,
                         "formal_lines": 9 if name == "DQN-C" else 0})
    order = validation_ranking(rows)
    assert [r["condition"] for r in order] == ["DQN-D", "DQN-E", "DQN-C"]
    with pytest.raises(ValueError, match="five different"):
        validation_ranking(rows + rows[:1])


def test_pairing_uses_identical_roots_and_evaluation_roles():
    rows = [
        {"seed": seed, "condition": name, "role": role, "split": split,
         **{f"{metric}_mean": value + seed for metric in ("score", "lines", "pieces", "lines_per_100")}}
        for seed in (5, 20, 25, 98, 109) for role in ("million", "selected")
        for split in ("S", "L") for name, value in (("DQN-C", 3), ("DQN-D", 5), ("DQN-E", 2))
    ]
    result = paired_differences(rows)
    assert len(result) == len(PAIRS) * 2 * 2 * 4
    group = next(r for r in result if (r["candidate"], r["reference"]) == ("DQN-D", "DQN-C"))
    assert (group["n_seeds"], group["mean_difference"], group["positive"]) == (5, 2, 5)

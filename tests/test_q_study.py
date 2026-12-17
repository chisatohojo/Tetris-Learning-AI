from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from falling_blocks.phase21 import load, save
from falling_blocks.q_memory import GIB, Headroom, allocation_failure, lower_cap, windows_commit
from falling_blocks.q_study import config_for, manifest_for
from falling_blocks.q_study_evaluation import rank_conditions
from falling_blocks import q_study_scheduler
from falling_blocks.q_study_scheduler import MINIMUM
from falling_blocks.q_training import train as train_legacy
from falling_blocks.q_variant_training import check_extension, load_recovery, train, training_metadata
from test_q_learning import short_config

PER = {"alpha": .6, "beta_start": .4, "beta_until": 1_000_000, "epsilon": 1e-6}


def equal_state(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal_state(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            equal_state(a, b)
    else:
        assert left == right


@pytest.mark.parametrize(("options", "device"), [({}, "cpu"), ({"per": PER, "deduplicate": True}, "cpu"),
    pytest.param({"per": PER, "deduplicate": True}, "cuda",
                 marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required"))])
def test_finished_budget_extension_matches_uninterrupted_training(tmp_path, options, device):
    full = short_config() | options
    limited = full | {"pieces": 24, "checkpoints": [0, 24]}
    extended = full | {"checkpoints": [24, 48]}
    kwargs = dict(workers=1, inference=device, seed_range=(10000, 10099), device_name=device)
    train(limited, tmp_path / "source", **kwargs)
    source = tmp_path / "source/recovery/0000024.pt"
    original_bytes = source.read_bytes()
    train(full, tmp_path / "continuous", **kwargs)
    train(extended, tmp_path / "extended", **kwargs, source=source, until=40)
    train(extended, tmp_path / "extended", **kwargs, source=source)
    assert source.read_bytes() == original_bytes
    a = load_recovery(tmp_path / "continuous/recovery")
    b = load_recovery(tmp_path / "extended/recovery")
    for field in ("online", "target", "optimizer", "replay", "exploration", "sampler", "torch", "updates"):
        equal_state(a[field], b[field])
    assert a["updates"] == 10
    for original, restored in zip(a["lanes"], b["lanes"]):
        equal_state(original.state(), restored.state())
        equal_state(original.rng.bit_generator.state, restored.rng.bit_generator.state)


def test_legacy_checkpoint_can_continue_in_separate_tree(tmp_path):
    continuous = short_config()
    old = continuous | {"pieces": 24, "checkpoints": [0, 24]}
    extended = continuous | {"checkpoints": [24, 48]}
    kwargs = dict(workers=1, inference="cpu", seed_range=(10000, 10099), device_name="cpu")
    train_legacy(old, "DQN-C", tmp_path / "legacy", monitor=False, **kwargs)
    train(continuous, tmp_path / "direct", **kwargs)
    train(extended, tmp_path / "continued", source=tmp_path / "legacy/recovery/0000024.pt", **kwargs)
    direct = load_recovery(tmp_path / "direct/recovery")
    resumed = load_recovery(tmp_path / "continued/recovery")
    for field in ("online", "target", "optimizer", "replay", "exploration", "sampler", "updates"):
        equal_state(direct[field], resumed[field])


def test_extension_only_allows_budget_and_milestones():
    short = short_config() | {"pieces": 1_000_000, "checkpoints": [1_000_000]}
    long = short | {"pieces": 5_000_000, "checkpoints": [1_000_000, 5_000_000]}
    args = (8, "cuda", (0, 9999), "cuda")
    original = training_metadata(short, *args)
    check_extension(original, training_metadata(long, *args))
    for changed in ({"learning_rate": .01}, {"per": PER}, {"deduplicate": True}, {"checkpoints": [5_000_000]}):
        with pytest.raises(ValueError):
            check_extension(original, training_metadata(long | changed, *args))


def test_windows_commit_and_scheduler_headroom():
    committed, limit = windows_commit()
    assert 0 < committed < limit
    peak = Headroom(GIB, 2 * GIB, GIB)
    prior = Headroom(8 * GIB, 11 * GIB, 7 * GIB)
    after = Headroom(7 * GIB, 9 * GIB, 6 * GIB)
    assert after.peak_use_since(prior) == peak
    assert after.allows(MINIMUM, peak)
    assert not Headroom(7 * GIB, 4 * GIB - 1, 6 * GIB).allows(MINIMUM, peak)
    assert lower_cap(3, 2) == 1
    assert lower_cap(3, 3) == 2
    assert allocation_failure("CUDA error: out of memory")
    assert allocation_failure("WinError 1455: paging file is too small")
    assert not allocation_failure("Checkpoint settings differ")


def test_scheduler_does_not_launch_with_commit_below_reserve(tmp_path, monkeypatch):
    blocked = Headroom(12 * GIB, 4 * GIB - 1, 8 * GIB)
    ticks = iter(range(12))
    monkeypatch.setattr(q_study_scheduler, "measure", lambda: (blocked, asdict(blocked)))
    monkeypatch.setattr(q_study_scheduler, "sleep", lambda _: None)
    monkeypatch.setattr(q_study_scheduler, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(q_study_scheduler, "launch", lambda *args: pytest.fail("unsafe launch"))
    manifest = {"settings": {"scheduler": {"parallel": 3, "startup_seconds": 24, "max_failures": 3,
                                            "idle_timeout_seconds": 1}}}
    _, failures = q_study_scheduler.run_queue(tmp_path, manifest, "short-train", [("B", 1)],
                                              lambda job: tmp_path, lambda job: False)
    assert failures == ["B-1"]
    assert '"event": "queue_blocked"' in (tmp_path / "scheduler.jsonl").read_text(encoding="utf-8")


def test_condition_selection_requires_all_learning_seeds_and_breaks_ties():
    rows = [{"factor": factor, "seed": seed, "lines": 5 if factor in "AC" else 4,
             "pieces": 7 if factor != "A" else 6, "score": 20 if factor == "B" else 10}
            for seed in range(5) for factor in "ABCD"]
    assert [r["factor"] for r in rank_conditions(rows, range(5))] == list("CABD")
    with pytest.raises(ValueError):
        rank_conditions(rows[:-1], range(5))


def test_frozen_manifest_excludes_independent_panel(tmp_path):
    root = Path(__file__).resolve().parents[1]
    settings = load(root / "configs/phase23-26.json")
    previous = {"phase2": load(root / "configs/phase2.json"), "protocol": load(root / "configs/phase1.json"),
                "execution": {"workers": 8, "inference": "cuda"}, "settings": {"collapse": {}}}
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    save(analysis / "done.json", {"training_seeds": settings["roots"], "models": 30})
    save(tmp_path / "manifest.json", previous)
    manifest = manifest_for(settings, tmp_path)
    assert all(upper < settings["reserved_evaluation"][0] for _, upper in manifest["protocol"]["seeds"].values())
    assert config_for(manifest, "D", settings["roots"][0], True)["pieces"] == 5_000_000
    altered = deepcopy(settings)
    altered["reserved_evaluation"][0] -= 1
    with pytest.raises(ValueError):
        manifest_for(altered, tmp_path)

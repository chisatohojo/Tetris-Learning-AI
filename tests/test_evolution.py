from itertools import count
from pathlib import Path
from random import Random

import neat
import numpy as np
import pytest

from falling_blocks.baselines import choose_action
from falling_blocks import evolution_training
from falling_blocks.env import FallingBlocks, Settings
from falling_blocks.evolution_evaluation import evaluate_run
from falling_blocks.evolution_monitor import values
from falling_blocks.evolution_policy import Dense, Score, Sparse, actor, ga_next, neat_next, neat_population
from falling_blocks.evolution_rollout import evaluate, event_replay
from falling_blocks.evolution_training import Evaluators, batch_plan, checkpoint, fresh, recover, restore, train
from falling_blocks.phase21 import load
from falling_blocks.q_equivalence import representative_mask
from falling_blocks.replay import verify

ROOT = Path(__file__).resolve().parents[1]
NEAT = ROOT / "configs/phase3-neat.ini"
SETTINGS = load(ROOT / "configs/phase3.json")
PROTOCOL = load(ROOT / "configs/phase1.json")


def test_policy_uses_canonical_legal_ids_and_public_input():
    model = Dense.create((222, 32, 80), np.random.default_rng(9))
    env = FallingBlocks(Settings("B"))
    observation, info = env.reset(seed=1040)
    legal = representative_mask(observation, info["action_mask"])
    action = actor(model, observation, info["action_mask"])
    assert legal[action]
    assert actor(model, observation | {"private_queue": [48, 66]}, info["action_mask"]) == action


def test_ga_elite_and_mutation_are_reproducible():
    rng = np.random.default_rng(4)
    population = [Dense.create((222, 8, 80), rng) for _ in range(8)]
    scores = dict(enumerate([0, 0, 0, 1, 0, 0, 0, 0]))
    a = ga_next(population, scores, np.random.default_rng(5), SETTINGS["ga"])
    b = ga_next(population, scores, np.random.default_rng(5), SETTINGS["ga"])
    assert a[0] is population[3]
    assert any(not np.array_equal(genome.layers[0][0], population[3].layers[0][0]) for genome in a[1:])
    for left, right in zip(a, b):
        np.testing.assert_array_equal(left.layers[0][0], right.layers[0][0])


def test_neat_fast_phenotype_and_species_match_upstream():
    population = neat_population(SETTINGS["conditions"]["NEAT-C"], 12, 50, NEAT)
    rng = np.random.default_rng(99)
    for _ in range(3):
        assert population.species.species
        for genome in list(population.population.values())[:4]:
            upstream = neat.nn.FeedForwardNetwork.create(genome, population.config)
            fast = Sparse.create(genome, population.config)
            vector = rng.random(222)
            np.testing.assert_allclose(fast.scores(vector), upstream.activate(vector), atol=1e-13, rtol=1e-13)
        neat_next(population, dict.fromkeys(population.population, 0.), rng)
    assert len(population.population) == 12
    assert any(len(g.nodes) > 80 for g in population.population.values())


def test_neat_fitness_ties_are_randomized_without_modifying_score():
    rng = Random(42)
    scores = [Score(10, rng.getrandbits(32)) for _ in range(8)]
    assert sum(scores) == 80 and all(float(score) == 10 for score in scores)
    assert sorted(scores) != scores and len({s.tie for s in scores}) == 8
    assert max(scores, key=lambda s: s).tie == max(s.tie for s in scores)


def test_random_ties_do_not_reset_neat_species_stagnation():
    population = neat_population(SETTINGS["conditions"]["NEAT-A"], 12, 222, NEAT)
    rng = np.random.default_rng(13)
    initial = set(population.species.species)
    for _ in range(4):
        neat_next(population, dict.fromkeys(population.population, 0.), rng)
    kept = initial & population.species.species.keys()
    assert kept
    for identifier in kept:
        species = population.species.species[identifier]
        assert species.last_improved == 0
        assert all(type(score) is float and score == 0 for score in species.fitness_history)


def test_neat_checkpoint_does_not_consume_next_node_identifier(tmp_path):
    state = fresh(SETTINGS, "NEAT-A", 12, NEAT)
    live = state["population"].config.genome_config
    live.node_indexer = count(500)
    checkpoint(tmp_path, state, {"purpose": "test"})
    saved = recover(tmp_path, {"purpose": "test"})["population"].config.genome_config
    assert next(live.node_indexer) == next(saved.node_indexer) == 500
    with pytest.raises(ValueError):
        recover(tmp_path, {"purpose": "different"})


def test_budget_boundaries_distinguish_complete_episodes():
    model = Dense.create((222, 8, 80), np.random.default_rng(11))
    assert batch_plan(list(range(8)), 56, 8, 40) == ([0], 40)
    assert batch_plan([1, 2], 3, 8, 40) == ([1], 3)
    full = evaluate((model, (106, 107), 1000, 2000, ()))
    assert len(full) == 2 and not any(r[-1] for r in full)
    early = evaluate((model, (106, 107), 1000, 1, ()))
    assert len(early) == 1 and early[0][2] == 1 and early[0][-1]


@pytest.mark.parametrize("method", ["GA-A", "NEAT-A"])
def test_resume_preserves_panel_and_champions_and_exact_budget(tmp_path, method):
    config = SETTINGS | {"pieces": 2331, "population": 8, "episodes": 2, "episode_cap": 70}
    original, interrupted = tmp_path / "direct", tmp_path / "resumed"
    arguments = (config, PROTOCOL, method, 77, NEAT)

    class Interrupt(Evaluators):
        def __init__(self):
            super().__init__(1, guard=False)
            self.calls = 0

        def __call__(self, tasks):
            self.calls += 1
            if self.calls == 4:
                raise RuntimeError("test interruption")
            return super().__call__(tasks)

    straight = train(original, *arguments, Evaluators(1, guard=False))
    with pytest.raises(RuntimeError, match="test interruption"):
        train(interrupted, *arguments, Interrupt())
    joined = train(interrupted, *arguments, Evaluators(1, guard=False))
    assert straight["placements"] == joined["placements"] == 2331
    assert sum((r["full"] for r in straight["generations"])) >= 2
    assert len(joined["generations"]) == len(straight["generations"])
    for x, y in zip(straight["generations"], joined["generations"]):
        assert x["panel"] == y["panel"] and x["fitness"] == y["fitness"] and x["full"] == y["full"]
    assert len(list((interrupted / "recovery").glob("g*.pkl"))) == 2
    for x in (original / "models").glob("*.pkl"):
        for left, right in zip(restore(x)["model"].layers, restore(interrupted / "models" / x.name)["model"].layers):
            for a, b in zip(left, right):
                np.testing.assert_array_equal(a, b)


def test_actual_line_event_is_reproducible(tmp_path):
    env = FallingBlocks(Settings("B"))
    observation, info = env.reset(seed=10001)
    actions = []
    rng = np.random.default_rng(4)
    for _ in range(100):
        action = choose_action("H-B3", observation, info["action_mask"], rng)
        actions.append(action)
        observation, _, _, _, info = env.step(action)
        if info["lines_cleared"]:
            break
    event = event_replay(tmp_path, "first_clear", (10001, bytes(actions), info["lines_cleared"]), {"event": "test"})
    with (tmp_path / event).open(encoding="utf-8") as stream:
        assert verify(stream)["reason"] in {"user_quit", "top_out"}


def test_dashboard_renders_whole_run_and_per_run_budget():
    state = {"phase": "3.1", "placements": 3_000_000, "total_pieces": 30_000_000, "run_pieces": 250_000,
             "run_budget": 1_000_000, "remaining_s": 120}
    hw = dict(cpu_pct=70., ram_used=11 * 2**30, ram_total=16 * 2**30, commit_free=4 * 2**30, commit_limit=32 * 2**30)
    progress, rows = values(state, hw, 1024)
    assert progress == 10
    assert "25.00%" in rows["現ラン・固定ピース"] and "4.00 GiB" in rows["Windowsコミット残量"]
    _, evaluation = values(state | {"stage": "正式評価"}, hw, 1024)
    assert "100.00%" in evaluation["現ラン・固定ピース"]
    _, finished = values(state | {"stage": "完了"}, hw, 1024)
    assert finished["現ラン・固定ピース"] == "—"


def test_windows_commit_guard_admits_only_workers_that_fit(monkeypatch):
    fit = evolution_training.GIB
    monkeypatch.setattr(evolution_training, "windows_commit", lambda: (9 * fit, int(13.39 * fit)))
    monkeypatch.setattr(evolution_training.psutil, "virtual_memory", lambda: type("Memory", (), {"available": 6 * fit})())
    assert evolution_training.memory_ready(12, wait=0) == 3
    monkeypatch.setattr(evolution_training, "windows_commit", lambda: (9 * fit, 13 * fit))
    with pytest.raises(MemoryError):
        evolution_training.memory_ready(12, wait=0)


def test_official_evaluation_reuses_matching_checkpoints_and_verifies_replays(tmp_path):
    config = SETTINGS | {"pieces": 1024, "population": 8, "episodes": 2, "episode_cap": 40}
    protocol = PROTOCOL | {
        "seeds": {"train": [0, 12], "validation": [11_000, 11_002], "final": [12_000, 12_003]},
        "conditions": {"S": {"episodes": 4, "piece_limit": 35}, "L": {"episodes": 2, "piece_limit": 70}},
    }
    pool = Evaluators(1, guard=False)
    train(tmp_path, config, protocol, "GA-A", 79, NEAT, pool)
    result = evaluate_run(tmp_path, protocol, pool)
    assert result == evaluate_run(tmp_path, protocol, pool)
    expected = {result["final"]["generation"], result["selected"]["generation"]}
    assert len(result["benchmark"]) == 2 * len(expected)
    assert {r["generation"] for r in result["benchmark"]} == expected
    for row in result["benchmark"]:
        for name in row["replays"].values():
            with (tmp_path / name).open(encoding="utf-8") as stream:
                assert verify(stream)["reason"] in {"piece_limit", "top_out"}

"""Undo only the clipped tail of a Phase 3 evolution checkpoint."""

from copy import deepcopy
from time import perf_counter

import numpy as np

from .evolution_training import checkpoint, models_for, restore, store_generation
from .phase21 import load, save


def prepare_panel(state, spec):
    start, end = spec["protocol"]["seeds"]["train"]
    count = spec["settings"]["episodes"]
    state["panel"] = state["env"].choice(np.arange(start, end + 1), count, replace=False).tolist()
    state["order"] = state["rng"].permutation(tuple(models_for(state["population"]))).tolist()


def verify_population(left, right):
    for key in ("generation", "library"):
        if left[key] != right[key]:
            raise ValueError(f"Reproduction diverged: {key}")
    a, b = left["population"], right["population"]
    if isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            for u, v in zip(x.layers, y.layers):
                for m, n in zip(u, v):
                    np.testing.assert_array_equal(m, n)
    else:
        def fingerprint(p):
            return (p.generation, str(p.config.genome_config.node_indexer),
                    str(p.reproduction.genome_indexer), vars(p.reproduction.innovation_tracker),
                    p.species.genome_to_species, list(p.species.species),
                    [(k, s.last_improved, s.fitness_history, s.representative.key)
                     for k, s in p.species.species.items()],
                    [(k, [vars(n) for n in g.nodes.values()], [vars(c) for c in g.connections.values()])
                     for k, g in p.population.items()])
        if fingerprint(a) != fingerprint(b):
            raise ValueError("Reproduced NEAT genomes, innovations or species differ")


def extend(source, folder, spec, pool, *, legacy=True):
    """Replay the preceding generation to recover the pre-ranking RNG exactly."""
    if (folder / "extension.json").exists():
        return load(folder / "extension.json")
    started = perf_counter()
    payload = restore(source / "recovery/complete.pkl")
    terminal = payload["state"]
    old = payload["specification"]
    budget = old["settings"]["pieces"]
    if (spec != old | {"settings": old["settings"] | {"pieces": spec["settings"]["pieces"]}}
            or spec["settings"]["pieces"] <= budget or terminal["spent"] != budget):
        raise ValueError("Only the placement limit may increase")
    g = terminal["generation"]
    replayed = replaced = checked = 0
    if terminal["epochs"][-1]["full"]:
        state = terminal
    else:
        previous = restore(source / f"recovery/g{g-1:06}.pkl")
        partial = restore(source / f"recovery/g{g:06}.pkl")
        if previous["specification"] != old or partial["specification"] != old:
            raise ValueError("Inconsistent rolling checkpoints")
        state = previous["state"]
        if state["panel"] is not None or state["generation"] != g - 1:
            raise ValueError("Expected the preceding generation start")
        # Phase 3 advanced this counter once per save. Reproduce the old live
        # state at the two generation starts, excluding artificial tail saves.
        neat = not isinstance(state["population"], list)
        if neat and legacy:
            next(state["population"].species.indexer)
        prepare_panel(state, old)
        cap = old["settings"]["episode_cap"]
        models = models_for(state["population"])
        games = pool([(models[k], state["panel"], cap, cap * len(state["panel"]), ()) for k in state["order"]])
        state["results"] = {k: [game[:3] for game in group] for k, group in zip(state["order"], games)}
        replayed = sum(game[2] for group in games for game in group)
        state["spent"] += replayed
        store_generation(folder, state, models, old["settings"], True)
        if neat and legacy:
            next(state["population"].species.indexer)
        expected = terminal["epochs"][-2]
        if any(state["epochs"][-1][k] != expected[k] for k in ("panel", "fitness", "placements")):
            raise ValueError("Last complete generation did not reproduce")
        verify_population(state, terminal)
        if neat and str(state["population"].species.indexer) != str(partial["state"]["population"].species.indexer):
            raise ValueError("Unexpected species counter at budget boundary")
        prepare_panel(state, old)
        if (any(state[k] != terminal[k] for k in ("order", "panel"))
                or state["env"].bit_generator.state != terminal["env"].bit_generator.state):
            raise ValueError("Environment or evaluation order mismatch")
        check = deepcopy(state["rng"])
        eligible = [k for k, v in terminal["results"].items() if len(v) == len(state["panel"])]
        if eligible:
            check.permutation(tuple(eligible))
        if check.bit_generator.state != terminal["rng"].bit_generator.state:
            raise ValueError("Unexpected RNG consumption at the budget boundary")
        # Keep all naturally completed evaluations. Re-evaluate the last
        # individual from its first game, even if just one game was clipped.
        terminal["rng"] = state["rng"]
        if neat:
            terminal["population"].species.indexer = state["population"].species.indexer
        state = terminal
        state["epochs"].pop()
        state["clipped"] = False
        last = next(reversed(state["results"]))
        short = state["results"].pop(last)
        replaced = sum(game[2] for game in short)
        model = models_for(state["population"])[last]
        check_games = pool([(model, state["panel"], cap, replaced, ())])[0]
        checked = sum(game[2] for game in check_games)
        if [game[:3] for game in check_games] != short or last != state["order"][len(state["results"])]:
            raise ValueError("Clipped individual did not reproduce")
        state["spent"] -= replaced
        state["evaluations"] -= 1
        state["episodes"] -= len(short)
        if state["spent"] != expected["placements"] + sum(v[2] for games in state["results"].values() for v in games):
            raise ValueError("Placement ledger mismatch")
    record = dict(source_budget=budget, generation=g, resume_at=state["spent"], replaced=replaced,
                  audit_full=replayed, audit_tail=checked, extra_compute=replayed + checked + replaced,
                  source_s=state["elapsed_s"], verification_s=perf_counter() - started)
    checkpoint(folder, state, spec)
    save(folder / "extension.json", record)
    return record

"""Deterministic population evaluation, exact piece budgets, and recovery."""

import pickle
import random
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from multiprocessing import get_context
from time import monotonic, sleep

import numpy as np
import psutil

from .atomic import replace
from .evolution_policy import Dense, Sparse, ga_next, neat_next, neat_population
from .evolution_rollout import EVENTS, evaluate, evaluate_cuda, event_replay
from .phase21 import load, save
from .q_memory import GIB, run_lock, windows_commit


def dump(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
    replace(temporary, path)


def restore(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def memory_ready(workers, wait=1800):
    start = monotonic()
    while True:
        used, limit = windows_commit()
        available = psutil.virtual_memory().available
        for candidate in range(workers, 0, -1):
            if limit - used >= (4 + .12 * candidate) * GIB and available >= (1.5 + .10 * candidate) * GIB:
                return candidate
        if monotonic() - start >= wait:
            raise MemoryError("Windows commit/RAM unavailable for the evaluation pool")
        sleep(8)


class Evaluators:
    def __init__(self, workers, backend="cpu", guard=True):
        self.workers, self.backend, self.guard = workers, backend, guard
        self.pool = None
        self.last_guard = -1e9

    def __enter__(self):
        if self.guard:
            self.workers = memory_ready(self.workers)
        if self.backend == "cpu" and self.workers > 1:
            self.pool = ProcessPoolExecutor(self.workers, mp_context=get_context("spawn"))
        return self

    def __exit__(self, *_):
        if self.pool is not None:
            self.pool.shutdown(cancel_futures=True)
            self.pool = None

    def __call__(self, tasks):
        if self.backend == "cuda" and len(tasks) > 1:
            return evaluate_cuda(tasks)
        return self.map(evaluate, tasks)

    def map(self, function, tasks):
        if self.guard and monotonic() - self.last_guard >= 6:
            self.last_guard = monotonic()
            used, limit = windows_commit()
            ram = psutil.virtual_memory().available
            if self.workers > 1 and (limit - used < 4 * GIB or ram < GIB):
                self.__exit__()
                self.workers = max(1, self.workers // 2)
                self.__enter__()
        if self.pool is None:
            return list(map(function, tasks))
        return list(self.pool.map(function, tasks, chunksize=max(1, len(tasks) // (2 * self.workers))))


def fresh(settings, method, seed, neat_source):
    env_seed, evolution_seed, library_seed = np.random.SeedSequence(seed).spawn(3)
    env, rng = np.random.default_rng(env_seed), np.random.default_rng(evolution_seed)
    args = settings["conditions"][method]
    if method.startswith("GA-"):
        population = [Dense.create(args, rng) for _ in range(settings["population"])]
    else:
        population = neat_population(args, settings["population"], int(library_seed.generate_state(1)[0]), neat_source)
    return dict(population=population, env=env, rng=rng, library=random.getstate(), generation=0,
                panel=None, order=[], results={}, clipped=False, spent=0, evaluations=0, episodes=0, elapsed_s=0.,
                max_score=0, max_lines=0, events={}, epochs=[])


def checkpoint(folder, state, specification, final=False):
    directory = folder / "recovery"
    file = directory / ("complete.pkl" if final else f"g{state['generation']:06}.pkl")
    population = state["population"]
    config = None if isinstance(population, list) else population.config.genome_config
    # neat-python serializes the next node ID by advancing its counter.
    indexer = config.node_indexer if config is not None else None
    if config is not None:
        config.node_indexer = copy(indexer)
        # DefaultSpeciesSet.__getstate__ consumes the next species ID too.
        species_indexer = population.species.indexer
        population.species.indexer = copy(species_indexer)
    try:
        dump(file, {"specification": specification, "state": state})
    finally:
        if config is not None:
            config.node_indexer = indexer
            population.species.indexer = species_indexer
    for stale in sorted(directory.glob("g*.pkl"), reverse=True)[2:]:
        stale.unlink()


def recover(folder, specification):
    directory = folder / "recovery"
    paths = [directory / "complete.pkl", *sorted(directory.glob("g*.pkl"), reverse=True)]
    errors = []
    for path in paths:
        if not path.exists():
            continue
        try:
            payload = restore(path)
        except (OSError, EOFError, pickle.UnpicklingError) as error:
            errors.append(str(error))
            continue
        if payload["specification"] != specification:
            raise ValueError("Evolution checkpoint settings differ")
        return payload["state"]
    if errors:
        raise ValueError(f"No readable phase 3 checkpoint: {errors}")
    return None


def models_for(population):
    if isinstance(population, list):
        return dict(enumerate(population))
    return {key: Sparse.create(genome, population.config) for key, genome in population.population.items()}


def generation_metrics(state, models, settings):
    complete = {k: values for k, values in state["results"].items() if len(values) == settings["episodes"]}
    fitness = {k: sum(game[0] for game in games) / settings["episodes"] for k, games in complete.items()}
    if not fitness:
        return None, {}, {"evaluated": len(state["results"]), "fitness": [], "best_score": None, "mean_score": None,
                          "best_lines": None, "nonzero_rate": None, "all_tied": None}
    order = state["rng"].permutation(tuple(fitness))
    champion = int(max(order, key=lambda k: fitness[k]))
    values = list(fitness.values())
    summary = dict(evaluated=len(state["results"]), fitness=values, best_score=max(values),
                   mean_score=float(np.mean(values)), best_lines=max(g[1] for games in complete.values() for g in games),
                   nonzero_rate=float(np.mean(np.asarray(values) > 0)), all_tied=len(set(values)) == 1)
    if isinstance(models[champion], Sparse):
        population = state["population"]
        summary.update(species=len(population.species.species),
                       mean_nodes=float(np.mean([m.nodes for m in models.values()])),
                       mean_connections=float(np.mean([m.connections for m in models.values()])),
                       champion_nodes=models[champion].nodes, champion_connections=models[champion].connections)
    return champion, fitness, summary


def store_generation(folder, state, models, settings, full):
    champ, fitness, summary = generation_metrics(state, models, settings)
    generation = state["generation"]
    record = {"generation": generation, "full": full, "placements": state["spent"], "panel": state["panel"],
              "elapsed_s": state["elapsed_s"], **summary}
    if champ is not None and full:
        model = models[champ]
        graph = None
        if isinstance(model, Sparse):
            genome = state["population"].population[champ]
            graph = {"nodes": sorted(genome.nodes), "edges": [(int(a), int(b), g.weight, g.enabled)
                                                              for (a, b), g in genome.connections.items()]}
        dump(folder / "models" / f"g{generation:06}.pkl", {"generation": generation, "model": model, "graph": graph})
    state["epochs"].append(record)
    if full:
        population = state["population"]
        if isinstance(population, list):
            state["population"] = ga_next(population, fitness, state["rng"], settings["ga"])
        else:
            random.setstate(state["library"])
            neat_next(population, fitness, state["rng"])
            state["library"] = random.getstate()
        state.update(generation=generation + 1, panel=None, order=[], results={}, clipped=False)


def batch_plan(keys, remaining, slots, per_individual):
    full = min(len(keys), slots, remaining // per_individual)
    if full:
        return keys[:full], per_individual
    return keys[:1], remaining


def train(folder, settings, protocol, method, seed, neat_source, evaluators, status=lambda **fields: None):
    specification = {"settings": settings, "method": method, "seed": seed, "protocol": protocol,
                     "neat_config": neat_source.read_text(encoding="utf-8")}
    with run_lock(folder):
        done = folder / "done.json"
        if done.exists():
            result = load(done)
            if result["specification"] != specification:
                raise ValueError("Completed phase 3 run has different settings")
            return result
        state = recover(folder, specification) or fresh(settings, method, seed, neat_source)
        started = last_save = last_status = monotonic()
        elapsed = state["elapsed_s"]
        target = settings["pieces"]
        range_start, range_end = protocol["seeds"]["train"]
        cap = settings["episode_cap"]
        per = cap * settings["episodes"]
        checkpoint(folder, state, specification)
        while state["spent"] < target:
            models = models_for(state["population"])
            if state["panel"] is None:
                state["panel"] = [int(s) for s in state["env"].choice(np.arange(range_start, range_end + 1),
                                                                    size=settings["episodes"], replace=False)]
                state["order"] = [int(k) for k in state["rng"].permutation(tuple(models))]
            keys = [key for key in state["order"] if key not in state["results"]]
            while keys and state["spent"] < target:
                chosen, slot = batch_plan(keys, target - state["spent"], max(8, evaluators.workers * 4), per)
                wanted = tuple(label for label in EVENTS if label not in state["events"])
                try:
                    results = evaluators([(models[key], state["panel"], cap, slot, wanted) for key in chosen])
                except MemoryError:
                    checkpoint(folder, state, specification)
                    raise
                for key, games in zip(chosen, results):
                    state["results"][key] = [(score, lines, placed) for score, lines, placed, _, _ in games]
                    state["evaluations"] += 1
                    for score, lines, placed, events, boundary in games:
                        state["clipped"] = state["clipped"] or boundary
                        state["episodes"] += 1
                        state["spent"] += placed
                        state["max_score"] = max(state["max_score"], score)
                        state["max_lines"] = max(state["max_lines"], lines)
                        for label, event in events.items():
                            if label in state["events"]:
                                continue
                            end = state["spent"] - placed + len(event[1])
                            path = event_replay(folder, label, event, {"event": label, "generation": state["generation"],
                                                                       "training_placements": end})
                            state["events"][label] = {"generation": state["generation"], "placements": end,
                                                       "lines": event[2], "replay": path}
                keys = keys[len(chosen):]
                now = monotonic()
                state["elapsed_s"] = elapsed + now - started
                scores = [item[0] for games in state["results"].values() for item in games]
                if now - last_status >= 4:
                    status(run_pieces=state["spent"], run_budget=target, generation=state["generation"],
                           max_score=state["max_score"], mean_score=round(float(np.mean(scores)), 2),
                           max_lines=state["max_lines"], pieces_per_s=state["spent"] / state["elapsed_s"],
                           workers=evaluators.workers)
                    last_status = now
                if now - last_save >= 16 and keys:
                    checkpoint(folder, state, specification)
                    last_save = now
                if state["spent"] > target:
                    raise RuntimeError("Training took more pieces than reserved")
            # A boundary cut before an episode's natural end or normal game cap is ineligible.
            full = not keys and all(len(g) == settings["episodes"] for g in state["results"].values()) and not state["clipped"]
            if not full and state["spent"] < target:
                raise RuntimeError("Incomplete generation did not consume the remaining piece budget")
            store_generation(folder, state, models, settings, full)
            checkpoint(folder, state, specification)
            last_save = monotonic()
        state["elapsed_s"] = elapsed + monotonic() - started
        checkpoint(folder, state, specification, final=True)
        result = {"specification": specification, "placements": state["spent"], "evaluations": state["evaluations"],
                  "episodes": state["episodes"], "elapsed_s": state["elapsed_s"], "generations": state["epochs"],
                  "events": state["events"], "max_score": state["max_score"], "max_lines": state["max_lines"]}
        save(done, result)
        return result

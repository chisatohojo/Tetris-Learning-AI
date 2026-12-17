"""Phase 1-compatible holdout evaluation and verified representative replays."""

from functools import partial

from .atomic import replace
from .evaluation import Episode, run_episode
from .evolution_policy import actor
from .evolution_training import restore
from .experiment import representatives, write_csv
from .phase21 import load, save
from .replay import verify


def panel(split, label, first, count, limit):
    return [Episode(split, label, "B", seed, 0, limit, None) for seed in range(first, first + count)]


def metrics(rows):
    games = len(rows)
    return {name: sum(r[name] for r in rows) / games
            for name in ("score", "lines", "pieces", "lines_per_100", "budget_reached", "hold_rate")} | {
                "clear_episode": sum(r["lines"] > 0 for r in rows) / games,
                "multi_clear_episode": sum(r["clears_2"] + r["clears_3"] + r["clears_4"] > 0 for r in rows) / games,
                "policy_pieces_per_s": sum(r["pieces"] for r in rows) / max(sum(r["policy_s"] for r in rows), 1e-12),
            }


def validate(task):
    model_path, path, first, count, limit = task
    if path.exists():
        return load(path)
    champion = restore(model_path)
    generation = champion["generation"]
    selection = partial(actor, champion["model"])
    episodes = panel("validation", model_path.stem, first, count, limit)
    rows = [run_episode(job, selection)[0] for job in episodes]
    result = {"generation": generation, **metrics(rows)}
    save(path, result)
    return result


def replay(path, job, policy, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        actual, _ = run_episode(job, policy, stream=stream)
    if expected is not None and any(actual[k] != expected[k] for k in ("lines", "score", "pieces", "end_reason")):
        raise ValueError(f"Representative replay changed: {path.name}")
    with temporary.open(encoding="utf-8") as stream:
        verify(stream)
    replace(temporary, path)
    return actual


def benchmark(task):
    folder, model_path, split, protocol = task
    champion = restore(model_path)
    point = champion["generation"]
    marker = folder / "evaluation" / f"{split}-{point:06}.json"
    if marker.exists():
        return load(marker)
    policy = partial(actor, champion["model"])
    budget = protocol["conditions"][split]
    episodes = panel(split, model_path.stem, protocol["seeds"]["final"][0], budget["episodes"], budget["piece_limit"])
    rows = [run_episode(job, policy)[0] for job in episodes]
    replays = {}
    for name, index in representatives(rows).items():
        path = folder / "replays" / f"{split}-g{point:06}-{name}-seed{episodes[index].seed}.jsonl"
        replay(path, episodes[index], policy, rows[index])
        replays[name] = path.relative_to(folder).as_posix()
    result = {"generation": point, "split": split, "rows": rows, "replays": replays, **metrics(rows)}
    save(marker, result)
    return result


def evaluate_run(folder, protocol, pool):
    target = folder / "evaluation"
    done = target / "done.json"
    if done.exists():
        return load(done)
    target.mkdir(exist_ok=True)
    validation = target / "validation"
    validation.mkdir(exist_ok=True)
    files = sorted((folder / "models").glob("g*.pkl"))
    if not files:
        raise ValueError(f"No complete generations in {folder.name}")
    first, last = protocol["seeds"]["validation"]
    v = pool.map(validate, [(path, validation / f"{path.stem}.json", first, last - first + 1, 1000) for path in files])
    write_csv(target / "validation.csv", v)
    choice = max(v, key=lambda r: (r["lines"], r["pieces"], r["score"], -r["generation"]))
    points = {r["generation"]: folder / "models" / f"g{r['generation']:06}.pkl" for r in (v[-1], choice)}
    benchmarks = pool.map(benchmark, [(folder, path, split, protocol) for path in points.values()
                                       for split in protocol["conditions"]])
    write_csv(target / "episodes.csv", [{**row, "generation": r["generation"]} for r in benchmarks for row in r["rows"]])
    stages = {v[round((len(v) - 1) * q)]["generation"] for q in (0, .25, .5, .75, 1)} | set(points)
    videos = []
    for generation in sorted(stages):
        path = folder / "models" / f"g{generation:06}.pkl"
        job = panel("growth", path.stem, first, 1, 1000)[0]
        destination = folder / "replays" / f"growth-g{generation:06}-seed{first}.jsonl"
        result = replay(destination, job, partial(actor, restore(path)["model"]))
        videos.append({"generation": generation, "environment_seed": first, "lines": result["lines"],
                       "score": result["score"], "replay": destination.relative_to(folder).as_posix()})
    result = {"final": v[-1], "selected": choice, "validation_models": len(v), "growth": videos,
              "benchmark": [{key: value for key, value in r.items() if key != "rows"} for r in benchmarks]}
    save(done, result)
    return result

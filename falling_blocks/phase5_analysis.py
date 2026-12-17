"""Equal-weight training-root summaries, matched differences and audit ledgers."""

import json
from collections import defaultdict
from statistics import mean, median, stdev

from .evolution_monitor import directory_bytes
from .evolution_study import directory
from .evolution_training import restore
from .experiment import write_csv
from .phase21 import load, save
from .phase5 import ART, CONFIG, M, METHODS, OLD, OUT, ROOTS
from .phase5_behavior import FEATURES, inspect_panel
from .phase5_catalog import LONG, Q, STUDY, csv_rows
from .baselines import POLICIES
from .replay import verify

DEST = OUT / "analysis"
INDEX = ("method", "root", "budget", "role", "split")


def moments(values):
    x = [v for v in values if v is not None]
    return dict(n=len(x), mean=mean(x) if x else None, median=median(x) if x else None,
                sd=stdev(x) if len(x) > 1 else None, minimum=min(x, default=None), maximum=max(x, default=None))


def grouped(rows, keys, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    for key, subset in groups.items():
        for field in fields:
            yield dict(zip(keys, key)) | dict(metric=field, **moments(r[field] for r in subset))


def paired(rows, fields):
    indexed = {tuple(r[k] for k in INDEX): r for r in rows}
    for r in rows:
        method, root, budget, role, split = (r[k] for k in INDEX)
        if not root:
            continue
        references = []
        if method != "DQN-dedup":
            references.append(("vs_dedup", "DQN-dedup", budget, role))
        if budget > M:
            references.append(("vs_1M", method, M, role))
        if role == "selected":
            references.append(("vs_fixed", method, budget, "fixed"))
        for label, other, point, choice in references:
            ref = indexed[other, root, point, choice, split]
            yield {k: r[k] for k in INDEX} | {"contrast": label} | {
                k: r[k] - ref[k] if r[k] is not None and ref[k] is not None else None for k in fields}


def ledger():
    budgets, structures = [], []
    for method in METHODS:
        for seed in ROOTS:
            folder = directory(OUT, method, seed)
            extra = load(folder / "extension.json")
            run = load(folder / "done.json")
            checkpoint = restore(folder / "recovery/complete.pkl")
            state = checkpoint["state"]
            if (run["placements"] != state["spent"] or state["spent"] != 5*M
                    or checkpoint["specification"] != run["specification"]
                    or run["specification"]["settings"] != CONFIG | {"pieces": 5*M}
                    or run["specification"]["seed"] != seed or run["specification"]["method"] != method
                    or state["epochs"] != run["generations"]):
                raise ValueError("Unexpected final state")
            if len(list((folder / "recovery").glob("g*.pkl"))) != 2:
                raise ValueError("Recovery generations missing")
            common = dict(method=method, root=seed)
            budgets.append(common | extra | dict(additional=4*M, total=state["spent"],
                           learning_s=run["elapsed_s"] - extra["source_s"], generations=state["generation"],
                           episodes=run["episodes"], evaluations=run["evaluations"]))
            for r in run["generations"]:
                if len(set(r["panel"])) != 4 or any(s < 0 or s >= 10000 for s in r["panel"]):
                    raise ValueError("Unexpected training panel")
                if not r["full"]:
                    continue
                structures.append(common | dict(generation=r["generation"], placements=r["placements"],
                    train_s=r["elapsed_s"], score=r["mean_score"], best=r["best_score"],
                    species=r.get("species"), nodes=r.get("mean_nodes", 112),
                    connections=r.get("mean_connections", 222*32 + 32*80),
                    champion_nodes=r.get("champion_nodes", 112),
                    champion_connections=r.get("champion_connections", 222*32 + 32*80)))
    write_csv(DEST / "budget.csv", budgets)
    write_csv(DEST / "structure.csv", structures)
    return budgets, structures


def hardware():
    with (OUT / "hardware.jsonl").open(encoding="utf-8") as stream:
        samples = list(map(json.loads, stream))
    groups = defaultdict(list)
    for s in samples:
        groups["phase5", s["stage"], s["method"]].append(dict(cpu=s["cpu_pct"], gpu=s.get("gpu_pct"),
            ram_gib=s["ram_used"]/2**30, vram_mib=s.get("vram_used"), commit_free_gib=s["commit_free"]/2**30))
    for phase, folder in (("phase23-26", STUDY), ("phase4", ART / "phase4")):
        for s in csv_rows(folder / "analysis/hardware.csv"):
            if "train" in s["stage"] and int(s["active"]):
                groups[phase, s["stage"], "shared"].append(dict(cpu=None, gpu=float(s["gpu_pct"]),
                    ram_gib=(samples[0]["ram_total"] - int(s["ram"]))/2**30,
                    vram_mib=8188 - int(s["vram"])/2**20, commit_free_gib=int(s["commit"])/2**30))
    for seed in ROOTS:
        folder = ART / ("phase2-formal" if seed == ROOTS[0] else f"phase21/seed-{seed}")
        for method in ("DQN", "DDQN"):
            with (folder / f"{method}-C/hardware.jsonl").open(encoding="utf-8") as stream:
                for r in map(json.loads, stream):
                    groups["phase2", "training", method].append(dict(cpu=r.get("cpu_pct"), gpu=r.get("gpu_pct"),
                        ram_gib=r["ram_used_bytes"]/2**30, vram_mib=r.get("gpu_used_mib"), commit_free_gib=None))
    write_csv(DEST / "resources.csv", (dict(phase=phase, stage=stage, method=method, metric=field,
              **moments(r[field] for r in rows)) for (phase, stage, method), rows in groups.items() for field in rows[0]))


def model_size(item):
    name = item["method"]
    if name in Q:
        return 289824 if name.startswith("CNN") else 288720
    if name.startswith("GA"):
        shape = CONFIG["conditions"][name]
        return sum((left+1)*right for left, right in zip(shape, shape[1:]))
    return None


def videos(items):
    checked = set()
    rows = []
    for item in items:
        path = OUT / "replays" / f"{item['key']}-20000.jsonl"
        if path not in checked:
            with path.open(encoding="utf-8") as stream:
                if json.loads(stream.readline())["seed"] != 20000:
                    raise ValueError("Comparison replay seed differs")
                stream.seek(0)
                verify(stream)
            checked.add(path)
        rows.append(item | dict(environment_seed=20000, replay=path.relative_to(OUT).as_posix()))
    write_csv(DEST / "replays.csv", rows)
    return len(checked)


def training_events():
    rows = []
    for method in METHODS:
        for root in ROOTS:
            run = load(directory(OUT, method, root) / "done.json")
            for event, meta in run["events"].items():
                origin = OLD if meta["placements"] <= M else OUT
                path = directory(origin, method, root) / meta["replay"]
                with path.open(encoding="utf-8") as stream:
                    header = json.loads(stream.readline())
                    if (header["experiment"]["training_placements"] != meta["placements"]
                            or not 0 <= header["seed"] < 10000):
                        raise ValueError("Training event provenance mismatch")
                    stream.seek(0)
                    verify(stream)
                rows.append(dict(method=method, root=root, event=event, **(meta | {
                    "replay": path.relative_to(ART).as_posix()})))
    write_csv(DEST / "training-events.csv", rows)
    return len(rows)


def analyze():
    DEST.mkdir(exist_ok=True)
    items = load(OUT / "catalog.json")
    budgets, structures = ledger()
    hardware()
    count = videos(items)
    event_count = training_events()
    seeds, episodes, traces, curves = [], [], [], []
    archive = fresh = 0
    seen = set()
    for item in items:
        if item["role"] == "initial":
            continue
        for split in "SL":
            key = item["key"]
            prior, games, metrics, paths, km = inspect_panel(key, split)
            identity = {k: item[k] for k in INDEX[:-1]} | dict(split=split)
            if (key, split) not in seen:
                seen.add((key, split))
                archive += len(games) if prior else 0
                fresh += 0 if prior else len(games)
                episodes.extend(games)
            seeds.append(identity | dict(key=key, archive=prior, generation=item["generation"],
                         parameters=model_size(item), actual=item["actual"], train_s=item["train_s"]) | metrics)
            traces.extend(identity | r for r in paths)
            curves.extend(identity | r for r in km)
    expected = 2 * (len(POLICIES) + len(ROOTS) * (2 * (len(Q) + len(CONFIG["conditions"])) + 5 * len(LONG)))
    if len(seeds) != expected or len({tuple(row[k] for k in INDEX) for row in seeds}) != len(seeds):
        raise ValueError(f"Incomplete benchmark grid: {len(seeds)}")
    write_csv(DEST / "episodes.csv", episodes)
    write_csv(DEST / "by-root.csv", seeds)
    write_csv(DEST / "trajectory.csv", traces)
    write_csv(DEST / "survival.csv", curves)
    keys = ("method", "budget", "role", "split")
    fields = ("actual", "train_s", *metrics)
    summary = list(grouped(seeds, keys, fields))
    write_csv(DEST / "summary.csv", summary)
    write_csv(DEST / "trajectory-summary.csv", grouped(traces, (*keys, "anchor", "step"), FEATURES))
    pairs = list(paired(seeds, fields))
    write_csv(DEST / "paired.csv", pairs)
    write_csv(DEST / "paired-summary.csv", grouped(pairs, (*keys, "contrast"), fields))
    from .phase5_plots import figures
    figures(DEST, seeds, structures, curves, traces)
    save(DEST / "done.json", dict(additional=sum(r["additional"] for r in budgets),
         overhead=sum(r["extra_compute"] for r in budgets), archived=archive, new=fresh, verified=count,
         unique_models=len(seen)//2, training_events=event_count, bytes=directory_bytes(OUT)))

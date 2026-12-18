"""Root-level inference, post-clear denominators, and paired 2x2 contrasts."""
import json
from collections import defaultdict
from statistics import mean

from .phase56 import FACTORS, OUTPUT, ROOT, location, load, save

import numpy as np

from .evolution_monitor import directory_bytes
from .experiment import write_csv
from .phase54_analysis import ROLES, action_metrics, contrasts, risk_counts
from .phase5_behavior import FEATURES, inspect_panel
from .phase5_analysis import grouped
from .phase5_catalog import csv_rows
from .q_rewards import RECORD
from .replay import verify

DEST = OUTPUT / "analysis"


def learning(manifest):
    import torch
    from .after_learning import ValueNet, reward_spec
    from .phase54_diagnostics import distribution
    from .phase56 import PROFILES
    from .q_variant_training import load_recovery

    curves, validations, training, distributions = [], [], [], []
    profile = load(OUTPUT / "pilot/selection.json")["profile"]
    device, _, lanes, chunk = PROFILES[profile]
    for factor in FACTORS:
        for seed in manifest["roots"]:
            folder = location(OUTPUT, factor, seed)
            common = dict(factor=factor, root=seed)
            done = load(folder / "done.json")
            config = dict(manifest["base"], seed=seed, deduplicate=True, afterstate=factor,
                          target_chunk=chunk, reward_experiment=reward_spec(factor))
            meta = done["metadata"]
            if (meta["config"] != config or meta["workers"] != lanes or meta["device"] != device
                    or meta["seed_range"] != [0, 9999] or done["updates"] != 247500 or done["placements"] != 1000000):
                raise ValueError("Training protocol mismatch")
            journal = np.fromfile(folder / "rewards.bin", RECORD)
            if (len(journal) != 1000000 or journal["truncated"][:-lanes].any() or
                    not np.array_equal(journal["truncated"][-lanes:], ~journal["terminal"][-lanes:])):
                raise ValueError("Incorrect truncation")
            np.testing.assert_array_equal(journal["total"], journal["delta"]+reward_spec(factor)["alpha"])
            state = load_recovery(folder / "recovery")
            if state["updates"] != 247500 or state["replay"]["cursor"] != 0:
                raise ValueError("Missing final recovery")
            np.testing.assert_array_equal(state["replay"]["storage"][:, -3], journal["delta"][-200000:])
            model = ValueNet(config)
            model.load_state_dict(state["online"])
            light = torch.load(folder / "models/1000000.pt", map_location="cpu", weights_only=True)
            for k, v in light["online"].items():
                assert torch.equal(v, state["online"][k])
            del state
            diag = np.fromfile(folder / "diagnostics.bin", np.float32).reshape(-1, 3, 128)
            if len(diag) != 990:
                raise ValueError("Incomplete diagnostics")
            for row in distribution(diag[:, 2].astype(bool), "last_update_per_1k",
                                    value=diag[:, 0], td=diag[:, 1]):
                distributions.append(common | row)
            validations.extend(common | {k: float(v) for k,v in row.items()}
                               for row in csv_rows(folder / "evaluation/validation.csv"))
            records = list(map(json.loads, (folder / "training.jsonl").read_text().splitlines()))
            if [r["placements"] for r in records] != list(range(1000, 1000001, 1000)):
                raise ValueError("Unexpected log cadence")
            returns = {k: journal[k].reshape(-1, 1000).sum(1, dtype=np.float64).cumsum()
                       for k in ("total", "delta")}
            for i, row in enumerate(records):
                curves.append(common | {k:v for k,v in row.items() if k not in ("columns", "clears")}
                              | {k: v[i] for k,v in returns.items()})
            training.append(common | dict(parameters=sum(p.numel() for p in model.parameters()),
                            elapsed_s=done["elapsed_s"], pps=done["pieces_per_s"], updates=done["updates"],
                            delta=curves[-1]["delta"], total=curves[-1]["total"],
                            mean_candidates=mean(r["mean_candidates"] for r in records),
                            **{k: sum(r[k] for r in records) for k in ("generation_s","acting_wall_s","update_s")}))
    for name, data in (("training", training), ("training-curves", curves), ("validation", validations),
                       ("distributions", distributions)):
        write_csv(DEST / f"{name}.csv", data)
    write_csv(DEST / "training-summary.csv", grouped(training, ("factor",), list(training[0])[2:]))
    return curves, validations, training


def behavior(games, trace, boards):
    offset = 0
    for row in games:
        n = row["pieces"]
        actions = trace[offset:offset+n]
        lines = boards[offset:offset+n, 2]
        offset += n
        missed = np.flatnonzero((actions["max_score"] > 0) & (lines == 0))
        cumulative = lines.cumsum()
        later = cumulative[np.minimum(missed+5, n-1)] - cumulative[missed]
        row.update(passes=len(missed), pass_clear5=int((later > 0).sum()), pass_lines5=int(later.sum()),
                   pass_remaining=int((n-1-missed).sum()),
                   pass_future_gain=float(actions["advantage"][missed].sum()))
    count = sum(r["passes"] for r in games)
    stats = {k: float(trace[k].mean(dtype=np.float64)) for k in TRACE_FIELDS}
    stats["passes_per_game"] = count / len(games)
    for field in ("pass_clear5", "pass_lines5", "pass_remaining", "pass_future_gain"):
        stats[field] = sum(r[field] for r in games)/count if count else None
    if offset != len(trace):
        raise ValueError("Incomplete decision trace")
    return stats


TRACE_FIELDS = ("count", "max_score", "reward", "future", "generation_us", "inference_us")


def comparisons(rows, fields, archived):
    grid = defaultdict(dict)
    for r in rows:
        if r["factor"] in FACTORS:
            grid[r["root"], r["role"], r["split"]][r["factor"]] = r
    for (root, role, split), cells in grid.items():
        for name, weights in (("pieces_info", [-.5,-.5,.5,.5]), ("survival_bonus", [-.5,.5,-.5,.5]),
                              ("interaction", [1,-1,-1,1])):
            row = dict(factor=name, root=root, role=role, split=split)
            for k in fields:
                x = [cells[f][k] for f in FACTORS]
                row[k] = None if None in x else sum(a*b for a,b in zip(weights, x))
            yield row
        for f in FACTORS:
            for base in "AEG":
                ref = archived[base,root,role,split]
                row = dict(factor=f"AS-{f} minus DQN-{base}", root=root, role=role, split=split)
                for k in fields:
                    v = cells[f][k]
                    row[k] = v-float(ref[k]) if v is not None and ref.get(k) else None
                yield row


def references(roots):
    archived = {}
    fields = ("score", "lines", "pieces", "lines_per_100", "clear_1", "after", "second", "hold_rate",
              "reach_50", "reach_100", "opportunity", "conversion", "post_opportunity", "post_conversion")
    rows = []
    def add(method, budget, r):
        rows.append(dict(method=method, root=int(r["root"]), budget=budget, role=r["role"], split=r["split"],
                         **{k: float(r[k]) if r.get(k) not in ("", None) else None for k in fields}))
    for r in csv_rows(ROOT / "artifacts/phase5/analysis/by-root.csv"):
        if (r["method"] in ("R-B","H-B1","H-B2","H-B3") or
            r["method"] in ("GA-A","NEAT-C","DQN-dedup") and r["budget"] in ("1000000","5000000")
            and r["role"] == "fixed"):
            add(r["method"], int(r["budget"]), r)
    for r in csv_rows(ROOT / "artifacts/phase54-55/analysis/by-root.csv"):
        if r["factor"] in "AEG":
            archived[r["factor"],int(r["root"]),r["role"],r["split"]] = r
            add("DQN-"+r["factor"], 1000000, r)
    for r in roots:
        learn = r["factor"] in FACTORS
        add("AS-"+r["factor"] if learn else "immediate", 1000000 if learn else 0, r)
    write_csv(DEST / "references.csv", rows)
    write_csv(DEST / "reference-summary.csv", grouped(rows, ("method","budget","role","split"), fields))
    return archived


def analyze(manifest):
    import torch
    from .phase56_evaluation import explain
    torch.set_num_threads(1)
    DEST.mkdir(exist_ok=True)
    curves, validation, training = learning(manifest)
    roots, episodes, km, geometry, videos, risks = [], [], [], [], [], []
    panels = 0
    for factor in [*FACTORS, "immediate"]:
        for seed in (manifest["roots"] if factor in FACTORS else [0]):
            folder = location(OUTPUT, factor, seed) / "evaluation"
            done = load(folder / "done.json")
            common = dict(factor=factor, root=seed)
            if set(done["choice"]) != (set(ROLES) if seed else {"control"}):
                raise ValueError("Unexpected roles")
            for video in done["videos"]:
                file = folder / video["file"]
                with file.open(encoding="utf-8") as stream:
                    verify(stream)
                tags = [role for role, point in done["choice"].items() if point == video["step"]]
                videos.append(common | dict(placements=video["step"], seed=video["seed"],
                              roles=" ".join(tags), path=file.relative_to(OUTPUT).as_posix()))
                if seed and file.name.endswith("-common.jsonl"):
                    save(DEST / f"{file.stem}-decision1.json", explain(file, 1))
            for point in sorted(set(done["choice"].values())):
                key = f"{factor}-{seed}-{point}"
                panels += 1
                for split in "SL":
                    _, games, stats, traces, survival = inspect_panel(key, split, output=OUTPUT, all_steps=True)
                    path = OUTPUT / "panels" / key / f"{split}.json"
                    stats.update(action_metrics(games, load(path)["counts"]))
                    with np.load(path.with_suffix(".npz")) as archive:
                        stats.update(behavior(games, archive["decisions"], archive["boards"]))
                    episodes.extend(common | dict(point=point, split=split) | r for r in games)
                    for role, chosen in done["choice"].items():
                        if chosen != point:
                            continue
                        identity = common | dict(role=role, split=split, point=point)
                        roots.append(identity | stats | dict(first_games=sum(g["first"] is not None for g in games)))
                        geometry.extend(identity | r for r in traces)
                        km.extend(identity | r for r in survival)
                        risks.extend(identity | r for r in risk_counts(games, max(50, max(g["pieces"] for g in games))))
    if len(roots) != 122 or len(episodes) != 250*panels:
        raise ValueError("Incomplete benchmark grid")
    keys = ("factor","role","split")
    pairs = list(comparisons(roots, stats, references(roots)))
    for name, data in (("formal-episodes", episodes), ("by-root", roots), ("paired", pairs), ("survival", km),
                       ("risk-counts", risks), ("board", geometry), ("replay-index", videos),
                       ("summary", grouped(roots, keys, stats)), ("paired-summary", contrasts(pairs, stats)),
                       ("board-summary", grouped(geometry, (*keys, "anchor", "step"), FEATURES))):
        write_csv(DEST / f"{name}.csv", data)
    from .phase56_plots import figures
    figures(DEST, roots, geometry, km, validation, training, curves, pairs)
    from .phase56_audit import audit
    audit()
    save(DEST / "done.json", dict(panels=panels, games=len(episodes), verified=len(videos),
         runs=20, placements=20000000, updates=20*247500, bytes=directory_bytes(OUTPUT)))

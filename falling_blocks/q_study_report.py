"""Paired analysis and video examples for the PER and equivalence study."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import time

import numpy as np
import torch

from .baselines import choose_action
from .experiment import write_csv
from .phase21 import ROOT, load, save
from .q_analysis import jobs, read_csv
from .q_equivalence import from_encoded, representative_mask
from .q_reproducibility import collapse_events, statistics, validation_panel
from .q_study import BASELINE, baseline_root, location
from .q_study_evaluation import StudyPolicy, checkpoint, save_replay, source_model

METRICS = ("lines", "pieces", "score", "lines_per_100", "clear_episode", "multi_clear_episode",
           "clears_1", "clears_2", "clears_3", "clears_4", "hold_rate", "max_height", "final_holes",
           "budget_reached")


def panel_statistics(episodes):
    rows = []
    for raw in episodes:
        numerics = {key: float(raw[key]) for key in METRICS if key not in {"clear_episode", "multi_clear_episode"}}
        rows.append(numerics | {"clear_episode": int(numerics["lines"] > 0),
                                "multi_clear_episode": int(sum(numerics[f"clears_{n}"] for n in (2, 3, 4)) > 0)})
    return {f"{name}_{statistic}": value for name in METRICS for statistic, value in
            statistics([row[name] for row in rows]).items()}


def source_grouping(rows):
    panel = defaultdict(list)
    for row in rows:
        panel[int(row["placements"]), row["condition"]].append(row)
    return panel


def saved_baseline(previous, original, manifest, seed):
    root = baseline_root(previous, original, manifest, seed)
    records = read_csv(root / "comparison/episodes.csv")
    data = [{**row, "placements": int(row["policy"].split("@")[1])}
            for row in records if row["policy"].startswith(f"{BASELINE}@")]
    selected = load(root / "comparison/selection.json")["per_condition"][BASELINE]["placements"]
    return data, selected


def seed_summaries(output, previous, original, manifest, selected):
    summary = []
    for factor in "ABCD":
        for seed in manifest["settings"]["roots"]:
            job = (factor, seed)
            if factor == "A":
                episodes, choice = saved_baseline(previous, original, manifest, seed)
            else:
                folder = location(output, job) / "evaluation"
                episodes = read_csv(folder / "episodes.csv")
                choice = load(folder / "choice.json")["placements"]
            panel = source_grouping(episodes)
            for split in "SL":
                for role, point in (("million", 1_000_000), ("selected", choice)):
                    rows = panel[point, split]
                    summary.append({"phase": "short", "factor": factor, "seed": seed, "role": role,
                                    "split": split, "placements": point, **panel_statistics(rows)})
            if factor in selected:
                folder = location(output, job, True) / "evaluation"
                extended = source_grouping(read_csv(folder / "episodes.csv"))
                choice = load(folder / "choice.json")["placements"]
                for split in "SL":
                    summary.append({"phase": "long", "factor": factor, "seed": seed, "role": "m1000000",
                                    "split": split, "placements": 1_000_000,
                                    **panel_statistics(panel[1_000_000, split])})
                    for role, point in [(f"m{x}", x) for x in manifest["settings"]["long_benchmarks"]] + [
                        ("selected", choice),
                    ]:
                        episodes = extended[point, split] if point != 1_000_000 else panel[point, split]
                        summary.append({"phase": "long", "factor": factor, "seed": seed, "role": role,
                                        "split": split, "placements": point, **panel_statistics(episodes)})
    return summary


def across_seeds(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["phase"], row["factor"], row["role"], row["split"]].append(row)
    output = []
    for (phase, factor, role, split), group in sorted(groups.items()):
        if len({row["seed"] for row in group}) != 5 or len(group) != 5:
            raise ValueError("Expected five independent training roots")
        for metric in METRICS:
            for within_seed in ("mean", "median"):
                column = f"{metric}_{within_seed}"
                output.append({"phase": phase, "factor": factor, "role": role, "split": split, "metric": metric,
                               "within_seed": within_seed, "n_seeds": len(group),
                               **statistics([row[column] for row in group])})
    return output


def factorial(rows):
    data = {(r["seed"], r["split"], r["role"], r["factor"]): r for r in rows if r["phase"] == "short"}
    seeds = sorted({r["seed"] for r in rows})
    contrasts = []
    summary = []
    for split in "SL":
        for role in ("million", "selected"):
            for metric in METRICS:
                key = f"{metric}_mean"
                deltas = defaultdict(list)
                for seed in seeds:
                    a, b, c, d = (data[seed, split, role, factor][key] for factor in "ABCD")
                    effects = {
                        "PER": ((b - a) + (d - c)) / 2,
                        "dedup": ((c - a) + (d - b)) / 2,
                        "interaction": d - b - c + a,
                        "combined_vs_base": d - a,
                    }
                    for effect, value in effects.items():
                        deltas[effect].append(value)
                        contrasts.append({"seed": seed, "split": split, "role": role, "metric": metric,
                                          "effect": effect, "difference": value})
                for effect, values in deltas.items():
                    summary.append({"split": split, "role": role, "metric": metric, "effect": effect,
                                    "positive": sum(v > 1e-12 for v in values),
                                    "negative": sum(v < -1e-12 for v in values), **statistics(values)})
    return contrasts, summary


def long_differences(rows):
    lookup = {(r["factor"], r["seed"], r["split"], r["role"]): r for r in rows if r["phase"] == "long"}
    diffs = []
    for (factor, seed, split, role), row in lookup.items():
        if role == "m1000000":
            continue
        initial = lookup[factor, seed, split, "m1000000"]
        for metric in METRICS:
            key = f"{metric}_mean"
            diffs.append({"factor": factor, "seed": seed, "split": split, "role": role, "metric": metric,
                          "placements": row["placements"], "difference": row[key] - initial[key]})
    return diffs


def growth_summary(differences):
    groups = defaultdict(list)
    for row in differences:
        groups[row["factor"], row["split"], row["role"], row["metric"]].append(row["difference"])
    return [{"factor": factor, "split": split, "role": role, "metric": metric, "n_seeds": len(values),
             **statistics(values)} for (factor, split, role, metric), values in sorted(groups.items())]


LOG_METRICS = ("placements", "pieces_per_s", "epsilon", "buffer_count", "buffer_nonzero", "reward_rate",
               "interval_reward_rate", "height", "holes", "bumpiness", "hold_rate", "loss", "mean_q",
               "mean_batch_max_q", "td_error", "gradient_norm", "beta", "sampled_reward_rate",
               "priority_percentiles", "importance_percentiles")


def collect_training(output, previous, original, manifest, selected):
    history, diagnostics, validation, validation100, replays = [], [], [], [], []
    for factor in "ABCD":
        for seed in manifest["settings"]["roots"]:
            for long in (False, True) if factor in selected else (False,):
                phase = "long" if long else "short"
                meta = {"phase": phase, "factor": factor, "seed": seed}
                inherited = not long and factor == "A"
                folder = source_model(output, previous, original, manifest, factor, seed) if inherited else location(
                    output, (factor, seed), long)
                done = load(folder / "done.json")
                with (folder / "training.jsonl").open(encoding="utf-8") as stream:
                    timeline = list(map(json.loads, stream))
                for row in timeline:
                    history.append({**meta, **{key: row.get(key) for key in LOG_METRICS}})
                if inherited:
                    prior = baseline_root(previous, original, manifest, seed)
                    panel = [r for r in read_csv(prior / "comparison/validation20.csv") if r["condition"] == BASELINE]
                    full = [r for r in read_csv(prior / "comparison/validation100.csv") if r["condition"] == BASELINE]
                    for row in panel:
                        point = int(row["placements"])
                        artifact = load(folder / "validation20" / f"{point:07}" / "result.json")
                        replays.append({**meta, "kind": "validation", "placements": point,
                                        "status": "reused", "path": str((prior / artifact["replay"]).resolve())})
                    for label, reached in (("first_clear", done.get("first_clear") is not None),
                                           ("first_multi_clear", any(sum(r["clears"][1:]) for r in timeline))):
                        replays.append({**meta, "kind": label,
                                        "placements": done.get("first_clear") if label == "first_clear" else None,
                                        "status": "legacy_action_history_unavailable" if reached else "not_observed",
                                        "path": None})
                else:
                    panel = read_csv(folder / "evaluation/validation20.csv")
                    full = read_csv(folder / "evaluation/validation100.csv")
                    for row in panel:
                        point = int(row["placements"])
                        validation_path = folder / "evaluation" / f"validation-{point:07}.json"
                        if validation_path.exists():
                            marker = load(validation_path)
                            replays.append({**meta, "kind": "validation", "placements": point,
                                            "status": "verified", "path": str((folder / marker["replay"]).resolve())})
                    for label in ("first_clear", "first_multi_clear"):
                        event = done["events"].get(label)
                        replays.append({**meta, "kind": label, "placements": event["placements"] if event else None,
                                        "status": "verified" if event else "not_observed_in_recorded_segment",
                                        "path": str((folder / event["replay"]).resolve()) if event else None})
                    for path in (folder / "evaluation").glob("benchmark-*.json"):
                        split, point = path.stem.split("-")[1:]
                        for kind, relative in load(path)["replays"].items():
                            replays.append({**meta, "kind": f"{split}-{kind}", "placements": int(point),
                                            "status": "verified", "path": str((folder / relative).resolve())})
                points = [(int(row["placements"]), float(row["lines"])) for row in panel]
                for row in panel:
                    validation.append({**meta, "placements": int(row["placements"]),
                                       **{k: float(row[k]) for k in ("lines", "pieces", "score", "hold_rate")}})
                for row in full:
                    validation100.append({**meta, "placements": int(row["placements"]),
                                          **{k: float(row[k]) for k in ("lines", "pieces", "score", "hold_rate")}})
                weights = np.asarray([r.get("sampled_reward_rate") for r in timeline
                                      if r.get("sampled_reward_rate") is not None], dtype=float)
                diagnostics.append({
                    **meta, "new_placements": done["placements"] - done.get("start_placements", 0),
                    "elapsed_s": done.get("new_elapsed_s", done["elapsed_s"]), "pieces_per_s": done["pieces_per_s"],
                    "updates": done["updates"], "nonzero_reward_rate": done["rewarded"] / done["placements"],
                    "buffer_reward_rate": done["buffer_nonzero"] / done["buffer_count"],
                    "sampled_reward_rate_interval_mean": float(weights.mean()) if len(weights) else None,
                    "first_clear": done.get("first_clear"), "peak_torch_vram_bytes": done["peak_torch_vram_bytes"],
                    **collapse_events(points, manifest["collapse"]),
                })
    return history, diagnostics, validation, validation100, replays


@torch.inference_mode()
def inspect_q(output, previous, original, manifest, seed_rows):
    observations, masks = validation_panel(10000)
    representative = np.asarray([representative_mask(from_encoded(row), mask)
                                 for row, mask in zip(observations, masks)])
    use_models = sorted({(r["phase"], r["factor"], r["seed"], r["placements"]) for r in seed_rows})
    all_rows = []
    previous_values = read_csv(previous / "analysis/q_distribution.csv")
    for phase, factor, seed, point in use_models:
        if phase == "short" and factor == "A" or phase == "long" and point == 1_000_000 and factor == "A":
            old = [r for r in previous_values if r["condition"] == BASELINE and int(r["seed"]) == seed
                   and int(r["placements"]) == point]
            all_rows.extend({"phase": phase, "factor": factor, "seed": seed, "placements": point,
                             **{key: value for key, value in r.items()
                                if key not in {"condition", "seed", "placements"}}} for r in old)
            continue
        folder = location(output, (factor, seed), phase == "long")
        model = StudyPolicy(checkpoint(folder, point)).model
        scores = model(torch.from_numpy(observations)).numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError(f"Non-finite Q panel: {factor}, {seed}, {point}")
        rule = representative if factor in "CD" else masks
        for kind, values in (("all_legal", scores[masks]), ("per_state_max", np.where(rule, scores, -np.inf).max(axis=1)),
                             ("acting_legal", scores[rule])):
            q1, center, q3 = np.percentile(values, (25, 50, 75))
            all_rows.append({"phase": phase, "factor": factor, "seed": seed, "placements": point,
                             "kind": kind, "states": len(scores), "n": len(values),
                             "mean": float(values.mean()), "sd": float(values.std()), "min": float(values.min()),
                             "q1": float(q1), "median": float(center), "q3": float(q3), "max": float(values.max())})
    return all_rows


def videos(output, previous, original, manifest, selected):
    folder = output / "analysis/videos"
    rows = []

    def video_result(path, actor, job):
        marker = path.with_suffix(".json")
        if marker.exists() and path.exists():
            return load(marker)
        metrics = save_replay(path, actor, job)
        save(marker, metrics)
        return metrics

    for factor in selected:
        values = [(float(read_csv(location(output, (factor, seed), True) /
                                  "evaluation/validation100.csv")[-1]["lines"]), seed)
                  for seed in manifest["settings"]["roots"]]
        seed = sorted(values)[len(values) // 2][1]
        for point in manifest["settings"]["long_checkpoints"]:
            source = source_model(output, previous, original, manifest, factor, seed) if point == 1_000_000 else location(
                output, (factor, seed), True)
            job = jobs("growth", f"{factor}@{point}", 10000, 1, 1000)[0]
            path = folder / f"{factor}-{point:07}-seed10000.jsonl"
            metrics = video_result(path, StudyPolicy(checkpoint(source, point)), job)
            rows.append({"factor": factor, "seed": seed, "placements": point, "environment_seed": job.seed,
                         "lines": metrics["lines"], "pieces": metrics["pieces"], "path": str(path.resolve())})
    for label in ("H-B2", "H-B3"):
        job = jobs("growth", label, 10000, 1, 1000)[0]
        path = folder / f"{label}-seed10000.jsonl"
        metrics = video_result(path, lambda observation, mask, rng: choose_action(label, observation, mask, rng), job)
        rows.append({"factor": label, "seed": None, "placements": None, "environment_seed": job.seed,
                     "lines": metrics["lines"], "pieces": metrics["pieces"], "path": str(path.resolve())})
    return rows


def phase1_reference():
    groups = defaultdict(list)
    for row in read_csv(ROOT / "artifacts/phase1-formal/episodes.csv"):
        groups[row["policy"], row["condition"]].append(row)
    return [{"policy": policy, "split": split, **panel_statistics(rows)}
            for (policy, split), rows in groups.items()]


def analyze(output, previous, original, manifest):
    from .q_study_plots import plot

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    selected = load(output / "long-selection.json")["selected"]
    path = output / "analysis"
    path.mkdir(exist_ok=True)
    rows = seed_summaries(output, previous, original, manifest, selected)
    summary = across_seeds(rows)
    contrast_rows, contrast_summary = factorial(rows)
    long = long_differences(rows)
    history, training, validation, validation100, replays = collect_training(output, previous, original, manifest, selected)
    q_values = inspect_q(output, previous, original, manifest, rows)
    growth = videos(output, previous, original, manifest, selected)
    reference = phase1_reference()
    for name, data in {
        "by_seed": rows, "across_seeds": summary, "factorial_by_seed": contrast_rows,
        "factorial_summary": contrast_summary, "growth_by_seed": long, "growth_summary": growth_summary(long),
        "training_curves": history,
        "training_summary": training, "validation20_curves": validation, "validation_curves": validation100,
        "legal_q": q_values,
        "replay_index": replays, "growth_replay_index": growth, "phase1_reference": reference,
    }.items():
        write_csv(path / f"{name}.csv", data)
    with (output / "scheduler.jsonl").open(encoding="utf-8") as stream:
        hardware = [row for row in map(json.loads, stream) if row["event"] == "memory"]
    write_csv(path / "hardware.csv", [{k: v for k, v in row.items() if k != "observed_peak"} for row in hardware])
    plot(path, rows, contrast_summary, history, validation100, q_values, hardware, selected)
    totals = {phase: sum(row["new_placements"] for row in training if row["phase"] == phase
                         and (phase == "long" or row["factor"] != "A"))
              for phase in ("short", "long")}
    if totals != {"short": 15_000_000, "long": 40_000_000} or len(training) != 30:
        raise ValueError(f"Unexpected experiment ledger: {totals}, {len(training)}")
    if any(row["updates"] != 1_247_500 for row in training if row["phase"] == "long"):
        raise ValueError("An extended run did not complete the required updates")
    files = [file for file in output.rglob("*") if file.is_file()]
    save(path / "done.json", {
        "selected": selected, "placements": totals, "runs": len(training),
        "new_replays": sum(r["status"] == "verified" for r in replays) + len(growth),
        "wall_s": time() - (output / "manifest.json").stat().st_mtime,
        "stages_s": {stage: load(output / f"{stage}.json")["elapsed_s"]
                     for stage in ("short-train", "short-eval", "long-train", "long-eval")},
        "disk_bytes": sum(file.stat().st_size for file in files),
        "maximum_commit_bytes": max(row["committed"] for row in hardware),
        "minimum_commit_remaining_bytes": min(row["commit"] for row in hardware),
        "minimum_ram_available_bytes": min(row["ram"] for row in hardware),
        "minimum_vram_available_bytes": min(row["vram"] for row in hardware),
        "reserved_independent_seed_count_used": 0,
    })


def number(value):
    return f"{float(value):,.3f}"


def row(*values):
    return "| " + " | ".join(str(value) for value in values) + " |"


def table(headers, rows):
    return "\n".join([row(*headers), row(*(["---"] * len(headers))), *(row(*values) for values in rows)])


def report_files(output, tests):
    analysis = output / "analysis"
    result = load(analysis / "done.json")
    summary = read_csv(analysis / "across_seeds.csv")
    training = read_csv(analysis / "training_summary.csv")
    contrasts = read_csv(analysis / "factorial_summary.csv")
    reference = read_csv(analysis / "phase1_reference.csv")
    validation = read_csv(analysis / "validation_curves.csv")
    history = read_csv(analysis / "training_curves.csv")
    legal_q = read_csv(analysis / "legal_q.csv")

    def metrics(phase, factor, role, split):
        return {r["metric"]: r for r in summary if (r["phase"], r["factor"], r["role"], r["split"], r["within_seed"])
                == (phase, factor, role, split, "mean")}

    def comparison(panel):
        def values(phase, factor, role, split):
            data = metrics(phase, factor, role, split)
            return tuple(number(data[key]["mean"]) for key in ("score", "lines", "pieces", "lines_per_100")) + (
                number(data["lines"]["sd"]), f"{float(data['clear_episode']['mean']):.1%}",
                f"{float(data['budget_reached']['mean']):.1%}",
            )
        return table(("条件", "モデル", "評価", "スコア", "消去行", "固定数", "100固定あたり消去行", "消去行SD", "消去達成率", "上限到達率"),
                     [(factor, role, split, *values(phase, factor, role, split))
                      for phase, factor, role, split in panel])

    def short(factors):
        return comparison([("short", factor, role, split) for role in ("million", "selected")
                           for split in "SL" for factor in factors])

    def group_diagnostics(factors):
        runs = [r for r in training if r["phase"] == "short" and r["factor"] in factors]
        return table(("条件", "学習ルート", "固定/秒", "非ゼロ報酬率", "バッファ非ゼロ率", "抽選非ゼロ率", "PyTorchピークVRAM GiB"), [
            (r["factor"], r["seed"], number(r["pieces_per_s"]), f"{float(r['nonzero_reward_rate']):.3%}",
             f"{float(r['buffer_reward_rate']):.3%}",
             f"{float(r['sampled_reward_rate_interval_mean']):.3%}" if r["sampled_reward_rate_interval_mean"] else "—",
             number(float(r["peak_torch_vram_bytes"]) / 2**30)) for r in runs
        ])

    shared = ("\n\n各数値は5学習ルートを等重みで集約した。S/Lの1,000/10,000固定で打ち切った結果は、"
              "実際の生存限界を表さない。CSVとPNG、検証済みJSONLの索引は `artifacts/phase23-26/analysis/` に保存した。"
              "[実験プロトコル](phase23-26-protocol.md)\n")

    ranking = load(output / "long-selection.json")
    long_rows = [("long", factor, role, split) for factor in result["selected"] for split in "SL"
                 for role in [*(f"m{i * 1_000_000}" for i in range(1, 6)), "selected"]]
    selection_averages = []
    for factor in result["selected"]:
        picks = [load(location(output, (factor, entry["seed"]), True) / "evaluation/choice.json")
                 for entry in ranking["entries"] if entry["factor"] == factor]
        selection_averages.append((factor, *[float(np.mean([p[k] for p in picks])) for k in ("lines", "pieces", "score")]))
    recommendation = min(selection_averages, key=lambda entry: (-entry[1], -entry[2], -entry[3], entry[0]))
    long_terminal = [r for r in validation if r["phase"] == "long" and int(r["placements"]) == 5_000_000]
    if len(long_terminal) != 10:
        raise ValueError("Expected the ten completed five-million validation panels")
    first, second = result["selected"]
    final_scores = {(r["factor"], int(r["seed"]), r["split"]): float(r["lines_mean"])
                    for r in read_csv(analysis / "by_seed.csv") if r["phase"] == "long" and r["role"] == "m5000000"}
    paired_growth = [(seed, *(final_scores[first, seed, split] - final_scores[second, seed, split] for split in "SL"))
                     for seed in sorted({key[1] for key in final_scores})]
    finals = [statistics([r[i] for r in paired_growth]) for i in (1, 2)]
    paired_table = table(("学習ルート", "Sの消去行差", "Lの消去行差"),
                         [(seed, number(s), number(l)) for seed, s, l in paired_growth] +
                         [(label, *(number(r[stat]) for r in finals)) for label, stat in
                          (("平均", "mean"), ("中央値", "median"), ("標本SD", "sd"), ("最小", "min"), ("最大", "max"))])
    stages = table(("工程", "実測時間（時）"), [(name, number(seconds / 3600)) for name, seconds in result["stages_s"].items()])
    comparison_ref = table(("方策", "評価", "スコア", "消去行", "固定数", "100固定あたり消去行", "上限到達率"), [
        (r["policy"], r["split"], *(number(r[f"{key}_mean"]) for key in ("score", "lines", "pieces", "lines_per_100")),
         f"{float(r['budget_reached_mean']):.1%}") for r in reference if r["policy"].startswith("H-")
    ])
    stabilities = table(("工程", "条件", "該当学習ルート / 全学習ルート", "ピーク後の崩壊フラグ"), [
        (phase, factor, f"{sum(int(r['collapse_events']) > 0 for r in runs)}/{len(runs)}",
         sum(int(r["collapse_events"]) for r in runs))
        for phase, factors in (("short", "ABCD"), ("long", result["selected"])) for factor in factors
        for runs in [[r for r in training if r["phase"] == phase and r["factor"] == factor]]
    ])
    factorial_table = table(("評価", "モデル", "指標", "効果", "平均差", "中央値", "標本SD", "最小", "最大", "正の差"), [
        (r["split"], r["role"], r["metric"], r["effect"], *(number(r[k]) for k in ("mean", "median", "sd", "min", "max")),
         f"{r['positive']}/5") for r in contrasts if r["metric"] in {"lines", "pieces", "score"}
    ])
    q_diagnostics = table(("条件", "学習中の最大Q指標のピーク", "100万固定での公開観測パネルの合法Q最大"), [
        (factor, number(max(float(r["mean_batch_max_q"]) for r in history
                            if r["factor"] == factor and r["phase"] == "short" and r["mean_batch_max_q"])),
         number(max(float(r["max"]) for r in legal_q if r["factor"] == factor and r["phase"] == "short"
                    and int(r["placements"]) == 1_000_000 and r["kind"] == "all_legal"))) for factor in "ABCD"
    ])
    collapse = load(output / "manifest.json")["collapse"]
    collapse_description = (f"崩壊フラグは検証20 seedの平均消去行で、ピーク {collapse['minimum_peak']} 行以上を起点に、"
                            f"{collapse['minimum_drop']} 行とピークの {collapse['relative_drop']:.0%} のうち大きい閾値以上の低下が、"
                            f"{collapse['consecutive_checkpoints']} 保存点連続した場合に数える。")
    return {
        "phase23-report.md": ("# Phase 2.3　Prioritized Experience Replay\n\n"
                              "比例PERを5ルートで各100万固定まで実行した。既存一様抽選Aを対応比較に使用した。\n\n"
                              + short("AB") + "\n\n## 報酬経験と処理速度\n\n" + group_diagnostics("AB") +
                              "\n\nバッファ率は最終スナップショット、抽選率は学習中の区間平均。priorityとIS重み分布、TD誤差、合法Q値は診断CSVとPNGを参照。"
                              + shared),
        "phase24-report.md": ("# Phase 2.4　Type B等価配置の統合\n\n"
                              "等価グループの最小合法IDを使用し、5ルートで各100万固定を実行した。"
                              "比較のQ出力は全条件80のまま維持した。\n\n" + short("AC") +
                              "\n\n## 学習実測\n\n" + group_diagnostics("AC") + shared),
        "phase25-report.md": ("# Phase 2.5　PERと等価配置の組み合わせ\n\n"
                              "学習ルート内の対応差で2×2比較を行った。正負の方向と標本SDを併記する。"
                              "各効果はこの設定と5学習ルートにおける探索的比較。\n\n" + short("ABCD") +
                              "\n\n## 対応差\n\n" + factorial_table + "\n\n## 学習実測\n\n"
                              + group_diagnostics("D") + "\n\n## Q値の規模\n\n" + q_diagnostics +
                              "\n\n学習中の列はログ区間ごとのバッチ最大Qの平均からピークを取り、全学習ルートで最大を集計した。"
                              "検証時の列は同じ公開観測パネル上で集計した。BとDの学習中に大きなQ推定値が観測された。" + shared),
        "phase26-report.md": ("# Phase 2.6　500万固定までの継続学習\n\n"
                              "## 条件選択\n\n" + table(("順位", "条件", "検証・平均消去行", "平均固定数", "平均スコア"), [
                                  (i, r["factor"], *(number(r[k]) for k in ("lines", "pieces", "score")))
                                  for i, r in enumerate(ranking["ranking"], 1)
                              ]) + "\n\n## 継続ベンチマーク\n\n" + comparison(long_rows) +
                              f"\n\n500万固定での同一学習ルート内の条件差（{first} − {second}）を示す。\n\n" + paired_table +
                              "\n\n## Phase 1のルールベース方策\n\n" + comparison_ref +
                              "\n\n## 安定性と推奨\n\n" + stabilities + "\n\n" + collapse_description +
                              f"\n\n検証選択モデルをルート等重みで比較すると条件 {recommendation[0]} が首位（平均消去行 {number(recommendation[1])}）。"
                              f"500万固定で検証を終えたのは {len(long_terminal)} ラン。次の方式比較ではこの条件を候補として維持し、"
                              "従来のDQN-CおよびPhase 1のルールベースと固定数・壁時計の両方を揃えて比較する。"
                              "最終研究の独立評価seed 30000〜30199は未使用。\n\n## 実行と保存\n\n" + stages +
                              f"\n\n追加55,000,000固定、総経過 {number(result['wall_s'] / 3600)} 時間、"
                              f"ストレージ {number(result['disk_bytes'] / 2**30)} GiB、検証済み新規リプレイ {result['new_replays']} 件。"
                              f"Windowsコミット使用量最大 {number(result['maximum_commit_bytes'] / 2**30)} GiB。"
                              f"全テスト {tests} 件合格。既存Aで学習時に採取していなかった行動履歴はリプレイ索引で区別した。" + shared),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/phase23-26")
    parser.add_argument("--docs", type=Path, default=ROOT / "docs")
    parser.add_argument("--tests", type=int, required=True)
    args = parser.parse_args()
    for name, markdown in report_files(args.output, args.tests).items():
        (args.docs / name).write_text(markdown, encoding="utf-8")


if __name__ == "__main__":
    main()

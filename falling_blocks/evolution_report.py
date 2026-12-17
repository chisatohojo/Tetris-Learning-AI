"""Aggregate Phase 3 by learning root, generate figures, and publish the reports."""

import argparse
import csv
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev
from time import sleep

from .evolution_evaluation import metrics
from .evolution_monitor import DEFAULT
from .evolution_study import directory
from .evolution_training import restore
from .experiment import write_csv
from .phase21 import ROOT, load, save
from .q_memory import GIB

FIELDS = ("score", "lines", "pieces", "lines_per_100", "clear_episode", "multi_clear_episode",
          "budget_reached", "hold_rate", "policy_pieces_per_s")


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def statistics(values):
    return dict(mean=mean(values), median=median(values), sd=stdev(values) if len(values) > 1 else 0.,
                min=min(values), max=max(values), n=len(values))


def references():
    episodes = defaultdict(list)
    for row in records(ROOT / "artifacts/phase1-formal/episodes.csv"):
        raw = {key: float(row[key]) for key in ("lines", "score", "pieces", "lines_per_100", "budget_reached",
                                               "hold_rate", "policy_s", "clears_2", "clears_3", "clears_4")}
        episodes[row["policy"], row["condition"]].append(raw)
    result = [{"method": method, "split": split, "budget": "Phase 1", "roots": "", **metrics(rows)}
              for (method, split), rows in sorted(episodes.items())]
    dqn = records(ROOT / "artifacts/phase23-26/analysis/by_seed.csv")
    cohorts = defaultdict(list)
    for row in dqn:
        if row["factor"] in "AC" and (row["phase"], row["role"]) in {("short", "million"), ("long", "m5000000")}:
            cohorts[row["factor"], row["placements"], row["split"]].append(row)
    for (factor, budget, split), rows in sorted(cohorts.items()):
        result.append({"method": f"DQN-{factor}", "split": split, "budget": budget, "roots": len(rows),
                       **{key: mean(float(r[f"{key}_mean"]) for r in rows) for key in FIELDS if key != "policy_pieces_per_s"},
                       "policy_pieces_per_s": ""})
    return result, dqn


def gather(output, families, settings):
    seeds, history, training, validations, replays, fitness = [], [], [], [], [], []
    for method in settings["conditions"]:
        if method.split("-")[0] not in families:
            continue
        for seed in settings["roots"]:
            folder = directory(output, method, seed)
            done = load(folder / "done.json")
            evaluation = load(folder / "evaluation/done.json")
            if done["placements"] != settings["pieces"]:
                raise ValueError(f"Wrong training budget for {method}/{seed}")
            episodes = records(folder / "evaluation/episodes.csv")
            for split, count in (("S", 200), ("L", 50)):
                for role in ("final", "selected"):
                    point = evaluation[role]["generation"]
                    rows = [r for r in episodes if r["condition"] == split and int(r["generation"]) == point]
                    if sorted(int(r["seed"]) for r in rows) != list(range(20000, 20000 + count)):
                        raise ValueError(f"Wrong evaluation panel for {method}/{seed}/{split}/{point}")
                    calculated = metrics([{k: float(v) for k, v in r.items() if k in FIELDS or k in (
                        "policy_s", "clears_2", "clears_3", "clears_4")} for r in rows])
                    seeds.append({"method": method, "seed": seed, "split": split, "role": role, "generation": point,
                                  **calculated, "median_episode_lines": median(int(r["lines"]) for r in rows),
                                  "median_episode_pieces": median(int(r["pieces"]) for r in rows),
                                  "median_episode_score": median(int(r["score"]) for r in rows)})
            full = [r for r in done["generations"] if r["full"]]
            training.append({"method": method, "seed": seed, "placements": done["placements"], "generations": len(full),
                             "evaluations": done["evaluations"], "episodes": done["episodes"], "elapsed_s": done["elapsed_s"],
                             "pieces_per_s": done["placements"] / done["elapsed_s"], "max_score": done["max_score"],
                             "max_lines": done["max_lines"], "all_tied_rate": mean(r["all_tied"] for r in full),
                             "nonzero_rate": mean(r["nonzero_rate"] for r in full),
                             "final_species": full[-1].get("species"), "peak_species": max((r.get("species", 0) for r in full)),
                             "final_nodes": full[-1].get("mean_nodes"), "final_connections": full[-1].get("mean_connections")})
            before = 0
            for generation in done["generations"]:
                history.append({"method": method, "seed": seed, "generation": generation["generation"],
                                "placements": generation["placements"], "new_placements": generation["placements"] - before,
                                **{name: generation.get(name) for name in ("full", "evaluated", "best_score", "mean_score", "best_lines",
                                    "all_tied", "nonzero_rate", "species", "mean_nodes", "mean_connections", "champion_nodes",
                                    "champion_connections", "elapsed_s")}})
                before = generation["placements"]
                fitness.extend({"method": method, "seed": seed, "generation": generation["generation"], "score": score,
                                "full": generation["full"]} for score in generation["fitness"])
            positions = {h["generation"]: h["placements"] for h in full}
            validations.extend({"method": method, "seed": seed, "placements": positions[int(r["generation"])], **r}
                               for r in records(folder / "evaluation/validation.csv"))
            for label in ("first_clear", "first_multi_clear"):
                event = done["events"].get(label)
                replays.append({"method": method, "seed": seed, "kind": label,
                                "generation": event["generation"] if event else "",
                                "status": "verified" if event else "not_observed",
                                "path": str((folder / event["replay"]).relative_to(output)) if event else ""})
            for sample in evaluation["growth"]:
                replays.append({"method": method, "seed": seed, "kind": "growth", "generation": sample["generation"],
                                "status": "verified", "path": str((folder / sample["replay"]).relative_to(output))})
            for sample in evaluation["benchmark"]:
                for role, path in sample["replays"].items():
                    replays.append({"method": method, "seed": seed, "kind": f"{sample['split']}-{role}",
                                    "generation": sample["generation"], "status": "verified",
                                    "path": str((folder / path).relative_to(output))})
    return seeds, history, training, validations, replays, fitness


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["method"], r["split"], r["role"]].append(r)
    report = []
    for (method, split, role), values in sorted(groups.items()):
        if len({r["seed"] for r in values}) != 5 or len(values) != 5:
            raise ValueError("Expected five learning roots per condition")
        for field in (*FIELDS, "median_episode_score", "median_episode_lines", "median_episode_pieces"):
            report.append(dict(method=method, split=split, role=role, field=field,
                               **statistics([r[field] for r in values])))
    return report


def pair(rows, dqn):
    dqn = {(int(r["seed"]), r["split"]): r for r in dqn if r["factor"] == "C" and r["phase"] == "short"
           and r["role"] == "million"}
    result = []
    for row in rows:
        baseline = dqn[row["seed"], row["split"]]
        for key in ("score", "lines", "pieces", "lines_per_100", "clear_episode"):
            result.append({"method": row["method"], "seed": row["seed"], "split": row["split"], "role": row["role"],
                           "field": key, "difference": row[key] - float(baseline[f"{key}_mean"])})
    return result


def inventory(output):
    volumes, candidates = defaultdict(lambda: [0, 0]), []
    for child in (ROOT / "artifacts").iterdir():
        if not child.is_dir():
            continue
        for path in child.rglob("*"):
            try:
                if not path.is_file():
                    continue
                size = path.stat().st_size
            except FileNotFoundError:
                continue
            components = path.relative_to(child).parts
            category = next((c for c in ("recovery", "models", "replays", "pilot", "analysis", "events")
                             if c in components), "other")
            volumes[child.name, category][0] += size
            volumes[child.name, category][1] += 1
            group = None
            if path.suffix == ".tmp":
                group = "一時ファイル。復旧元でないことを確認してから検討"
            elif category == "recovery" and (path.name.startswith("r-") or path.stem == "rolling"):
                group = "中間復旧世代。完了時の完全状態を別に保全してから検討"
            elif (child.name.endswith("pilot") or "pilot" in components) and (
                category in {"models", "recovery"} or path.name in {"gpu-input.pkl", "gpu-results.pkl"}
            ):
                group = "パイロットの再生成可能なモデルや復旧データ。測定結果・手順と分けて検討"
            if group:
                candidates.append(dict(directory=child.name, path=path.relative_to(ROOT / "artifacts").as_posix(),
                                       reason=group, bytes=size))
    analysis = output / "analysis"
    write_csv(analysis / "storage-inventory.csv", [dict(directory=folder, category=category, bytes=size, files=count)
              for (folder, category), (size, count) in sorted(volumes.items())])
    if candidates:
        write_csv(analysis / "storage-review-candidates.csv", sorted(candidates, key=lambda r: (-r["bytes"], r["path"])))
    return sum(v[0] for k, v in volumes.items() if k[0] == output.name)


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [headers, ["---"] * len(headers), *rows])


def markdown(family, summary_rows, train_rows, reference, validations, by_seed, paired, pilot, replay_count, size, tests):
    own = [r for r in summary_rows if r["method"].startswith(family)]
    aggregate = {(r["method"], r["role"], r["split"], r["field"]): r for r in own}
    methods = sorted({r["method"] for r in own})
    numbers = []
    for method in methods:
        for role in ("final", "selected"):
            for split in "SL":
                stats = {f: aggregate[method, role, split, f] for f in FIELDS}
                numbers.append((method, role, split, *(f"{stats[f]['mean']:.3f}" for f in ("score", "lines", "pieces", "lines_per_100")),
                                f"{stats['clear_episode']['mean']:.1%}", f"{stats['budget_reached']['mean']:.1%}",
                                f"{stats['lines']['sd']:.3f}", f"{stats['policy_pieces_per_s']['mean']:.0f}"))
    compare = [(r["method"], r["budget"], r["split"], *(f"{r[k]:.3f}" for k in ("score", "lines", "pieces", "lines_per_100")))
               for r in reference]
    timings = []
    notes = []
    for method in methods:
        rows = [r for r in train_rows if r["method"] == method]
        timings.append((method, sum(r["placements"] for r in rows), f"{mean(r['generations'] for r in rows):.1f}",
                        sum(r["evaluations"] for r in rows), sum(r["episodes"] for r in rows),
                        f"{sum(r['elapsed_s'] for r in rows) / 3600:.3f}", f"{mean(r['pieces_per_s'] for r in rows):.0f}",
                        f"{mean(r['all_tied_rate'] for r in rows):.1%}", f"{mean(r['nonzero_rate'] for r in rows):.1%}"))
        if family == "NEAT":
            notes.append((method, f"{mean(r['final_species'] for r in rows):.2f}", max(r["peak_species"] for r in rows),
                          f"{mean(r['final_nodes'] for r in rows):.2f}", f"{mean(r['final_connections'] for r in rows):.2f}"))
    validation_index = {(r["method"], r["seed"], int(r["generation"])): float(r["lines"]) for r in validations}
    validation_means = {m: mean(validation_index[r["method"], r["seed"], r["generation"]] for r in by_seed
                                if r["method"] == m and r["role"] == "selected" and r["split"] == "S") for m in methods}
    preferred = max(methods, key=lambda m: (validation_means[m], m))
    deltas = []
    for method in methods:
        for split in "SL":
            values = [v["difference"] for v in paired if v["method"] == method and v["split"] == split
                      and v["role"] == "final" and v["field"] == "lines"]
            delta = statistics(values)
            deltas.append((method, split, *(f"{delta[k]:.3f}" for k in ("mean", "median", "sd", "min", "max")),
                           f"{sum(v > 0 for v in values)}/{len(values)}"))
    selection = pilot["selected"][family]
    cpu_gpu = [(r["family"], r["backend"], r["workers"], f"{r['pieces_per_s']:.0f}" if "pieces_per_s" in r else "計測保留",
                "一致" if r["same_outcomes"] else "不一致または保留") for r in pilot["benchmarks"]]
    exploration = [(method, r["generations"], f"{r['score_initial']:.2f}", f"{r['score_peak']:.2f}", r["tied_generations"],
                    max(r["species"], default="—")) for method, r in pilot["exploration"].items()]
    heading = "Phase 3.0　固定構造の遺伝的アルゴリズム" if family == "GA" else "Phase 3.1　NEATによる構造・重みの進化"
    body = [f"# {heading}",
            "5学習ルート×3条件で各100万固定を実行し、共通のS/Lで最終完全世代と検証選択モデルを評価した。"
            "集計では学習ルートを等重みの独立単位とした。`selected` は検証100環境seedの選択モデルを示す。"
            "独立評価用seed 30000〜30199は予約を維持した。 [実験プロトコル](phase30-31-protocol.md)",
            "## 正式S/L評価", table(("条件", "モデル", "評価", "スコア", "消去行", "固定数", "100固定あたり消去行",
                                      "消去達成率", "上限到達率", "消去行のseed間SD", "推論による固定/秒"), numbers),
            "## DQN-Cの100万固定モデルとの差", table(("条件", "評価", "平均消去行差", "中央値", "標本SD", "最小", "最大", "正の差"), deltas),
            f"この方式内で検証選択モデルの平均消去行が最も多かった条件は **{preferred}**（{validation_means[preferred]:.3f}行）。"
            "S/Lの上限に達したプレイは打ち切りとして扱った。",
            "## 既存の参照方策", table(("方策", "学習予算", "評価", "スコア", "消去行", "固定数", "100固定あたり消去行"), compare),
            "## 学習時の探索と速度", table(("条件", "固定数", "平均完全世代", "個体評価数", "エピソード数", "計算時間（時）",
                                          "平均固定/秒", "全個体同点世代率", "非ゼロ適応度個体率"), timings),
            f"パイロットから {selection['backend'].upper()}・{selection['workers']}で正式学習を開始した。"
            f"全30ランの純学習見積もりは {pilot['estimated_training_s']/3600:.2f} 時間。",
            table(("方式", "実行", "ワーカー", "固定/秒", "同一個体・seedの結果"), cpu_gpu),
            table(("パイロット条件", "完全世代", "初期の最高適応度", "観測最高適応度", "全個体同点世代", "最大種数"), exploration),
            "## 保存と検証",
            f"検証済みリプレイ {replay_count} 件。集計時のPhase 3保存容量 {size/GIB:.3f} GiB。pytest {tests} 件合格。"
            "CSV・PNG・代表リプレイ索引、既存成果物の容量内訳と将来の整理候補は `artifacts/phase3/analysis/` に保存した。"]
    if notes:
        body[body.index("## 保存と検証"):body.index("## 保存と検証")] = ["## NEATの構造変化",
            table(("条件", "最終種数の平均", "観測最大種数", "最終平均ノード数", "最終平均接続数"), notes)]
        all_stats = {(r["method"], r["split"], r["role"]): r["mean"] for r in summary_rows if r["field"] == "lines"}
        methods = sorted({key[0] for key in all_stats})
        body[2:2] = ["## GAとNEATの比較", table(("条件", "最終S", "最終L", "検証選択S", "検証選択L"),
                      [(m, *(f"{all_stats[m, split, role]:.3f}" for role in ("final", "selected") for split in "SL")) for m in methods])]
    return "\n\n".join(body) + "\n"


def command(*args, capture=False):
    result = subprocess.run(args, cwd=ROOT, check=True, capture_output=capture, text=capture,
                            encoding="utf-8" if capture else None)
    return result.stdout.strip() if capture else None


def publish_report(path):
    report = path.relative_to(ROOT).as_posix()
    readme_file = ROOT / "README.md"
    marker = "- [Phase 3.0〜3.1 進化型ネットワークの実験プロトコル](docs/phase30-31-protocol.md)"
    phase = "3.0" if path.stem == "phase30-report" else "3.1"
    link = f"- [Phase {phase} 研究結果]({report})"

    def git(*args):
        return command("git", *args, capture=True)

    if git("branch", "--show-current") != "main":
        raise ValueError("Phase 3 report must be published from main")
    staged = set(git("diff", "--cached", "--name-only").splitlines())
    if not staged <= {report, "README.md"}:
        raise ValueError("Unrelated changes are staged")
    if not (ROOT / "THIRD_PARTY_NOTICES.md").is_file():
        raise ValueError("Missing third-party licence notices")
    if re.search(r"(?i)([A-Z]:\\Users\\|github_pat_|ghp_[A-Za-z0-9]{20,})", path.read_text(encoding="utf-8")):
        raise ValueError("Non-public information in the report")
    content = readme_file.read_text(encoding="utf-8")
    if git("status", "--porcelain", "--", "README.md"):
        if content.replace(f"{link}\n", "") != git("show", "HEAD:README.md") + "\n":
            raise ValueError("README contains unrelated changes")
    if link not in content:
        if content.count(marker) != 1:
            raise ValueError("Phase 3 README section changed")
        insertion = marker if phase == "3.0" else "- [Phase 3.0 研究結果](docs/phase30-report.md)"
        if insertion not in content:
            insertion = marker
        readme_file.write_text(content.replace(insertion, f"{insertion}\n{link}"), encoding="utf-8")
    command("git", "add", "--", report, "README.md")
    command("git", "diff", "--cached", "--check")
    if git("diff", "--cached", "--name-only"):
        command("git", "commit", "-m", f"Publish measured {path.stem} results")
    head = git("rev-parse", "HEAD")
    for attempt in range(3):
        try:
            command("git", "push", "origin", "main")
            if git("ls-remote", "origin", "refs/heads/main").split()[0] != head:
                raise RuntimeError("GitHub main differs from local main")
            return head
        except (subprocess.CalledProcessError, RuntimeError, IndexError):
            if attempt == 2:
                raise
            sleep(20 * (attempt + 1))


def analyze(output, family, publish):
    from .evolution_plots import figures

    phase = "30" if family == "GA" else "31"
    folder = output / "analysis" / f"phase{phase}"
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / "done.json"
    if done.exists() and (not publish or load(done)["pushed"]):
        return load(done)
    manifest = load(output / "manifest.json")
    pilot = load(output / "pilot/done.json")
    families = ("GA",) if family == "GA" else ("GA", "NEAT")
    seed_rows, history, training, validation, replays, fitness = gather(output, families, manifest["settings"])
    reference, dqn = references()
    aggregates = summary(seed_rows)
    paired = pair(seed_rows, dqn)
    for name, data in (("formal-by-seed", seed_rows), ("formal-summary", aggregates), ("phase1-dqn-reference", reference),
                       ("paired-vs-dqn-c", paired), ("training-summary", training), ("generations", history),
                       ("validation-curves", validation), ("replay-index", replays), ("fitness-distribution", fitness)):
        write_csv(folder / f"{name}.csv", data)
    if family == "NEAT":
        networks = folder / "networks"
        networks.mkdir(exist_ok=True)
        stages = {(r["method"], r["seed"], r["generation"]) for r in replays
                  if r["method"].startswith("NEAT") and r["kind"] == "growth"}
        for method, seed, generation in sorted(stages):
            source = directory(output, method, seed) / "models" / f"g{generation:06}.pkl"
            graph = restore(source)["graph"]
            if graph is not None:
                save(networks / f"{method}-{seed}-g{generation:06}.json", {
                    "method": method, "seed": seed, "generation": generation, "inputs": 222, "outputs": 80, **graph,
                })
    figures(folder, seed_rows, history, validation, reference, fitness)
    size = inventory(output)
    tested = command(sys.executable, "-m", "pytest", "-q", capture=True)
    match = re.search(r"\b(\d+) passed\b", tested)
    if not match or int(match[1]) < 69:
        raise RuntimeError("Phase 3 requires the complete test suite")
    (folder / "pytest.log").write_text(tested + "\n", encoding="utf-8")
    command(sys.executable, "-m", "pip", "check")
    replay_count = sum(r["status"] == "verified" and r["method"].startswith(family) for r in replays)
    report = ROOT / "docs" / f"phase{phase}-report.md"
    report.write_text(markdown(family, aggregates, training, reference, validation, seed_rows, paired,
                               pilot, replay_count, size, int(match[1])), encoding="utf-8")
    commit = publish_report(report) if publish else None
    result = {"family": family, "runs": sum(r["method"].startswith(family) for r in training),
              "placements": sum(r["placements"] for r in training if r["method"].startswith(family)),
              "tested": int(match[1]), "verified_replays": replay_count, "disk_bytes": size,
              "commit": commit, "pushed": bool(commit)}
    save(done, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--family", choices=("GA", "NEAT"), required=True)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    print(analyze(args.output, args.family, args.publish), flush=True)


if __name__ == "__main__":
    main()

"""Build, verify and publish the Phase 4 research report."""

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean
from time import sleep, time

from .phase21 import ROOT, load, save
from .phase4 import DEFAULT, NAMES, execution_for
from .q_memory import GIB


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def table(headers, entries):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [headers, ["---"] * len(headers), *entries])


def markdown(output, result, tests, elapsed):
    analysis = output / "analysis"
    summary = rows(analysis / "summary.csv")
    paired = rows(analysis / "factorial-summary.csv")
    hardware = rows(analysis / "hardware.csv")
    training = rows(analysis / "training-summary.csv")
    refs = rows(analysis / "reference.csv")
    pilot = execution_for(output)
    by_metric = {(r["factor"], r["role"], r["split"], r["metric"]): r for r in summary}
    benchmarks, goals = [], []
    for factor in "ABCD":
        for role in ("million", "selected"):
            for split in "SL":
                def get(metric, stat="mean"):
                    return float(by_metric[factor, role, split, metric][stat])

                benchmarks.append((NAMES[factor], role, split, *(f"{get(key):.3f}" for key in (
                    "score", "lines", "pieces", "lines_per_100")), f"{get('lines','sd'):.3f}",
                    f"{get('clear_1'):.1%}", f"{get('budget_reached'):.1%}", f"{get('inference_pieces_per_s'):.0f}"))
                goals.append((NAMES[factor], role, split,
                              *(f"{get(f'clear_{x}'):.1%}" for x in (2, 5, 10)),
                              *(f"{get(f'reach_{x}'):.1%}" for x in (50, 100, 200, 500, 1000))))
    effects = [(r["role"], r["split"], r["metric"], r["effect"],
                *(f"{float(r[key]):.3f}" for key in ("mean", "median", "sd", "min", "max")), f"{r['positive']}/5")
               for r in paired if r["metric"] in ("lines", "pieces", "score")]
    training_rows = []
    for factor in "ABCD":
        group = [r for r in training if r["factor"] == factor]
        training_rows.append((NAMES[factor], group[0]["device"],
                              f"{sum(float(r['elapsed_s']) for r in group)/3600:.3f}",
                              f"{mean(float(r['pieces_per_s']) for r in group):.0f}",
                              f"{mean(float(r['reward_rate']) for r in group):.3%}",
                              f"{mean(float(r['buffer_reward_rate']) for r in group):.3%}",
                              sum(int(r["collapse_events"]) > 0 for r in group),
                              f"{max(int(r['peak_torch_vram_bytes']) for r in group)/GIB:.3f}"))
    references = [(r["method"], r["budget"], r["split"], r["role"], *(f"{float(r[k]):.3f}" for k in ("score", "lines", "pieces")))
                  for r in refs if r["role"] == "final"]
    pilot_table = [(p["device"], NAMES[p["factor"]], "完了" if p["success"] else "保存停止または保留",
                    f"{p['pieces_per_s']:.0f}" if p.get("pieces_per_s") else "—",
                    f"{min(r['commit'] for r in p['telemetry'])/GIB:.2f}" if p.get("telemetry") else "—") for p in pilot["trials"]]
    rank = sorted(NAMES, key=lambda factor: (-result["validation_selected_lines"][factor], factor))
    recommendation = rank[0]
    chosen = result["validation_selected_lines"][recommendation]
    scope = [
        "# Phase 4.0・4.1　CNNと盤面二値化の2×2比較",
        "5学習ルートを独立単位とし、既存MLP-Rawを再利用した。新規3条件は各5ラン・各100万固定・247,500更新。"
        "100万固定と検証100環境seedで選択したモデルを継続S/Lで評価した。独立評価seed 30000〜30199の予約を維持した。"
        " [実験プロトコル](phase40-41-protocol.md)",
        "## 正式S/L評価",
        table(("条件", "モデル", "評価", "スコア", "消去行", "固定数", "100固定あたり消去行", "消去行の標本SD",
               "消去達成率", "上限到達率", "推論固定/秒"), benchmarks),
        "## 累計消去と固定数への到達率",
        table(("条件", "モデル", "評価", "2行以上", "5行以上", "10行以上", "50固定", "100固定", "200固定", "500固定", "1000固定"), goals),
        "## 学習seed内の対応差",
        table(("モデル", "評価", "指標", "効果", "平均差", "中央値", "標本SD", "最小", "最大", "正の差"), effects),
        f"検証選択モデルの消去行を5ルートで等重み集計すると **{NAMES[recommendation]}** が首位（{chosen:.3f}行）。"
        "条件間の差はこの5ルートと学習予算における探索的推定。正式S/Lの結果は継続比較に使用した。",
        "## 学習の安定性と処理速度",
        table(("条件", "処理装置", "学習時間合計（時）", "平均固定/秒", "学習中の非ゼロ報酬率", "最終バッファ非ゼロ率",
               "崩壊フラグのseed数", "完了プロセスの最大PyTorch VRAM GiB"), training_rows),
        "崩壊フラグにはPhase 2.1から継続した検証20 seedの基準を使用した。代表合法IDに対するQ値分布、"
        "同時消去の構成比、学習ルート内とルート間の中央値・標本SD・最小最大は集計CSVに収録した。"
        "右打ち切りの生存曲線は学習ルートごとの推定を等重みで平均した。",
        "## 既存方式との参照比較",
        table(("方法", "学習予算", "評価", "モデル", "消去行", "スコア", "固定数"), references),
        "## パイロットと保存",
        table(("実行候補", "条件", "状態", "固定/秒", "観測コミット残量の最小 GiB"), pilot_table),
        f"正式実行は `{pilot['profile']}` を採用した。正式学習のパイロット見積もりは {pilot['estimated_training_s']/3600:.2f} 時間、"
        f"実測の監督時間は学習 {result['stages_s']['training']/3600:.2f} 時間、評価 {result['stages_s']['evaluation']/3600:.2f} 時間。"
        f"開始から集計まで {elapsed/3600:.2f} 時間。モデルと完全状態の保存見積もりは {pilot['estimated_checkpoint_bytes']/GIB:.2f} GiB、"
        f"Phase 4の保存容量は {result['disk_bytes']/GIB:.2f} GiB。既存条件のフル再開状態は読み取り専用とした。",
        f"正式学習の最大同時実行は {result['max_parallel']} ラン。Windowsコミット使用量最大は {result['max_commit']/GIB:.2f} GiB、"
        f"残量最小は {result['min_commit_free']/GIB:.2f} GiB、正式実行中の最大観測GPU使用率は "
        f"{max(int(r['gpu_pct']) for r in hardware)}%。pytest {tests} 件合格。"
        f"新規リプレイ {result['new_replays']} 件を検証し、既存リプレイ {result['reused_replays']} 件を索引に追加した。",
        "図、正式評価CSV、初回消去・代表・成長比較リプレイの索引は `artifacts/phase4/analysis/` に保存した。",
    ]
    if pilot.get("original_profile"):
        history = output / "execution-inline.json"
        path = ([load(history)["original_profile"], load(history)["profile"], pilot["profile"]] if history.exists()
                else [pilot["original_profile"], pilot["profile"]])
        estimate = pilot.get("estimated_remaining_after_switch_s")
        remaining = f"切替時点の残り学習見積もりは {estimate/3600:.2f} 時間。" if estimate is not None else ""
        scope.insert(-3, f"正式学習中の収集方式は {' → '.join(f'`{profile}`' for profile in path)} の順。"
                         "同じ8レーン、探索乱数、Replay、モデル、オプティマイザを各保存点から復元した。" + remaining)
    memory_file = output / "windows-pagefile.json"
    if memory_file.exists():
        import json
        memory = json.loads(memory_file.read_text(encoding="utf-8-sig"))
        volumes = "、".join(f"`{p['Name']}` 割当{p['AllocatedBaseSize']:,} MiB・使用{p['CurrentUsage']:,} MiB・"
                            f"ピーク{p['PeakUsage']:,} MiB" for p in memory["page_files"])
        management = "システム管理" if memory["automatically_managed"] else "手動管理"
        scope.append(f"調査時のページファイルは{management}（{volumes}）。コミット上限は "
                     f"{memory['commit_limit_bytes']/GIB:.2f} GiB。Windows設定は維持した。 "
                     "[Microsoftのページファイル解説](https://learn.microsoft.com/en-us/troubleshoot/windows-client/performance/how-to-determine-the-appropriate-page-file-size-for-64-bit-versions-of-windows)")
    safety_file = output / "runtime-safety.json"
    if safety_file.exists():
        safety = load(safety_file)
        scope.append(f"利用者承認後の運用では、起動後のコミット予備枠を {safety['commit_start_reserve_bytes']/GIB:.0f} GiB、"
                     f"緊急保存の実測判定を {safety['commit_emergency_reserve_bytes']/GIB:.0f} GiB未満とした。RAMとVRAMの基準を維持した。")
    return "\n\n".join(scope) + "\n"


def command(*args, capture=False):
    result = subprocess.run(args, cwd=ROOT, check=True, capture_output=capture, text=capture,
                            encoding="utf-8" if capture else None)
    return result.stdout.strip() if capture else None


def publish_report():
    paths = {"README.md", "docs/phase4-report.md"}

    def git(*args):
        return command("git", *args, capture=True)

    if git("branch", "--show-current") != "main" or not set(git("diff", "--cached", "--name-only").splitlines()) <= paths:
        raise RuntimeError("Report publication requires main and no unrelated staged files")
    report = ROOT / "docs/phase4-report.md"
    if not (ROOT / "THIRD_PARTY_NOTICES.md").is_file() or re.search(
        r"(?i)[A-Z]:\\Users\\|github_pat_|ghp_[A-Za-z0-9]{20,}", report.read_text(encoding="utf-8")
    ):
        raise ValueError("Missing licence notice or non-public report content")
    readme = ROOT / "README.md"
    content = readme.read_text(encoding="utf-8")
    marker = "- [Phase 4.0〜4.1 CNN・盤面表現の実験プロトコル](docs/phase40-41-protocol.md)"
    link = "- [Phase 4.0〜4.1 研究結果](docs/phase4-report.md)"
    if marker not in content:
        raise ValueError("Phase 4 README section is missing")
    if git("status", "--porcelain", "--", "README.md") and content.replace(f"{link}\n", "") != git("show", "HEAD:README.md") + "\n":
        raise ValueError("Unrelated README changes")
    if link not in content:
        readme.write_text(content.replace(marker, f"{marker}\n{link}"), encoding="utf-8")
    command("git", "add", "--", *sorted(paths))
    command("git", "diff", "--cached", "--check")
    if git("diff", "--cached", "--name-only"):
        command("git", "commit", "-m", "Publish measured Phase 4 CNN and representation results")
    head = git("rev-parse", "HEAD")
    for attempt in range(3):
        try:
            command("git", "push", "origin", "main")
            if git("ls-remote", "origin", "refs/heads/main").split()[0] != head:
                raise RuntimeError("GitHub main does not match local main")
            return head
        except (RuntimeError, IndexError, subprocess.CalledProcessError):
            if attempt == 2:
                raise
            sleep(20 * (attempt + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    analysis = args.output / "analysis/done.json"
    if not analysis.exists():
        from .phase4_analysis import analyze
        analyze(args.output)
    result = load(analysis)
    if (result["runs"], result["new_placements"]) != (20, 15_000_000):
        raise ValueError("Incomplete formal Phase 4 ledger")
    validation = command(sys.executable, "-m", "pytest", "-q", capture=True)
    match = re.search(r"\b(\d+) passed\b", validation)
    if not match or int(match[1]) < 82:
        raise RuntimeError("Phase 4 requires the entire test suite")
    command(sys.executable, "-m", "pip", "check")
    (args.output / "analysis/pytest.log").write_text(validation + "\n", encoding="utf-8")
    elapsed = time() - load(args.output / "status.json")["started"]
    report = ROOT / "docs/phase4-report.md"
    report.write_text(markdown(args.output, result, int(match[1]), elapsed), encoding="utf-8")
    commit = publish_report() if args.publish else None
    delivery = {**result, "commit": commit, "pushed": bool(commit), "tests_passed": int(match[1]), "ended": time()}
    save(args.output / "delivery.json", delivery)
    print(delivery, flush=True)


if __name__ == "__main__":
    main()

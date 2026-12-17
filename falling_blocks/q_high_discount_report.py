"""Generate a Phase 2.2 report from the completed experiment."""

import argparse
from pathlib import Path

from .phase21 import load
from .q_analysis import read_csv
from .q_high_discount import DQN, PAIRS


def build(root, tests=None):
    manifest = load(root / "manifest.json")
    analysis = root / "analysis"
    run = load(analysis / "done.json")
    if (run["additional_runs"], run["additional_placements"]) != (10, 10_000_000):
        raise ValueError("Phase 2.2 budget is incomplete")
    stats = {(r["condition"], r["role"], r["split"], r["metric"]): r
             for r in read_csv(analysis / "across_seeds.csv") if r["within_seed"] == "mean"}
    validation = read_csv(analysis / "validation_ranking.csv")
    pairs = read_csv(analysis / "paired.csv")
    training = read_csv(analysis / "training.csv")
    q = read_csv(analysis / "q_distribution.csv")
    choice = run["recommendation"]
    seeds = ", ".join(map(str, manifest["training_seeds"]))
    text = [
        "# Phase 2.2 高割引率の評価結果", "",
        f"RTX 4060でDQN-D（γ=0.9975）とDQN-E（γ=0.999）を各5学習seed（{seeds}）で、"
        "各100万固定・247,500更新まで学習した。追加10ランで計1,000万固定。"
        "DQN-A/B/CとDDQNのモデル・評価・Q統計はPhase 2.1から再利用した。"
        " [プロトコル](phase22-protocol.md)", "",
        "## 割引率の推奨", "",
        f"検証に基づく推奨は **γ={choice['gamma']:g}**。"
        "各学習seedで検証100環境seedにより選択したチェックポイントの平均消去行数を、"
        "DQNの割引率ごとに5学習seedで平均した。"
        "推奨と選択点を保存してから新条件の継続ベンチマークを実行した。", "",
        "| 順位 | 方策 | γ | 検証平均消去行 | 検証平均固定 | 検証平均スコア |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for rank, row in enumerate(validation, 1):
        text.append(f"| {rank} | {row['condition']} | {row['gamma']} | {float(row['lines']):.3f} | "
                    f"{float(row['pieces']):.3f} | {float(row['score']):.3f} |")
    text.extend([
        "", "## 継続ベンチマークS/L", "",
        f"新規{run['new_episodes']:,}エピソード、既存{run['reference_episodes']:,}エピソード。"
        "Sは200環境seed・上限1,000固定、Lは50環境seed・上限10,000固定。"
        "消去行は5学習seedの平均 ± 標本SD。固定数・スコアも5学習seedの集計平均。", "",
    ])
    for role, title in (("million", "100万固定時点"), ("selected", "検証選択モデル")):
        text.extend([f"### {title}", "",
                     "| 方策 | S 消去行 ± SD | S 固定 | S スコア | L 消去行 ± SD | L 固定 | L スコア |",
                     "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for name in (*DQN, "DDQN-A", "DDQN-B", "DDQN-C"):
            values = []
            for split in ("S", "L"):
                score = stats[name, role, split, "lines"]
                values.append(f"{float(score['mean']):.3f} ± {float(score['sd']):.3f}")
                values.extend(f"{float(stats[name, role, split, key]['mean']):.3f}" for key in ("pieces", "score"))
            text.append(f"| {name} | " + " | ".join(values) + " |")
        text.append("")
    text.extend([
        "### 学習seedを対応づけた消去行の差", "",
        "| 時点 | 候補−参照 | S 平均差 | S 勝・負・同点 | L 平均差 | L 勝・負・同点 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for role in ("million", "selected"):
        for candidate, reference in PAIRS:
            by_split = {r["split"]: r for r in pairs if r["candidate"] == candidate
                        and r["reference"] == reference and r["role"] == role and r["metric"] == "lines"}
            values = []
            for split in ("S", "L"):
                row = by_split[split]
                values.extend((f"{float(row['mean_difference']):+.3f}",
                               f"{row['positive']}・{row['negative']}・{row['ties']}"))
            text.append(f"| {role} | {candidate}−{reference} | " + " | ".join(values) + " |")
    text.extend([
        "", "各対は独立した学習ルート5本。評価エピソードは独立した学習反復に数えない。"
        "固定数・スコア・100固定当たり消去行数の対応差と符号検定の参考値は paired.csv に記録した。", "",
        "## 報酬・学習安定性・Q分布", "",
        "| 方策 | 非ゼロ報酬率の範囲 | 最終buffer非ゼロ件数 | 改善 / 5 | 性能崩壊 / 5 | 合法Q中央値のseed間範囲 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    high = manifest["settings"]["conditions"]
    final = manifest["training"]["pieces"]
    for name in ("DQN-C", *high):
        subset = [r for r in training if r["condition"] == name]
        rates = [float(r["reward_rate"]) for r in subset]
        counts = [int(r["buffer_nonzero"]) for r in subset]
        improved = sum(r["improved_from_start"] == "True" for r in subset)
        collapsed = sum(int(r["collapse_events"]) > 0 for r in subset)
        medians = [float(r["median"]) for r in q if r["condition"] == name
                   and int(r["placements"]) == final and r["kind"] == "all_legal"]
        text.append(f"| {name} | {min(rates):.4%}〜{max(rates):.4%} | {min(counts):,}〜{max(counts):,} | "
                    f"{improved} | {collapsed} | {min(medians):.3f}〜{max(medians):.3f} |")
    peaks = [max(float(r["peak_interval_max_q"]) for r in training if r["condition"] == name) for name in high]
    text.extend([
        "", f"バッチ最大Qの区間平均のピークはDQN-Dで{peaks[0]:,.2f}、DQN-Eで{peaks[1]:,.2f}。"
        "この学習ログには非合法IDも含む。共通検証局面の合法Q分位点は q_distribution.csv に収録した。"
        "Qの値だけで過大評価や性能低下の因果は判断できない。性能崩壊の定義はPhase 2.1と共通。", "",
        "## 独立評価パネル", "",
        "30000〜30199を最終独立評価用に予約した。Sは200個すべて、Lは30000〜30049。"
        "今回はこの範囲を使用していない。20000〜20199は継続比較に使い、"
        "学習後のモデル選択と割引率の推奨には検証用10000〜10099を使用した。", "",
        "## 実行時間と成果物", "",
    ])
    runtime = run["runtime"]
    text.extend([
        f"並行学習は{runtime.get('training_s', 0.):,.1f}秒、"
        f"検証選択は{runtime.get('validation_s', 0.):.1f}秒、"
        f"継続ベンチマークは{runtime.get('formal_s', 0.):.1f}秒、"
        f"集約・可視化は{run['analysis_s']:.1f}秒。", "",
        "モデル・完全再開状態・検証代表リプレイは artifacts/phase22/seed-*/ 以下、"
        "seed別集計・対応差・Q分布・図は analysis/ 以下に保存した。"
        + (f"pytestは{tests}件合格。" if tests is not None else ""), "",
    ])
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("artifacts/phase22"))
    parser.add_argument("--output", type=Path, default=Path("docs/phase22-report.md"))
    parser.add_argument("--tests", type=int)
    args = parser.parse_args()
    args.output.write_text(build(args.input, args.tests), encoding="utf-8")


if __name__ == "__main__":
    main()

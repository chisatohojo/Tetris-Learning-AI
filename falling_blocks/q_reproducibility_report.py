"""Build the Phase 2.1 Japanese report from verified analysis artifacts."""

import argparse
from pathlib import Path
from statistics import mean

from .phase21 import load, seed_directory
from .q_analysis import read_csv


def fmt(value):
    return f"{float(value):.3f}"


def build(root, original, tests):
    manifest = load(root / "manifest.json")
    path = root / "analysis"
    done = load(path / "done.json")
    rows = read_csv(path / "across_seeds.csv")
    training = read_csv(path / "training.csv")
    pairs = read_csv(path / "paired_algorithms.csv")
    gamma = read_csv(path / "gamma_trends.csv")
    associations = read_csv(path / "reward_correlation.csv")
    scores = read_csv(path / "by_seed.csv")
    q_values = read_csv(path / "q_distribution.csv")
    conditions = manifest["phase2"]["conditions"]
    old = manifest["settings"]["original_seed"]
    seeds = done["training_seeds"]
    if done["models"] != 30 or done["additional_placements"] != 24_000_000 or len(seeds) != 5:
        raise ValueError("Reproduction results are incomplete")
    roots = {s: original if s == old else seed_directory(root, s) for s in seeds}
    distinct_formal = sum(load(folder / "comparison/done.json")["episodes"] for folder in roots.values())
    additional = [r for r in training if int(r["seed"]) != old]
    diagnostics = {(r["condition"], int(r["seed"])): r for r in training}
    summary = {(r["condition"], r["role"], r["split"], r["metric"], r["within_seed"]): r for r in rows}
    by_seed = {(r["condition"], int(r["seed"]), r["role"], r["split"]): r for r in scores}
    output = [
        "# Phase 2.1 再現性検証結果", "",
        "RTX 4060で追加24ランを各100万固定・247,500更新まで学習し、合計2,400万固定に達した。"
        f"Phase 2の既存6ランを再利用し、各条件5学習seed・計30ランを比較した。"
        f"学習ルートは {', '.join(map(str, seeds))}。"
        "Phase 2のゲーム・観測・報酬・MLP・学習設定・評価条件を使用した。"
        " [実行・分析プロトコル](phase21-protocol.md)", "",
        "## 正式S/L", "",
        f"合計{distinct_formal:,}エピソードの保存済み評価を使用。"
        "Sは200 seed・上限1,000固定、Lは50 seed・上限10,000固定。"
        "以下は学習seedごとのエピソード平均を5本で平均した値。±は学習seed間の標本SD。", "",
    ]
    for role, title in (("million", "100万固定モデル"), ("selected", "各学習seedの検証選択モデル")):
        output.extend([f"### {title}", "",
                       "| 条件 | S スコア | S 消去行 ± SD | S 固定 | L スコア | L 消去行 ± SD | L 固定 |",
                       "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for condition in conditions:
            cells = []
            for split in ("S", "L"):
                get = lambda metric: summary[condition, role, split, metric, "mean"]
                lines = get("lines")
                cells.extend((fmt(get("score")["mean"]), f"{fmt(lines['mean'])} ± {fmt(lines['sd'])}",
                              fmt(get("pieces")["mean"])))
            output.append(f"| {condition} | " + " | ".join(cells) + " |")
        output.append("")
    output.extend([
        "エピソード中央値、100固定当たり消去行、到達率、および学習seed間のSD・最小・最大は"
        " by_seed.csv と across_seeds.csv に収録。各学習seedが1実験単位であり、"
        "同じモデルの200または50評価エピソードを独立の学習反復として数えていない。", "",
        "## 仮説の検証", "",
        "### γの影響とDQN/DDQNの比較", "",
        "100万時点のγ増加に伴う消去行数の単調増加を、同じルート内で数えた。"
        "DQN−DDQNは同じγ・ルートで平均消去行数を引いた対差。", "",
        "| 条件 | S 厳密単調増加 / 5 | L 厳密単調増加 / 5 |",
        "| --- | ---: | ---: |",
    ])
    for algorithm in ("DQN", "DDQN"):
        matched = [r for r in gamma if r["role"] == "million" and r["algorithm"] == algorithm]
        data = {r["split"]: r for r in matched}
        output.append(f"| {algorithm} | {data['S']['strictly_increasing']} | {data['L']['strictly_increasing']} |")
    output.extend(["", "| γ | S DQN勝−負−同点 | S 平均対差 | L DQN勝−負−同点 | L 平均対差 |",
                   "| --- | ---: | ---: | ---: | ---: |"])
    for discount in (0.95, 0.99, 0.995):
        data = {r["split"]: r for r in pairs if r["role"] == "million" and float(r["gamma"]) == discount}
        cells = []
        for split in ("S", "L"):
            row = data[split]
            cells.extend((f"{row['positive']}−{row['negative']}−{row['ties']}",
                          f"{float(row['paired_mean_lines_difference']):+.3f}"))
        output.append(f"| {discount} | " + " | ".join(cells) + " |")
    output.extend([
        "", "対差の符号検定と検証選択モデルに対する同じ比較をCSVに保存した。"
        "5反復で複数の対照を比較する探索的な結果として解釈する。", "",
        "### DDQN・γ=0.95", "",
        "| 学習ルート | 100万 S 平均固定 | 100万 S 平均消去行 | 検証20のピーク平均行 | 終了まで続いた崩壊 |",
        "| --- | ---: | ---: | ---: | --- |",
    ])
    for seed in seeds:
        row = by_seed["DDQN-A", seed, "million", "S"]
        diag = diagnostics["DDQN-A", seed]
        flag = "あり" if diag["collapsed_at_million"] == "True" else "なし"
        output.append(f"| {seed} | {fmt(row['pieces_mean'])} | {fmt(row['lines_mean'])} | "
                      f"{fmt(diag['validation_peak_lines'])} | {flag} |")
    pieces = [float(by_seed["DDQN-A", seed, "million", "S"]["pieces_mean"]) for seed in seeds]
    below_baseline = sum(value < 19.785 for value in pieces)
    output.extend([
        "", f"Phase 1のR-BはSで平均19.785固定。DDQN・γ=0.95の100万時点では"
        f"{below_baseline}/5学習seedがこの値を下回った。範囲は{min(pieces):.2f}〜{max(pieces):.2f}固定。", "",
        "### 報酬の疎さと学習中の崩壊", "",
        "| 条件 | 非ゼロ報酬率 最小〜最大 | 最終buffer 非ゼロ件数 最小〜最大 | "
        "報酬率と最終S消去行のSpearman ρ | 改善 / 5 | 崩壊あり / 5 | 終了まで継続 / 5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in conditions:
        subset = [r for r in training if r["condition"] == name]
        rates = [float(r["reward_rate"]) for r in subset]
        buffers = [int(r["buffer_nonzero"]) for r in subset]
        rho = next(r["spearman_reward_rate_vs_lines"] for r in associations
                   if r["condition"] == name and r["role"] == "million" and r["split"] == "S")
        improved = sum(r["improved_from_start"] == "True" for r in subset)
        collapsed = sum(int(r["collapse_events"]) > 0 for r in subset)
        still = sum(r["collapsed_at_million"] == "True" for r in subset)
        output.append(f"| {name} | {min(rates):.4%}〜{max(rates):.4%} | {min(buffers):,}〜{max(buffers):,} | "
                      f"{fmt(rho) if rho else '算出不可'} | {improved} | {collapsed} | {still} |")
    output.extend([
        "", "相関は条件ごとに5学習seedで計算した。消去できる方策ほど学習中に報酬を得る逆方向の関係や、"
        "盤面分布の差もあり、報酬頻度の因果効果は推定できない。"
        "学習崩壊は固定20検証seedで事前定義の低下条件を連続して満たした場合を指し、数値発散とは別扱い。", "",
        "## Q値・再生用素材", "",
        f"共通の検証パネル{q_values[0]['states']}局面で合法Qと局面内最大Qの分布を計測した。"
        "同一局面を用いることで、各方策が訪れた局面の違いに左右されずQを比較できる。"
        "分位点と最小・最大は q_distribution.csv に保存した。", "",
        f"追加ランの途中保存・検証代表例に加え、分析用の代表リプレイ{done['extra_replays']}本を保存した。"
        "正式Sの上位・下位を各条件で選び、成長比較は検証で選んだルートを同じ環境seedで学習初期から再生した。"
        "代表例は分布全体の代替ではない。", "",
        "## 実行に要した時間", "",
    ])
    wall = done["runtime"].get("training_scheduler_s")
    evaluation_wall = done["runtime"].get("evaluation_scheduler_s")
    episodes_s = sum(float(r["training_s"]) for r in additional)
    output.append(f"追加24ランの条件別学習壁時計の合計は{episodes_s:,.1f}秒"
                  + (f"、並行学習の実壁時計は{wall:,.1f}秒" if wall is not None else "")
                  + (f"、評価は{evaluation_wall:,.1f}秒" if evaluation_wall is not None else "")
                  + f"、集約・可視化は{done['analysis_s']:.1f}秒。")
    output.extend([
        f"平均学習速度のラン間平均は{mean(float(r['pieces_per_s']) for r in additional):,.0f}固定/秒。"
        "RTX 4060の同時実行はスケジューラーのRAM・VRAMガードで制御した。"
        "GPU割り当てエラーによる起動失敗は、保存点から再開して条件を維持した。"
        + (f"pytestは{tests}件合格。" if tests else ""), "",
        "Phase 2.1 の図・CSV・追加再生は artifacts/phase21/analysis/、"
        "新規学習のチェックポイントと完全再開状態は artifacts/phase21/seed-*/ に保存した。", "",
        "比較を次に拡張する場合は、探索・リプレイ仕様とseed分離を明示し、今回の5ルートと同じ固定予算で評価する。", "",
    ])
    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("artifacts/phase21"))
    parser.add_argument("--original", type=Path, default=Path("artifacts/phase2-formal"))
    parser.add_argument("--output", type=Path, default=Path("docs/phase21-report.md"))
    parser.add_argument("--tests", type=int)
    args = parser.parse_args()
    args.output.write_text(build(args.input, args.original, args.tests), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Generate a Japanese result report after the Phase 2 comparison completes."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .experiment import write_csv


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def json_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def cell(row):
    return (f"{float(row['score']):,.2f} / {float(row['lines']):,.3f} / "
            f"{float(row['pieces']):,.2f} / {float(row['budget_reached']):.1%}")


def render(root, pilot, tests):
    comparison = root / "comparison"
    complete = load(comparison / "done.json")
    choice = complete["selection"]
    selected = choice["per_condition"]
    best = choice["best_overall"]
    training = {name: load(root / name / "done.json") for name in selected}
    config = next(iter(training.values()))["metadata"]["config"]
    budget = config["pieces"]
    if any(r["placements"] != budget or r["updates"] != 247_500 for r in training.values()):
        raise ValueError("Incomplete placements or incorrect update budget")
    published = {(r["condition"], r["policy"]): r for r in csv_rows(comparison / "comparison.csv")}
    costs = [r for name in training for r in json_lines(root / name / "hardware.jsonl")]
    gpu = [r for r in costs if "gpu_pct" in r]
    pilot_choice = load(pilot)["selected"]

    text = [
        "# Phase 2 評価結果", "",
        "RTX 4060でDQN/DDQN各3条件を学習し、合計600万ピースを固定した。"
        "各条件100万固定・247,500更新、各1学習seedの探索的比較。"
        "Phase 1方策の値には保存済みの正式評価結果を使用した。", "",
        "## 学習設定", "",
        "Type B、生観測222次元、MLP 512→256→128→80（ReLU）、288,720パラメータ。"
        "探索・greedy・TDターゲットに合法マスクを適用した。"
        "Phase 0/1標準のスコア増分で学習した。", "",
        "Adam 0.0001、batch 128、replay 200,000件、10,000固定のウォームアップ後に"
        "4配置ごとに1更新、2,000配置ごとにターゲット同期。Huber loss、勾配クリップ10。"
        "εは最初の500,000配置で1.0から0.05へ線形減衰。", "",
        "## 正式評価", "",
        "Sは200 seed・最大1,000配置、Lは50 seed・最大10,000配置。"
        "各セルはスコア・消去行・固定数のエピソード平均と、上限到達率。", "",
        "| 方策 | γ | S スコア / 行 / 固定 / 到達 | L スコア / 行 / 固定 / 到達 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in training:
        label = f"{name}@{budget}"
        text.append(f"| {name} | {config['conditions'][name][1]} | "
                    f"{cell(published['S', label])} | {cell(published['L', label])} |")
    text.extend([
        "", "### 検証100 seedからの選択", "",
        f"全体選択は **{best['condition']}@{best['placements']}**。"
        f"検証平均は{best['lines']:.2f}行、{best['pieces']:.2f}固定。"
        "各条件の選択モデルの正式評価は以下。最終モデルと一致する場合は正式評価を共用した。", "",
        "| 条件 | 選択配置 | 検証平均行 | 正式S平均行 | 正式L平均行 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for name, row in selected.items():
        label = f"{name}@{row['placements']}"
        text.append(f"| {name} | {row['placements']:,} | {row['lines']:.2f} | "
                    f"{float(published['S', label]['lines']):.3f} | {float(published['L', label]['lines']):.3f} |")
    text.extend([
        "", "### ベースライン・割引率・アルゴリズム", "",
        "| 方策 | S 平均消去行/100固定 | L 平均消去行/100固定 |",
        "| --- | ---: | ---: |",
    ])
    labels = dict.fromkeys(["R-A", "R-B", "H-B1", "H-B2", "H-B3",
                           *[f"{name}@{budget}" for name in training],
                           f"{best['condition']}@{best['placements']}"])
    for label in labels:
        text.append(f"| {label} | {float(published['S', label]['lines_per_100']):.3f} | "
                    f"{float(published['L', label]['lines_per_100']):.3f} |")
    diffs = []
    for suffix in ("A", "B", "C"):
        dqn = float(published["S", f"DQN-{suffix}@{budget}"]["lines"])
        ddqn = float(published["S", f"DDQN-{suffix}@{budget}"]["lines"])
        gamma = config["conditions"][f"DQN-{suffix}"][1]
        diffs.append(f"γ={gamma}で{ddqn - dqn:+.2f}行")
    text.extend([
        "", "最終SのDDQN−DQN差は" + "、".join(diffs) + "。"
        "割引率・アルゴリズムの一般的な優劣は、1学習seedからは確定できない。", "",
        "## 疎報酬と処理性能", "",
        "| 条件 | 初回消去の配置 | 非ゼロ報酬率 | 最終buffer非ゼロ件数 | ゼロ報酬だけのバッチ確率 | 配置/秒 | 壁時計秒 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, r in training.items():
        all_zero = (1 - r["buffer_nonzero"] / r["buffer_count"]) ** config["batch_size"]
        text.append(f"| {name} | {r['first_clear'] or '未観測'} | {r['rewarded'] / budget:.4%} | "
                    f"{r['buffer_nonzero']:,} | {all_zero:.1%} | "
                    f"{r['pieces_per_s']:,.0f} | {r['elapsed_s']:,.1f} |")
    rates = [r["rewarded"] / budget for r in training.values()]
    wall = sum(r["elapsed_s"] for r in training.values())
    text.extend([
        "", f"全条件の非ゼロ報酬率は{min(rates):.4%}〜{max(rates):.4%}。"
        "バッチ確率は最終バッファから現在の方法で128件を復元抽出したときの計算値。"
        "即時報酬が全件ゼロのバッチにも、TDターゲット経由の信号は含まれ得る。", "",
        f"事前パイロットの最速構成は{pilot_choice['workers']}環境・{pilot_choice['inference']}推論で"
        f"{pilot_choice['pieces_per_s']:,.0f}配置/秒。"
        f"正式学習の合計壁時計は{wall:,.1f}秒（保存と20 seed検証を含む）。"
        f"100 seed選択、正式評価と集計は{complete['elapsed_s']:,.1f}秒。", "",
        f"CPU使用率は採取平均{mean(r['cpu_pct'] for r in costs):.1f}%、"
        f"ホストRAM使用量は最大{max(r['ram_used_bytes'] for r in costs) / 2**30:.2f} GiB、"
        f"親子RSSは最大{max(r['process_tree_rss_bytes'] for r in costs) / 2**30:.2f} GiB。"
        f"PyTorch最大割当は{max(r['peak_torch_vram_bytes'] for r in training.values()) / 2**20:.1f} MiB。"
        + (f"GPU利用率は採取平均{mean(r['gpu_pct'] for r in gpu):.1f}%・最大{max(r['gpu_pct'] for r in gpu):.1f}%、"
           f"GPU全体の使用VRAMは最大{max(r['gpu_used_mib'] for r in gpu):,} MiB。" if gpu else ""), "",
        "| 条件 | Huber lossの区間最大 | バッチ最大Qの区間平均のピーク | 最終区間の同Q |",
        "| --- | ---: | ---: | ---: |",
    ])
    for name in training:
        history = [r for r in json_lines(root / name / "training.jsonl") if r["loss"] is not None]
        text.append(f"| {name} | {max(r['loss'] for r in history):.4f} | "
                    f"{max(r['mean_batch_max_q'] for r in history):.3f} | "
                    f"{history[-1]['mean_batch_max_q']:.3f} |")
    text.extend([
        "", "このQ診断には非合法IDの出力も含む。行動選択に実際に使ったQは次節の合法候補監査を参照。", "",
        "## 重複IDとQ値", "",
    ])
    audit = [r for r in csv_rows(comparison / "duplicate_q.csv") if int(r["placements"]) == budget]
    text.extend([
        f"最終モデルの検証代表例で{len(audit)}状態を採取。"
        f"平均合法ID数{mean(float(r['legal_ids']) for r in audit):.2f}、"
        f"平均等価グループ数{mean(float(r['outcomes']) for r in audit):.2f}、"
        f"ID一様と結果一様の平均全変動距離{mean(float(r['id_uniform_total_variation']) for r in audit):.3f}。"
        "無作為探索で結果を選ぶ確率は等価グループの多重度に比例する。", "",
        "| 条件 | 単一ID件数 | 単一ID Q−実現リターン | 複数ID件数 | 複数ID Q−実現リターン | 複数ID内Q幅 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    bias = []
    fmt = lambda value: "—" if value is None else f"{value:.3f}"
    for name in training:
        groups = []
        for multiple in (False, True):
            matches = [r for r in audit if r["condition"] == name and not int(r["episode_censored"])
                       and (int(r["chosen_group_size"]) > 1) == multiple]
            row = {
                "condition": name, "multiple": multiple, "n": len(matches),
                "q_minus_return": mean(float(r["q_minus_return"]) for r in matches) if matches else None,
                "spread": mean(float(r["chosen_group_q_spread"]) for r in matches) if matches else None,
            }
            groups.append(row)
            bias.append(row)
        single, multiple = groups
        text.append(f"| {name} | {single['n']} | {fmt(single['q_minus_return'])} | {multiple['n']} | "
                    f"{fmt(multiple['q_minus_return'])} | {fmt(multiple['spread'])} |")
    write_csv(comparison / "q_bias_summary.csv", bias)
    text.extend([
        "", "打ち切りのない代表プレイで割引実現リターンと比較した。"
        "差には局面ごとの報酬や行動選択が影響するため、重複IDによる過大評価の因果は未確定。", "",
        "## 成果物と次の実験", "",
        f"正式評価{complete['episodes']:,}エピソード。学習ログ・全チェックポイント・検証代表JSONLは"
        " artifacts/phase2-formal/ の各条件へ、CSV・正式代表JSONL・PNGは comparison/ へ保存した。"
        + (f"pytestは{tests}件合格。" if tests else ""), "",
        "次の実験では複数学習seedを追加し、固定ピース・更新予算を揃えて再計測する。"
        "等価ID単位の抽選は、観測・報酬を固定した独立の比較条件として扱う。", "",
    ])
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("artifacts/phase2-formal"))
    parser.add_argument("--pilot", type=Path, default=Path("artifacts/phase2-pilot-packed/selection.json"))
    parser.add_argument("--output", type=Path, default=Path("docs/phase2-report.md"))
    parser.add_argument("--tests", type=int)
    args = parser.parse_args()
    args.output.write_text(render(args.input, args.pilot, args.tests), encoding="utf-8")


if __name__ == "__main__":
    main()

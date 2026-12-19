"""Deterministic public tables and verification of this run's archived values."""
import json
import sys
from itertools import groupby

from .phase511 import METHODS,OUT,ROOT
from .phase510_report import operations,number,table
from .phase5_catalog import csv_rows
from .experiment import write_csv

DEST = OUT/"analysis"
REPORT = ROOT/"docs/phase511-report.md"
PAIRS = ("FB","GB","FG","FA")


def read(name):
    return csv_rows(DEST/f"{name}.csv")


def lookup(name,keys):
    return {tuple(r[k] for k in keys.split()):r for r in read(name)}


def render():
    t = {}
    panel = lookup("summary","method role split policy metric")
    paired = lookup("paired-summary","method base role split policy metric")
    def result(m,k,p="P0",role="million",split="L",column="mean",fmt="n"):
        return number(panel[m,role,split,p,k][column],fmt)
    def metrics(m,fields,p="P0"):
        return [result(m,k,p,fmt=f) for k,f in fields]
    t["primary"] = table("方式 平均固定 中央値 標本SD 最小 最大 消去行 実得点 得点/100固定 複数行率 見送り率",
        ([m]+[result(m,"pieces",column=k) for k in ("mean","median","sd","minimum","maximum")]+
         metrics(m,[("lines","n"),("score","n"),("score_per_100","n"),("multi","p"),("skip_rate","p")])
         for m in METHODS))
    def differences(m,b):
        def d(k):
            return paired[m,b,"million","L","P0",k]
        return [m+"−"+b]+[number(d("pieces")[k],fmt) for k,fmt in
                  [("mean","d"),("median","d"),("sd","n"),("improved_up","i")]]+[
            number(d(k)["mean"],"d") for k in ("lines","score","score_per_100")]
    t["contrast"] = table("比較 平均固定差 固定差中央値 標本SD 改善数 行数差 得点差 得点効率差",
                          (differences(m,b) for m,b in PAIRS))
    roots = { (r["method"],r["root"]):r for r in read("roots") if
             r["role"]=="million" and r["split"]=="L" and r["policy"]=="P0"}
    t["roots"] = table("ルート A B F G F−B G−B F−G F−A",
        ([s]+[number(roots[m,s]["pieces"]) for m in METHODS]+
        [number(float(roots[m,s]["pieces"])-float(roots[b,s]["pieces"]),"d") for m,b in PAIRS]
         for method,s in roots if method=="A"))
    t["formal"] = table("方式 最終S 消去選択L 生存選択L 最終P4-L P4介入率 危険進入/千固定 危険到達 復旧率 千固定到達 L打切り",
        ([m,result(m,"pieces",split="S"),result(m,"pieces",role="clearance"),result(m,"pieces",role="survival"),
          result(m,"pieces","P4"),result(m,"intervention_rate","P4",fmt="p")]+metrics(m,
           [("entries_per_1000","n"),("danger_reach","p"),("recovery","p"),("reach_1000","p"),("capped","p")])
         for m in METHODS))
    diag = lookup("diagnostic-summary","method point metric")
    def d(m,p,k,f="n"):
        return number(diag[m,str(p*10000),k]["mean"],f)
    t["exposure"] = table("方式 終点万 探索率 切断抽選率 偶然一致 教師混入率 実報酬中探索率 1段 2段 3段 平均段数 終端短縮",
         ([m,str(p)]+[d(m,p,k,"p") for k in ("explore","cuts","coincidence","contaminated","random_share",
             "step_1","step_2","step_3")]+[d(m,p,"effective"),d(m,p,"terminal_used","p")]
             for p in (10,50,100) for m in METHODS))
    t["targets"] = table("方式 終点万 年齢千固定 教師平均 教師SD 教師p10 教師p90 TD絶対誤差 Replay-Q 勾配ノルム 損失",
        ([m,str(p),number(float(diag[m,str(p*10000),"age_mean"]["mean"])/1000)]+
        [d(m,p,k) for k in ("target_mean","target_sd","target_p10","target_p90","td_mae","replay_q_mean",
         "gradient","loss")] for p in (10,50,100) for m in METHODS))
    t["drift"] = table("方式 終点万 当時greedyとの不一致 当時行動との不一致 収集Q 切断前の終端短縮率 実効1段の収集率",
        ([m,str(p)]+[d(m,p,k,f) for k,f in [("drift","p"),("action_drift","p"),("online_q_mean","n"),
        ("terminal_short","p"),("collected_1","p")]] for p in (10,50,100) for m in "FG"))
    def length(p):
        def get(m,k):
            return float(diag[m,str(p*10000),k]["mean"])
        f,g = (get(m,"effective") for m in "FG")
        return [str(p),f"{f:.4f}",f"{g:.4f}",f"{f-g:+.4f}",
                number(get("G","contaminated"),"p"),
                *(str(round(get(m,"random_n")*5)) for m in "FG")]
    t["length"] = table("終点万 F平均段数 G平均段数 F−G G教師混入率 F探索照合数 G探索照合数",
                        map(length,range(10,101,10)))
    probe = lookup("probe-summary","method point scope metric")
    val = lookup("validation-summary","method placements metric")
    def common(m,p):
        def x(scope,k):
            return float(probe[m,str(p*10000),scope,k]["mean"])
        return [m,str(p),number(val[m,str(p*10000),"pieces"]["mean"]),
                number(val[m,str(p*10000),"q"]["mean"]),number(x("visited","q")),number(x("common","q")),
                number(x("fixed","q")),number(x("fixed","actual")),number(x("fixed","bias"),"d"),
                number(x("fixed","mae")),number(x("fixed","censored"),"p")]
    t["value"] = table("方式 保存万 検証固定 全手Q 自盤面Q 共通盤面Q 固定手Q 固定手実績 符号付き誤差 絶対誤差 500生存",
                       (common(m,p) for m in METHODS for p in (50,80,100)))
    def delta(m):
        def change(scope,k):
            return float(probe[m,"1000000",scope,k]["mean"])-float(probe[m,"500000",scope,k]["mean"])
        actual = change("fixed","actual")
        bias = change("fixed","bias")
        move = change("common","q")-change("fixed","q")
        visit = change("visited","q")-change("common","q")
        return [m]+[number(v,"d") for v in (change("visited","q"),actual,bias,move,visit)]
    t["delta"] = table("方式 自盤面Q増分 実績変化 誤差変化 初手選択差の変化 盤面差の変化",map(delta,METHODS))
    branches = lookup("branches","scope method risk horizon metric")
    t["branches"] = table("方式 集合 予測差 割引実績差 絶対誤差 順位逆転率",
        ([m,scope]+[number(branches[scope,m,"all","500",k]["mean"],fmt) for k,fmt in
        [("q","n"),("realized_q","n"),("absolute_error","n"),("reversal","p")]]
        for scope in ("own","common") for m in METHODS))
    training = lookup("training-summary","method metric")
    t["speed"] = table("方式 学習秒/ラン 学習固定/秒 ピークMiB P0推論秒/L50件 P0推論固定/秒",
        ([m]+[number(training[m,k]["mean"]) for k in ("elapsed","rate","peak_MiB")]+
         metrics(m,[("policy_s","n"),("policy_pps","n")]) for m in METHODS))
    t["runtime"] = table("項目 値",([r["item"],number(r["value"])] for r in read("runtime")))
    return t


def check_report():
    lines = REPORT.read_text(encoding="utf8").splitlines()
    actual = ["\n".join(g) for flag,g in groupby(lines,key=lambda x:x.startswith("|")) if flag]
    expected = render()
    if sorted(actual)!=sorted(expected.values()):
        raise ValueError("CSV mismatch: "+str([k for k,v in expected.items() if v not in actual]))
    return len(actual)


if __name__=="__main__":
    if "--export" in sys.argv:
        write_csv(DEST/"runtime.csv",(dict(item=k,value=v) for k,v in operations(OUT)))
        print(json.dumps(render(),ensure_ascii=False))
    else:
        print(check_report())

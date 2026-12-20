"""Deterministic public tables and verification of this run's archived values."""
import json
import sys
from itertools import groupby

from .phase512 import METHODS,OUT,ROOT,load
from .phase510_report import operations,number,table
from .phase5_catalog import csv_rows
from .experiment import write_csv

DEST = OUT/"analysis"
REPORT = ROOT/"docs/phase512-report.md"
PAIRS = ("BA","CA","DA","DB","DC","CB")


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
    t["roots"] = table("ルート A B C D B−A C−A D−A D−B D−C C−B",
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
    t["targets"] = table("方式 終点万 年齢千固定 教師平均 教師SD 教師p10 教師p90 TD絶対誤差 Replay-Q 勾配ノルム 損失",
        ([m,str(p),number(float(diag[m,str(p*10000),"age_mean"]["mean"])/1000)]+
        [d(m,p,k) for k in ("target_mean","target_sd","target_p10","target_p90","td_mae","replay_q_mean",
         "gradient","loss")] for p in (10,50,100) for m in METHODS))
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
    branches = lookup("branches","scope method risk horizon metric")
    t["branches"] = table("方式 集合 予測差 割引実績差 絶対誤差 順位逆転率",
        ([m,scope]+[number(branches[scope,m,"all","500",k]["mean"],fmt) for k,fmt in
        [("q","n"),("realized_q","n"),("absolute_error","n"),("reversal","p")]]
        for scope in ("own","common") for m in METHODS))
    training = lookup("training-summary","method metric")
    t["speed"] = table("方式 学習秒/ラン 学習固定/秒 ピークMiB P0推論秒/L50件 P0推論固定/秒",
        ([m]+[number(training[m,k]["mean"]) for k in ("elapsed","rate","peak_MiB")]+
         metrics(m,[("policy_s","n"),("policy_pps","n")]) for m in METHODS))
    t["effects"] = table("効果 指標 平均 中央値 標本SD 最小 最大 正の差",
        ([r["effect"],r["metric"]]+[number(r[k],"n" if k=="sd" else "d")
          for k in ("mean","median","sd","minimum","maximum")]+[r["positive"]]
         for r in read("effect-summary") if r["role"]=="million" and r["split"]=="L"
         and r["policy"]=="P0" and r["metric"] in ("pieces","score_per_100","lines")))
    t["reach"] = table("方式 "+" ".join(str(n) for n in range(1000,10001,1000)),
        ([m]+metrics(m,[(f"reach_{n}","p") for n in range(1000,10001,1000)]) for m in METHODS))
    t["p4"] = table("方式 P4実得点 P4得点/100固定 P4複数行率 P4見送り率 得点効率差 改善数",
        ([m]+metrics(m,[("score","n"),("score_per_100","n"),("multi","p"),("skip_rate","p")],"P4")+
        [number(paired[m,"P0","million","L","P4","score_per_100"][k],fmt)
        for k,fmt in [("mean","d"),("improved_up","i")]] for m in METHODS))
    t["growth"] = table("方式 10万 20万 30万 40万 50万 60万 70万 80万 90万 100万",
        ([m]+[number(val[m,str(p*100000),"pieces"]["mean"]) for p in range(1,11)] for m in METHODS))
    t["board"] = table("方式 1行 2行 3行 4行 最大高 中央高 空洞 凹凸 行/100固定 P4固定差 改善数",
        ([m]+metrics(m,[(f"share_{n}","p") for n in range(1,5)]+
        [(k,"n") for k in ("height","center_peak","holes","bumpiness","lines_per_100")])+
        [number(paired[m,"P0","million","L","P4","pieces"][k],fmt)
        for k,fmt in [("mean","d"),("improved_up","i")]] for m in METHODS))
    rank = lookup("rank-summary","pair metric")
    t["rank"] = table("組 Spearman 首位一致",
        ([pair,f'{float(rank[pair,"rho"]["mean"]):.4f}',number(rank[pair,"top"]["mean"],"p")]
        for pair in ("AB","AC","AD","BC","BD","CD")))
    reps = lookup("representation-summary","method metric")
    t["representation"] = table("方式 パラメータ数 占有反転 占有遮蔽 ID置換",
        ([m,number(reps[m,"parameters"]["mean"],"i")]+
        [f'{float(reps[m,k]["mean"]):.5f}' for k in ("flip","mask","id_shift")] for m in METHODS))
    acts = lookup("activations-summary","method layer kind metric")
    t["activation"] = table("方式 層 平均 p90 ゼロ率 全100例ゼロ率",
        ([m,l]+[number(acts[m,l,kind,k]["mean"],f) for k,f in
         (("mean","n"),("p90","n"),("zero","p"),("silent","p"))]
         for m,l,kind,metric in acts if kind=="ReLU" and metric=="zero"))
    timings = lookup("timing-summary","method metric")
    t["cost"] = table("方式 代表候補/固定 行動秒 更新秒 生成秒",
        ([m]+[number(timings[m,k]["mean"]) for k in ("candidates","acting_wall_s","update_s","generation_s")]
        for m in METHODS))
    t["pilot"] = table("構成 方式 装置 収集 chunk NHWC Graph 固定/秒 候補/固定 行動ms 更新ms VRAM_MiB",
        ([r["profile"],r["method"],r["device"],r["parallel"],r["chunk"],r["layout"],r["graph"]]+
        [number(r["rate"]),number(r["candidates"]),number(1000*float(r["acting_wall_s"])),
         number(1000*float(r["update_s"])),number(float(r["vram"])/2**20)] for r in read("pilot")))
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
        plan = load(OUT/"estimate.json")
        write_csv(DEST/"pilot.csv",({k:v for k,v in r.items() if k!="peak"} for r in plan["trials"]))
        metrics = [(k,v) for k,v in operations(OUT) if "固定/秒" not in k]
        metrics.extend([(k,plan[k]) for k in ("profile","estimated_GiB","ram_GiB","vram_GiB")])
        write_csv(DEST/"runtime.csv",(dict(item=k,value=v) for k,v in metrics))
        print(json.dumps(render(),ensure_ascii=False))
    else:
        print(check_report())

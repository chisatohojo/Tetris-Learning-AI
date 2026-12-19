"""Render published tables directly from the final study ledgers."""
import json
from itertools import groupby
from statistics import mean

from .phase510 import OUT, ROOT, GIB, load
from .phase59_report import number, table
from .phase5_catalog import csv_rows
from .experiment import write_csv
from .evolution_monitor import directory_bytes

REPORT = ROOT/"docs/phase510-report.md"
DEST = OUT/"analysis"
METHODS = "ABCDE"


def read(name):
    return csv_rows(DEST/f"{name}.csv")


def operations(output=OUT):
    status = load(output/"complete.json")
    pilot = load(output/"estimate.json")
    yield "事前予測（分、計測後）",pilot["seconds"]/60
    yield "監督開始から完了（分）",(status["ended"]-status["started"])/60
    for k,bar in status["bars"].items():
        if bar["count"]!=bar["total"] or not bar["complete"]:
            raise ValueError("Incomplete stage")
        yield k+"（分）",bar["elapsed"]/60
    for trial in pilot["trials"]:
        mode = "並列" if trial["parallel"] else "直列"
        yield trial["method"]+" "+trial["device"]+mode+"（固定/秒）",trial["rate"]
    with (output/"scheduler.jsonl").open(encoding="utf8") as f:
        data = [r for r in map(json.loads,f) if r["event"]=="memory"]
    for k in ("ram","commit","vram"):
        yield k+"最小空き（GiB）",min(r[k] for r in data)/GIB
    yield "保存量（GiB）",directory_bytes(output)/GIB
    yield "再生照合（件）",len(csv_rows(output/"analysis/replays/index.csv"))


def render():
    result = {}
    data = {(r["method"],r["role"],r["split"],r["policy"],r["metric"]):r for r in read("summary")}
    paired = {(r["method"],r["base"],r["metric"]):r for r in read("paired-summary")
              if r["role"]=="million" and r["split"]=="L" and r["policy"]==("P4" if r["base"]=="P0" else "P0")}
    ref = {(r["policy"],r["metric"]):r for r in read("reference-5m") if r["split"]=="L"}
    for p in ("P0","P4"):
        ref[p,"multi"] = dict(mean=1-float(ref[p,"share_1"]["mean"]))

    def summary(m,p,k,role="million",split="L"):
        return ref[p,k] if m=="A5" else data[m,role,split,p,k]

    def row(m,p,fields,role="million",split="L"):
        return [number(summary(m,p,k,role,split)["mean"],f) for k,f in fields]

    result["primary"] = table("方式 平均固定 中央値 標本SD 最小 最大 対A固定差 増加ルート 行数 得点 得点/100固定 複数行率",
        ([m]+[number(summary(m,"P0","pieces")[k]) for k in ("mean","median","sd","minimum","maximum")]+
         (["—","—"] if m in ("A","A5") else [number(paired[m,"A","pieces"]["mean"],"d"),
          paired[m,"A","pieces"]["improved_up"]])+row(m,"P0",[("lines","n"),("score","n"),
          ("score_per_100","n"),("multi","p")]) for m in (*METHODS,"A5")))
    result["selection"] = table("方式 P0最終S P0消去選択S P0消去選択L P0生存選択S P0生存選択L P4消去選択L P4生存選択L",
        ([m]+[number(summary(m,p,"pieces",role,split)["mean"])
              for p,role,split in [("P0","million","S"),("P0","clearance","S"),("P0","clearance","L"),
                                   ("P0","survival","S"),("P0","survival","L"),("P4","clearance","L"),
                                   ("P4","survival","L")]] for m in METHODS))
    result["p4"] = table("方式 P0見送り率 P4固定 P4−P0 増加ルート P4介入率 P4差p10 P4差中央値 P4差p90 P4得点/100固定",
        ([m]+row(m,"P0",[("skip_rate","p")])+row(m,"P4",[("pieces","n")])+
         [number(paired[m,"P0","pieces"]["mean"],"d"),paired[m,"P0","pieces"]["improved_up"]]+
         row(m,"P4",[("intervention_rate","p"),("gap_p10","n"),("gap_p50","n"),("gap_p90","n"),
                     ("score_per_100","n")]) for m in METHODS))
    result["risk"] = table("方式 1000到達 3000到達 5000到達 10000到達 打ち切り 危険進入/千固定 復旧率 中央高 最大高 空洞",
        ([m]+row(m,"P0",[(f"reach_{k}","p") for k in (1000,3000,5000,10000)]+[("capped","p"),
            ("entries_per_1000","n"),("recovery","p"),("center_peak","n"),("height","n"),("holes","n")])
            for m in METHODS))
    branch = {(r["scope"],r["method"],r["risk"],int(r["horizon"]),r["metric"]):r for r in read("branches")}
    def value(scope,m,k,h=500,risk="all",fmt="n"):
        r = branch.get((scope,m,risk,h,k))
        return number(r["mean"] if r else None,fmt)
    result["branches"] = table("集合 方式 予測差 割引実績差 差の絶対誤差 逆転率 危険時絶対誤差 通常時絶対誤差 危険ルート数",
        ([scope,m]+[value(scope,m,k) for k in ("q","realized_q","absolute_error")]+
         [value(scope,m,"reversal",fmt="p")]+[value(scope,m,"absolute_error",risk=r) for r in ("1","0")]+
         [branch.get((scope,m,"1",500,"error"),{}).get("n","0")] for scope in ("own","common") for m in METHODS))
    result["horizons"] = table("方式 5固定 10固定 20固定 50固定 100固定 500固定 100到達差 500到達差",
        ([m]+[value("own",m,"score",h,fmt="d") for h in (5,10,20,50,100,500)]+
         [value("own",m,"reach",h,fmt="p") for h in (100,500)] for m in METHODS))
    training = {(r["method"],r["metric"]):r for r in read("training-summary")}
    result["training"] = table("方式 学習秒/ラン 固定/秒 学習ピークMiB P0推論固定/秒 開始時件数 予算末尾関連件数 最後10万TD絶対誤差",
        ([m]+[number(training[m,k]["mean"]) for k in ("elapsed","rate","peak_MiB")]+
         row(m,"P0",[("policy_pps","n")])+[number(training[m,k]["mean"]) for k in ("ready","budget_ends")]+
         [number(mean(float(r["mae"]) for r in read("td") if r["method"]==m and r["point"]=="1000000"))]
         for m in METHODS))
    result["runtime"] = table("項目 測定値",([r["item"],number(r["value"])] for r in read("runtime")))
    by_root = {(r["method"],r["root"]):float(r["pieces"]) for r in read("roots")
               if r["policy"]=="P0" and r["role"]=="million" and r["split"]=="L"}
    result["roots"] = table("学習ルート A固定 B−A C−A D−A E−A",
        ([s,number(v)]+[number(by_root[m,s]-v,"d") for m in "BCDE"]
         for (method,s),v in by_root.items() if method=="A"))
    validation = read("validation")
    def snapshot(m,n,k):
        return number(mean(float(r[k]) for r in validation if r["method"]==m and int(r["placements"])==n))
    result["growth"] = table("方式 50万固定時の生存 80万固定時の生存 100万固定時の生存 50万Q 80万Q 100万Q",
        ([m]+[snapshot(m,n,k) for k in ("pieces","q") for n in (500000,800000,1000000)] for m in METHODS))
    result["multi"] = table("方式 1行 2行 3行 4行",
        ([m]+row(m,"P0",[(f"share_{n}","p") for n in range(1,5)]) for m in METHODS))
    return result


def check_report():
    lines = REPORT.read_text(encoding="utf8").splitlines()
    actual = ["\n".join(g) for is_table,g in groupby(lines,key=lambda x:x.startswith("|")) if is_table]
    expected = render()
    if sorted(actual)!=sorted(expected.values()):
        raise ValueError("CSV mismatch: "+str([k for k,v in expected.items() if v not in actual]))
    return len(actual)


if __name__=="__main__":
    import sys
    if "--export" in sys.argv:
        write_csv(DEST/"runtime.csv",(dict(item=k,value=v) for k,v in operations()))
        print(json.dumps(render(),ensure_ascii=False))
    else:
        print(check_report())

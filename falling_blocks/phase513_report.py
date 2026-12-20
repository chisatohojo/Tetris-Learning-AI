"""Generate the study's Markdown tables from compact CSVs, and check exact publication."""
from itertools import groupby
import json
import sys

from .phase513 import ROOT,OUT,GIB,load
from .phase5_catalog import csv_rows
from .phase59_report import number,table
from .experiment import write_csv
from .evolution_monitor import directory_bytes

DEST = OUT/"analysis"
REPORT = ROOT/"docs/phase513-report.md"
METHODS = "BDH"


def read(name):
    return csv_rows(DEST/f"{name}.csv")


def operations():
    plan = load(OUT/"estimate.json")
    state = load(OUT/"complete.json")
    done = load(DEST/"done.json")
    yield "計測後の完走想定（分）",plan["seconds"]/60
    yield "監督時間（分）",(state["ended"]-state["started"])/60
    for stage,r in state["bars"].items():
        if not r["complete"] or r["total"]!=r["count"]:
            raise ValueError("Incomplete stage")
        yield stage+"（分）",r["elapsed"]/60
    yield "実測固定/秒（耐久工程）",done["locks"]/state["bars"]["games"]["elapsed"]
    with (OUT/"scheduler.jsonl").open() as f:
        readings = [r for r in map(json.loads,f) if r["event"]=="memory"]
    for name in ("ram","vram","commit"):
        yield name+"最小空きGiB",min(r[name] for r in readings)/GIB
    for k in ("locks","prefix","restored","clips","forks"):
        yield k,done[k]
    yield "容量見積GiB",plan["estimated_GiB"]
    yield "容量実績GiB",directory_bytes(OUT)/GIB


def export():
    write_csv(DEST/"runtime.csv",(dict(name=k,value=v) for k,v in operations()))
    write_csv(DEST/"pilots.csv",load(OUT/"estimate.json")["trials"])
    checks = load(OUT/"path.json")["checks"]
    write_csv(DEST/"inference.csv",(dict(method=r["method"],device=r["device"],width=r.get("width",1),
             seconds=r.get("seconds",r.get("single")),ranks=r.get("ranks",0),actions=r.get("actions",0),
             error=r.get("max_error",0),fast=r.get("fast"),original=r.get("slow"),logging=r.get("logging"))
             for r in checks))


def values(r,fields):
    return [number(r[k.strip("%")],"p" if k.startswith("%") else "n") for k in fields.split()]


def render():
    tables = {}
    summary = {(r["method"],r["metric"]):r for r in read("summary")}
    def stats(m,fields):
        return values({k:v["mean"] for (a,k),v in summary.items() if a==m},fields)
    tables["main"] = table("方式 平均固定 中央値 標本SD 最小 最大 自然終了 打切り",
        ([m]+values(summary[m,"pieces"],"mean median sd minimum maximum")+stats(m,"%top_out %capped")
         for m in METHODS))
    tables["score"] = table("方式 平均行 平均実得点 点/100固定 行/100固定 見送り HOLD",
        ([m]+stats(m,"lines score points100 lines100 %skip %hold") for m in METHODS))
    tables["reach"] = table("方式 1000 5000 1万 2万 3万 5万 7.5万 10万",
        ([m]+stats(m," ".join(f"%reach{t}" for t in (1000,5000,10000,20000,30000,50000,75000,100000)))
         for m in METHODS))
    tables["roots"] = table("方式 学習ルート 平均固定 得点効率 2行率 3行率 4行率 空洞 進入/千固定",
        ([r["method"],r["unit"]]+values(r,"pieces points100 %share2 %share3 %share4 holes per_1000")
         for r in read("units") if r["kind"]=="training"))
    env = {(r["seed"],r["method"]):r for r in read("environments")}
    tables["env"] = table("環境 B固定 D固定 H固定 B点効率 D点効率 H点効率",
        ([str(s)]+[number(env[str(s),m][k]) for k in ("pieces","points100") for m in METHODS]
        for s in range(20000,20005)))
    tables["sections"] = table("方式 区間万 件数 完走 ルート 点/100 行/100 2行率 見送り 最大高 空洞 左右差",
        ([r["method"],r["section"],r["games"],r["complete"],r["roots"] or "—"]+
         values(r,"points100 lines100 %share2 %skip height holes %asymmetry")
         for r in sorted(read("intervals"),key=lambda r:(r["method"],int(r["section"])))))
    if (DEST/"completers.csv").exists():
        change = {(r["method"],r["metric"]):r for r in read("change-summary")}
        tables["changes"] = table("方式 完走ゲーム数 統計単位数 点効率差 行効率差 高さ差 空洞差",
            ([m,str(sum(r["method"]==m for r in read("completers"))),change[m,"points100"]["n"]]+
             [number(change[m,k]["mean"],"d") for k in ("points100","lines100","height","holes")]
             for m in METHODS if (m,"points100") in change))
    tables["mix"] = table("方式 同時行数 平均件数 イベント構成 消去行寄与",
        ([m,str(n)]+stats(m,f"count{n} %share{n} %contribution{n}") for m in METHODS for n in range(1,5)))
    tables["conditions"] = table("方式 対象 事例/千固定 I比率 HOLD 直前最大高 中央高 空洞 井戸",
        ([r["method"],r["kind"]]+values(r,"events_per_1000 %I %hold height center_peak holes well")
         for r in read("events") if r["kind"]!="tail"))
    tables["risk"] = table("方式 進入経験 初回固定 進入/千固定 滞在固定 復旧率 失敗率 復旧所要 最大無消去 最大空洞 最大高",
        ([m]+stats(m,"%exposed first_risk per_1000 residence %recovery %failure delay longest_dry max_holes max_height")
         for m in METHODS))
    tables["terrain"] = table("方式 高さ 中央高 空洞 凹凸 井戸 占有率 左右差",
        ([m]+stats(m,"height center_peak holes bumpiness well %occupancy %asymmetry") for m in METHODS))
    tables["windows"] = table("方式 結末 直前固定 件数 高さ 中央高 閉塞率 空洞 空洞増減 見送り HOLD 候補数 選択値 次点差",
        ([r["method"],r["outcome"],r["window"],r["games"]]+
         values(r,"height center_peak %blocked holes hole_gain %skip %hold candidates value gap")
         for r in read("windows") if r["outcome"]=="end" or r["window"]=="100"))
    tables["forks"] = table("方式 結末 件数 見送り 選択値差 元固定 代替固定 元得点 代替得点 代替終了率 逆転率",
        ([r["method"],r["outcome"],r["games"]]+
         values(r,"%skip value_gap steps alt_steps score alt_score %alt_end %reversal") for r in read("fork-summary")))
    tables["terminal"] = table("ルート 環境 固定 初危険 末尾ピース 最終候補 非終端 HOLD非終端 空洞 中央高 最大穴増 連続閉塞",
        ([r[k] for k in "root seed pieces first piece legal nonterminal hold_nonterminal holes center spike blocked".split()]
         for r in read("terminal")))
    tables["cases"] = table("ルート 環境 分岐手 元ID 代替ID 予測差 実績差 元固定 代替固定 元得点 代替得点",
        ([r[k] for k in "root seed step chosen alternative".split()]+values(r,"value_gap realized_gap")+
          [r[k] for k in "steps alt_steps score alt_score".split()] for r in read("forks") if r["outcome"]=="end"))
    tables["escapes"] = table("ルート 環境 代替ID HOLD 元Q 代替Q 代替固定 得点 割引実績",
        ([r[k] for k in "root seed alternative hold".split()]+values(r,"q alt_q steps score realized")
         for r in read("escapes")))
    tables["pilots"] = table("CPU並列 実測固定/秒 再生固定/秒 共通計測秒",
        ([r["width"]]+values(r,"rate replay overlap") for r in read("pilots")))
    tables["inference"] = table("方式 装置 結合数 推論ms 順位差件数 行動差件数 最大絶対差 元生成ms 新生成ms 記録ms",
        ([r["method"],r["device"],r["width"],number(float(r["seconds"])*1000),r["ranks"],r["actions"],
         f'{float(r["error"]):.6f}']+[number(float(r[k])*1000) if r[k] else "—"
             for k in ("original","fast","logging")] for r in read("inference")))
    tables["runtime"] = table("項目 値",([r["name"],number(r["value"])] for r in read("runtime")))
    return tables


def check():
    lines = REPORT.read_text(encoding="utf8").splitlines()
    actual = ["\n".join(g) for flag,g in groupby(lines,key=lambda x:x.startswith("|")) if flag]
    expected = render()
    if sorted(actual)!=sorted(expected.values()):
        raise ValueError("CSV mismatch: "+str([k for k,v in expected.items() if v not in actual]))
    return len(actual)


if __name__=="__main__":
    if "--export" in sys.argv:
        export()
        print(json.dumps(render(),ensure_ascii=False))
    else:
        print(check())

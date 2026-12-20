"""Generate the study's Markdown tables from compact CSVs, and check exact publication."""
from itertools import groupby
import json
from math import isclose
from statistics import mean
import sys

from .phase514 import ROOT,OUT,GIB,load,directory,roster
from .phase5_catalog import csv_rows
from .phase59_report import number,table
from .experiment import write_csv
from .evolution_monitor import directory_bytes

DEST = OUT/"analysis"
REPORT = ROOT/"docs/phase514-report.md"
METHODS = "BDH"


def read(name):
    return csv_rows(DEST/f"{name}.csv")


def operations():
    state = load(OUT/"complete.json")
    done = load(DEST/"done.json")
    yield "監督時間（分）",(state["ended"]-state["started"])/60
    for stage,r in state["bars"].items():
        if not r["complete"] or r["total"]!=r["count"]:
            raise ValueError("Incomplete stage")
        yield stage+"（分）",r["elapsed"]/60
    extra = done["locks"]-done["prefix"]
    if extra!=state["bars"]["games"]["actual"] or extra>44100000:
        raise ValueError("Additional locks mismatch")
    yield "追加固定",extra
    yield "追加固定/秒",extra/state["bars"]["games"]["elapsed"]
    with (OUT/"scheduler.jsonl").open() as f:
        readings = [r for r in map(json.loads,f) if r["event"]=="memory"]
    for name in ("ram","vram","commit"):
        yield name+"最小空きGiB",min(r[name] for r in readings)/GIB
    for k in ("locks","prefix","restored","clips","forks"):
        yield k,done[k]
    yield "容量実績GiB",directory_bytes(OUT)/GIB


def audit():
    from .phase514_replay import tape,frames
    games = read("games")
    jobs = [(f'{r["method"]}_{r["root"]}',int(r["seed"])) for r in games]
    if sorted(jobs)!=sorted(roster()):
        raise ValueError("Wrong panel")
    for job,r in zip(jobs,games):
        n = len(tape(job))
        verify = load(directory("verify",job)/"done.json")
        if n!=int(r["pieces"]) or n!=verify["count"] or verify["prefix"]!=min(n,100000):
            raise ValueError("Tape or prefix mismatch")
        for k,factor in [("score",lambda j:10*j*j),("lines",lambda j:j)]:
            if int(r[k])!=sum(int(r[f"count{j}"])*factor(j) for j in range(1,5)):
                raise ValueError("Clear totals")
        if not int(r["top_out"]):
            continue
        branch = load(directory("cases",job)/"comparison.json")
        before = []
        for alt in (False,True):
            path = branch["alternative" if alt else "chosen"]
            seq = list(frames(job,branch["step"],branch["horizon"],alternative=alt))
            before.append(seq[0]["before"])
            if (bytes(x["action"] for x in seq).hex()!=path["actions"]
                    or seq[-1]["top_out"]!=path["end"] or len(seq)!=path["steps"]):
                raise ValueError("Branch playback")
        if before[0]!=before[1]:
            raise ValueError("Intervention state")
    for row in read("summary"):
        if row["metric"] not in ("score","lines","points100","pieces","top_out","capped","holes"):
            continue
        sample = [float(r[row["metric"]]) for r in games if r["method"]==row["method"]]
        if not isclose(mean(sample),float(row["mean"]),abs_tol=1e-10):
            raise ValueError("Unbalanced game summary")


def export():
    from .phase514_plots import endings
    audit()
    endings(DEST,read("terminal"))
    write_csv(DEST/"runtime.csv",(dict(name=k,value=v) for k,v in operations()))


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
    tables["reach"] = table("方式 "+" ".join(f"{i}万" for i in range(10,101,10)),
        ([m]+stats(m," ".join(f"%reach{i*10000}" for i in range(10,101,10))) for m in METHODS))
    tables["roots"] = table("方式 学習ルート 平均固定 得点効率 2行率 3行率 4行率 空洞 進入/千固定",
        ([r["method"],r["unit"]]+values(r,"pieces points100 %share2 %share3 %share4 holes per_1000")
         for r in read("units") if r["kind"]=="training"))
    tables["focus"] = table("区間 件数 点/100 2行率 3行率 4行率 空洞 高さ HOLD",
        ([r["section"],r["games"]]+values(r,"points100 %share2 %share3 %share4 holes height %hold")
         for r in read("seed-intervals") if r["method"]=="D" and r["root"]=="454643389"))
    tables["four"] = table("方式 ルート 4行消去最多列 同列比率 直前井戸 直前空洞 HOLD",
        ([r["method"],r["root"],str(j+1),number(r[f"left_edge{j}"],"p")]+
         values(r,"pre_well pre_holes %hold")
         for r in read("seed-clears") if r["kind"]=="4" and r["method"]!="H"
         for j in [max(range(10),key=lambda i:float(r[f"left_edge{i}"]))]))
    tables["style"] = table("方式 単位 I保持 Iを格納 Iを取出 連続消去 消去間隔 空列最多 空列率 偏り",
        ([r["method"],r["unit"]]+values(r,"%i_held %i_stored %i_retrieved %consecutive interval")+
         [str(j+1),number(r[f"empty{j}"],"p"),number(r["asymmetry"],"p")]
         for r in read("units") if r["kind"]=="training"
         for j in [max(range(10),key=lambda i:float(r[f"empty{i}"]))]))
    tables["sections"] = table("方式 区間 件数 完走 ルート 点/100 行/100 2行率 見送り 最大高 空洞 左右差",
        ([r["method"],r["section"],r["games"],r["complete"],r["roots"] or "—"]+
         values(r,"points100 lines100 %share2 %skip height holes %asymmetry")
         for r in sorted(read("intervals"),key=lambda r:(r["method"],int(r["section"])))))
    if (DEST/"completers.csv").exists():
        change = {(r["method"],r["metric"]):r for r in read("change-summary")}
        tables["changes"] = table("方式 完走ゲーム数 統計単位数 点効率差 行効率差 高さ差 空洞差",
            ([m,str(sum(r["method"]==m for r in read("completers"))),change[m,"points100"]["n"]]+
             [number(change[m,k]["mean"],"d") for k in ("points100","lines100","height","holes")]
             for m in METHODS if (m,"points100") in change))
    tables["mix"] = table("方式 同時行数 平均件数 イベント構成 消去行寄与 得点寄与",
        ([m,str(n)]+stats(m,f"count{n} %share{n} %contribution{n} %points_share{n}") for m in METHODS for n in range(1,5)))
    tables["conditions"] = table("方式 行数 観測ゲーム I比率 HOLD 直前高 直後高 直前空洞 直後空洞 直前井戸",
        ([r["method"],r["kind"],str(sum(g["method"]==r["method"] and g["kind"]==r["kind"]
         and int(g["pieces"])>0 for g in read("clears")))]+
         values(r,"%I %hold pre_height post_height pre_holes post_holes pre_well")
         for r in read("clear-context")))
    tables["risk"] = table("方式 進入経験 初回固定 進入/千固定 滞在固定 復旧率 失敗率 復旧所要 最大無消去 最大空洞 最大高",
        ([m]+stats(m,"%exposed first_risk per_1000 residence %recovery %failure delay longest_dry max_holes max_height")
         for m in METHODS))
    tables["terrain"] = table("方式 高さ 中央高 空洞 凹凸 井戸 占有率 左右差",
        ([m]+stats(m,"height center_peak holes bumpiness well %occupancy %asymmetry") for m in METHODS))
    tables["peaks"] = table("方式 ルート 環境 固定 高さ 中央高 空洞 危険度 追跡 復旧まで",
        ([m,r["root"],r["seed"],r["step"]]+values(r,"height center_peak holes risk followed delay")
         for m in METHODS for r in [min((v for v in read("peaks") if v["method"]==m),
          key=lambda v:(-float(v["risk"]),int(v["root"]),int(v["seed"])))]))
    tables["windows"] = table("方式 直前固定 件数 高さ 中央高 閉塞率 空洞 空洞増分 見送り HOLD 候補数 選択値 次点差",
        ([r["method"],r["window"],r["games"]]+
         values(r,"height center_peak %blocked holes hole_gain %skip %hold candidates value gap")
         for r in read("windows")))
    tables["terminal"] = table("方式 ルート 環境 固定 初危険 末尾ピース 全合法 非終端 代表 非終端代表 空洞 中央高 最大穴増 連続閉塞",
        ([r[k] or "—" for k in "method root seed pieces first piece legal survives representatives safe_reps holes center spike blocked".split()]
         for r in read("terminal")))
    tables["cases"] = table("方式 ルート 環境 分岐手 元ID 代替ID 予測差 実績差 元固定 代替固定 元得点 代替得点 代替終了",
        ([r[k] for k in "method root seed step chosen alternative".split()]+values(r,"predicted realized")+
          [r[k] for k in "steps alt_steps score alt_score alt_end".split()] for r in read("branches") if r["step"]))
    tables["runtime"] = table("項目 値",([r["name"],number(r["value"])] for r in read("runtime")))
    return tables


def check():
    audit()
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

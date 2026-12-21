"""Recompute panel rates and paired summaries, and compare all Markdown tables."""
import json
import sys
from itertools import groupby
from math import isclose
from statistics import mean

from .evolution_monitor import directory_bytes
from .experiment import write_csv
from .phase5_catalog import csv_rows
from .phase59_report import table
from .phase514_report import values
from .phase517 import OUT,ROOT,KEYS,LINE_TOTALS,GIB,load,M,check as check_run
from .phase517_analysis import rates,contrast,paired,describe
from .phase57_analysis import groups

DEST = OUT/"analysis"
REPORT = ROOT/"docs/phase517-report.md"


def read(name):
    return csv_rows(DEST/f"{name}.csv")


def compare(rows,name):
    for row,stored in zip(rows,read(name),strict=True):
        if row.keys()!=stored.keys():
            raise ValueError(name)
        for k,v in row.items():
            if str(v if v is not None else "")==stored[k]:
                continue
            if not isclose(float(v),float(stored[k]),rel_tol=1e-10,abs_tol=1e-10):
                raise ValueError((name,k,v,stored[k]))


def audit():
    state = load(OUT/"complete.json")
    if state["stage"]!="done" or any(not b["complete"] for b in state["bars"].values()):
        raise ValueError("Incomplete panel")
    selected = load(OUT/"selection.json")
    games = read("games")
    for row in games:
        for k in row.keys()-{"method","split","reward"}:
            row[k] = float(row[k]) if "." in row[k] or "e" in row[k] else int(row[k])
        if (row["score"]!=sum(row[f"clear{i}"]*10*i*i for i in range(1,5))
                or row["lines"]!=sum(row[f"clear{i}"]*i for i in range(1,5))
                or row["points100"]!=row["score"]*100/row["pieces"]):
            raise ValueError("Game points do not match clear counts")
    panels = groups(games,("method","root","point","reward","split"))
    for key,g in panels.items():
        if sorted(r["seed"] for r in g)!=list(range(20000,20200 if key[-1]=="S" else 20050)):
            raise ValueError("Wrong eval seed")
    roots = []
    for m,s in KEYS:
        check_run((m,s))
        for split in ("S","L"):
            for role in ("final","selected","common"):
                p = selected[f"{m}-{s}"]["point"] if role=="selected" else M
                reward = "A" if role=="common" else m
                metrics = rates(panels[m,s,p,reward,split])
                roots.append(dict(method=m,root=s,role=role,split=split,**metrics))
    index = {(r["method"],str(r["root"]),r["role"],r["split"]):r for r in roots}
    order = [(r["method"],r["root"],r["role"],r["split"]) for r in read("roots")]
    if set(order)!=set(index) or len(order)!=90:
        raise ValueError("Missing root")
    roots = [index[k] for k in order]
    compare(roots,"roots")
    compare(describe(roots),"summary")
    diffs = list(contrast(roots))
    compare(diffs,"deltas")
    compare(paired(diffs),"paired")
    for r in read("../verify/audit"):
        if sum(int(r[f"clear{i}"])*(LINE_TOTALS[r["method"]][i]-1) for i in range(1,5))+M!=int(r["total"]):
            raise ValueError("Audit total")
    samples = read("../verify/saturation")
    if len(samples)!=10 or len(read("../verify/weights"))!=160:
        raise ValueError("Incomplete post-hoc study")
    if any(int(r["weights"])!=16 or int(r["saturated"])!=int(r["changed"])
           or int(r["validation"])!=1600 or int(r["derivative_changes"]) or
           int(r["formal"])!=200 or int(r["common"])!=200 for r in samples):
        raise ValueError("Revisit the published identity finding")


def runtime():
    state = load(OUT/"complete.json")
    yield "監督経過時間（h）",(state["ended"]-state["started"])/3600
    for key,b in state["bars"].items():
        yield key+"（分）",b["elapsed"]/60
    with (OUT/"scheduler.jsonl").open() as f:
        room = [r for r in map(json.loads,f) if r["event"]=="memory"]
    yield "集計待機サンプル数",sum(r["stage"]=="analysis" and r["active"]==0 for r in room)
    for k in ("ram","vram","commit"):
        yield "最小空き"+k+"（GiB）",min(r[k] for r in room)/GIB
    yield "保存容量（GiB）",directory_bytes(OUT)/GIB
    yield "照合リプレイ",load(OUT/"verify/done.json")["verified"]


def export():
    audit()
    write_csv(DEST/"runtime.csv",(dict(name=k,value=v) for k,v in runtime()))
    rows = []
    errors = read("../verify/saturation")
    for m in "BC":
        g = [r for r in errors if r["method"]==m]
        row = {k:sum(int(r[k]) for r in g) for k in
               ("weights","validation","score_changes","reward_changes","formal","common","samples",
                "changed","saturated","derivative_changes","loss","gradient_norm","mean_value")}
        rows.append(dict(method=m,minimum=min(float(r["min_original"]) for r in g),**row))
    write_csv(DEST/"evidence.csv",rows)
    choices = read("training")
    diagnostics = read("../verify/audit")
    overview = []
    for m in "ABC":
        g = [r for r in diagnostics if r["method"]==m]
        overview.append(dict(method=m,mean_seconds=mean(float(r["elapsed"]) for r in g),
            total_score=sum(int(r["score"]) for r in g),total_return=sum(int(r["total"]) for r in g),
            maximum=max(int(r["max_reward"]) for r in g),
            passed=sum(r["method"]==m and r["eligible"]=="True" for r in choices)))
    write_csv(DEST/"overview.csv",overview)


def render():
    tables = {}
    def show(key,file,ids,title,fields,keep=lambda r:True):
        tables[key] = table(title,([r[k] or "—" for k in ids.split()]+values(r,fields)
                                   for r in read(file) if keep(r)))
    show("rewards","rewards","method lines0 lines1 lines2 lines3 lines4","条件 0行 1行 2行 3行 4行","")
    show("overview","overview","method total_score total_return maximum passed","条件 実得点計 学習報酬計 最大報酬 選択適格 平均学習秒","mean_seconds")
    show("scores","summary","method role split","条件 モデル 評価 平均 中央値 標本SD 最小 最大",
         "mean median sd minimum maximum",lambda r:r["metric"]=="points100")
    show("pairs","paired","pair role positive tied negative","比較 モデル 改善 同 悪化 平均差 中央値 標本SD 最小 最大",
         "mean median sd minimum maximum",lambda r:r["split"]=="L" and r["metric"]=="points100")
    rows = read("summary")
    means = {(r["method"],r["role"],r["split"],r["metric"]):r["mean"] for r in rows}
    def metrics(key,title,fields):
        tables[key] = table("条件 評価 "+title,([m,split]+values(
            {k.strip("%"):means[m,"final",split,k.strip("%")] for k in fields.split()},fields)
            for m in "ABC" for split in ("S","L")))
    metrics("results","固定 到達率 実得点 行数 行/100 空洞 最大高 危険率",
            "pieces %reach score lines lines100 holes height %danger")
    metrics("mix","1行 2行 3行 4行 1行点 2行点 3行点 4行点",
            "%share1 %share2 %share3 %share4 %points1 %points2 %points3 %points4")
    def final(r):
        return r["role"]=="final" and r["split"]=="L"
    show("individual","roots","method root","条件 学習seed 点/100 3行率 4行率 3行機会 4行機会 2行見送り 3行見送り",
         "points100 %share3 %share4 op3 op4 %skip2 %skip3",final)
    show("strategy","roots","root","学習seed 深井戸 成功率 持続 I保持 I格納 I取出 Lで3行 空洞 発生 持続長",
         "deep1000 %deep_success deep_length %hold_i %store_i %take_i %l_share holes hole1000 hole_length",
         lambda r:final(r) and r["method"]=="A")
    show("selected","roots","root","学習seed 点/100 到達率 固定 3行率 4行率 空洞 危険率",
         "points100 %reach pieces %share3 %share4 holes %danger",
         lambda r:r["method"]=="A" and r["split"]=="L" and r["role"]=="selected")
    show("evidence","evidence","method weights validation formal common reward_changes score_changes loss gradient_norm",
         "比較 一致保存点 検証一致 正式一致 補助一致 報酬変化 累計点変化 損失差 勾配ノルム差","")
    show("errors","evidence","method samples changed saturated derivative_changes",
         "比較 標本 差あり 既に飽和 微分変化 変更例の元の最小TD誤差","minimum")
    show("clips","../verify/examples","label method root point seed locks score","事例 条件 学習seed 保存点 環境 固定 得点","",lambda r:r["label"]!="growth")
    show("time","runtime","name","項目 実測","value")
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

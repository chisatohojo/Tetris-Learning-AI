"""Recompute released metrics, validate the sealed inputs and compare all Markdown tables."""
import argparse
import json
from itertools import groupby
from statistics import mean
from tempfile import TemporaryDirectory
from pathlib import Path

from .phase59_report import table,number
from .phase6_freeze import ROOT, DATA, OUT, PLAN, manifest, load, digest
from .phase6_stats import aggregate, rows, roster, folder, write_csv, ROLES, names, old_scores
from .phase6_season import amount
from .phase6_play import jobs

REPORT = ROOT/"docs/season1-final-report.md"
SEASON = OUT/"season"
ANALYSIS = OUT/"analysis"


def audit():
    state = load(OUT/"complete.json")
    if state["stage"]!="done" or not all(b["complete"] for b in state["bars"].values()):
        raise ValueError("Incomplete study")
    if load(PLAN)!=manifest() or load(PLAN)!=load(OUT/"manifest.json"):
        raise ValueError("Protocol changed")
    for (model,lo),seeds in jobs("verify").items():
        verified = load(OUT/f"verify/{model}-{lo}/verified.json")
        for s in seeds:
            if verified[str(s)]!=digest(folder(model,s)/"actions.bin"):
                raise ValueError("Tape changed")
    records = []
    for r in rows(ANALYSIS/"games.csv"):
        for k,v in r.items():
            if k not in ("model","split"):
                r[k] = None if not v else (float(v) if "." in v or "e" in v else int(v))
        if (r["score"]!=sum(10*i*i*r[f"clear{i}"] for i in range(1,5))
            or r["lines"]!=sum(i*r[f"clear{i}"] for i in range(1,5))
            or r["points100"]!=100*r["score"]/r["pieces"]
            or r["pieces"]>(1000 if r["split"]=="S" else 10000)):
            raise ValueError("Scoring mismatch")
        records.append(r)
    with TemporaryDirectory(dir=OUT) as d:
        aggregate(Path(d),records)
        for k in ("roots","summary","paired","environment","bootstrap"):
            f = f"{k}.csv"
            if list(rows(Path(d)/f))!=list(rows(ANALYSIS/f)):
                raise ValueError("Changed aggregates "+f)
    for x in rows(SEASON/"materials.csv"):
        if x["sha256"]!=digest(DATA/x["file"]):
            raise ValueError("Missing media")
        for model,h in zip(x["models"].split(";"),x["hashes"].split(";"),strict=True):
            if model and digest(DATA/model)!=h:
                raise ValueError("Material model mismatch")


def export(tests):
    audit()
    timeline = list(rows(SEASON/"timeline.csv"))
    write_csv(SEASON/"timeline.csv",[x for x in timeline if x["phase"]!="6"]+[dict(phase="6",tests=tests)])
    from .phase6_plots import figures
    from .phase6_history import overview
    methods = list(overview())
    write_csv(SEASON/"methods.csv",methods)
    figures(SEASON,methods)
    status = load(OUT/"complete.json")
    attempts = []
    for stage in ("long","short"):
        for f in (OUT/stage).glob("*/attempts.jsonl"):
            g = list(map(json.loads,f.read_text().splitlines()))
            for i,r in enumerate(g):
                if r["from_lock"] or r["seed"] in [x["seed"] for x in g[:i]]:
                    attempts.append(dict(stage=stage,job=f.parent.name,**r))
    log = [json.loads(s) for s in (OUT/"scheduler.jsonl").read_text().splitlines()]
    failure = [x for x in log if x["event"] in ("failed","paused","checkpoint_pause_requested")]
    (SEASON/"retries.json").write_text(json.dumps(dict(events=failure,attempts=attempts),indent=2),encoding="utf8")
    memory = [x for x in log if x["event"]=="memory"]
    write_csv(SEASON/"supervision.csv",[dict(wall=status["ended"]-status["started"],retries=len(attempts),
       failures=len(failure),**{k:b["elapsed"] for k,b in status["bars"].items()},
       **{k:min(x[k] for x in memory)/2**30 for k in ("ram","vram","commit")})])
    amount(SEASON)


def fmt(r,fields):
    return [number(r[k.lstrip("%")],"p" if k.startswith("%") else "n") for k in fields.split()]


def render():
    tables = {}
    summary = list(rows(ANALYSIS/"summary.csv"))
    roots = list(rows(ANALYSIS/"roots.csv"))
    old = old_scores()
    boot = list(rows(ANALYSIS/"bootstrap.csv"))
    tables["main"] = table("評価 対象 旧平均 独立平均 中央値 標本SD 最小 最大 95%下限 95%上限",(
        [s,m,number(mean(mean(v for (name,k,_),v in old.items() if name==model and k==s) for model in names(m)))]
        +fmt(next(r for r in summary if r["split"]==s and r["role"]==m and r["metric"]=="points100"),
             "mean median sd minimum maximum")
        +fmt(next(r for r in boot if r["split"]==s and r["contrast"]==m),"low high")
        for s in ("L","S") for m in ROLES))
    tables["diff"] = table("評価 比較 差 下限 上限 環境SE 学習seed間SD 改善数",(
        [r["split"],r["contrast"]]+fmt(r,"estimate low high environment_se root_sd")+[r["improved"] or "—"]
        for r in boot if r["contrast"] not in ROLES))
    def panel(key,title,fields):
        data = []
        for s in ("L","S"):
            for m in ROLES:
                items = {r["metric"]:r["pooled_estimate"] for r in summary if r["split"]==s and r["role"]==m}
                items["natural"] = sum(int(r["deaths"]) for r in roots if r["split"]==s and r["role"]==m)
                data.append([s,m]+fmt(items,fields))
        tables[key] = table("評価 対象 "+title,data)
    panel("survival","平均固定 千到達 万到達 自然終了 実得点 行 行/100",
          "pieces %reach1000 %reach10000 natural score lines lines100")
    panel("board","最大高 中央高 空洞 危険率 HOLD 見送り","height center holes %danger %hold %skip")
    panel("mix","1行 2行 3行 4行 1行点 2行点 3行点 4行点",
          "%share1 %share2 %share3 %share4 %points1 %points2 %points3 %points4")
    main = [r for r in roots if r["role"]=="final" and r["split"]=="L"]
    selected = {r["root"]:r for r in roots if r["role"]=="selected" and r["split"]=="L"}
    tables["individual"] = table("学習seed 最終 選択 環境SD 初回 連続 2行実行 2行見送り 3行機会 3行実行 3行中L",(
         [r["root"],number(r["points100"]),number(selected[r["root"]]["points100"]),
          number(next(x["sd"] for x in rows(SEASON/"by-model.csv") if x["model"]==r["model"]))]
         +fmt(r,"first %consecutive %use2 %skip2 op3 %use3 %l_share") for r in main))
    tables["profiles"] = table("学習seed 空1 井戸1 空4 左端4 空5 井戸5 深井戸 4行機会 4行率 空洞 発生 持続",(
         [r["root"]]+fmt(r,"%empty1 formed1 %empty4 %left4 %empty5 formed5 deep1000 op4 %share4 holes hole1000 hole_length")
         for r in main))
    tables["previous"] = table("学習seed 指定列 旧空列率 新空列率 旧井戸 新井戸 旧2行実行 新2行実行 旧3行率 新3行率 旧4行率 新4行率",(
        [r["root"],r["column"]]+fmt(r,"%empty_old %empty_new well_old well_new %use_old %use_new %three_old %three_new %four_old %four_new")
        for r in rows(SEASON/"profiles.csv")))
    tables["contribution"] = table("学習seed 1行 2行 3行 4行 1行点 2行点 3行点 4行点",
        ([r["root"]]+fmt(r,"%share1 %share2 %share3 %share4 %points1 %points2 %points3 %points4") for r in main))
    tables["training"] = table("方式 新規 延長 学習固定 更新 軽量保存 ラン時間計(h)",(
        [r["method"]]+[f'{int(r[k]):,}' for k in ("starts","extensions","placements","updates","models")]
        +[number(float(r["seconds"])/3600)] for r in rows(OUT/"training-total.csv")))
    scale = next(rows(SEASON/"scale.csv"))
    labels = ("starts extensions placements updates models run_hours extra_evolution_locks paths locks replay_files "
              "replay_tapes hours phase6_GiB storage_GiB").split()
    titles = ("新規学習 継続区間 学習固定 更新 軽量保存 延べ学習時間(h) 進化境界検証等の追加計算固定 "
              "評価経路 評価固定 リプレイファイル 相異なる再生列 監督等の記録時間(h) 今回(GiB) 全成果物(GiB)").split()
    tables["scale"] = table("項目 値",([title,number(scale[k]) if "." in scale[k] else f'{int(scale[k]):,}']
        for k,title in zip(labels,titles,strict=True)))
    sup = next(rows(SEASON/"supervision.csv"))
    tables["time"] = table("項目 実測",([k,number(v)] for k,v in sup.items()))
    tables["tests"] = table("Phase 合格件数",([r["phase"],r["tests"]] for r in rows(SEASON/"timeline.csv")))
    return tables


def profile():
    from .phase516_tables import stats
    g = list(rows(ANALYSIS/"games.csv"))
    write_csv(SEASON/"by-model.csv",[dict(model=m,**stats([float(r["points100"]) for r in g
               if r["model"]==m and r["split"]=="L"])) for m in roster()])
    from .phase515 import FOCUS
    old = DATA/"phase515/analysis"
    col = {(r["root"],r["column"]):r for r in rows(old/"columns.csv")}
    ops = {r["root"]:r for r in rows(old/"opportunity.csv") if r["maximum"]=="2"}
    units = {r["root"]:r for r in rows(old/"models.csv")}
    data = []
    for r in rows(ANALYSIS/"roots.csv"):
        if r["role"]!="final" or r["split"]!="L":
            continue
        s = r["root"]
        j = str(FOCUS[int(s)]+1)
        c = col[s,j]
        data.append(dict(root=s,column=j,empty_old=c["empty_rate"],empty_new=r["empty"+j],
           well_old=c["formation1000"],well_new=r["formed"+j],use_old=ops[s]["execution"],
           use_new=r["use2"],three_old=units[s]["share3"],three_new=r["share3"],
           four_old=units[s]["share4"],four_new=r["share4"]))
    write_csv(SEASON/"profiles.csv",data)


def check():
    audit()
    lines = REPORT.read_text(encoding="utf8").splitlines()
    actual = ["\n".join(g) for flag,g in groupby(lines,key=lambda x:x.startswith("|")) if flag]
    expected = render()
    if sorted(actual)!=sorted(expected.values()):
        raise ValueError("Report mismatch "+str([k for k,v in expected.items() if v not in actual]))
    return len(actual)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export",type=int,metavar="TESTS")
    args = p.parse_args()
    if args.export:
        export(args.export)
        profile()
        print(json.dumps(render(),ensure_ascii=False))
    else:
        print(check())

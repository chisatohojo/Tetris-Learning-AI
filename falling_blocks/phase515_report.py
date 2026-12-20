"""Verify the study cohort and build every published numeric table from CSVs."""
from collections import Counter
from itertools import groupby
import json
from statistics import mean
import sys

from .evolution_monitor import directory_bytes
from .experiment import write_csv
from .phase515 import ROOT,OUT,GIB,ROOTS,FOCUS,jobs,check as check_panel,load
from .phase5_catalog import csv_rows
from .phase59_report import number,table
from .phase514_report import values

DEST = OUT/"analysis"
REPORT = ROOT/"docs/phase515-report.md"


def read(name):
    return csv_rows(DEST/f"{name}.csv")


def audit():
    check_panel()
    done = load(DEST/"done.json")
    if done["locks"]!=25000000 or done["states"]!=10000:
        raise ValueError("Incomplete panel")
    for name in ("panel","distinct/panel"):
        panel = read(name)
        counts = Counter((f"D_{r['root']}",int(r["seed"]),(int(r["step"])-1)//100000) for r in panel)
        if counts!={(m,s,i):40 for m,s in jobs() for i in range(10)}:
            raise ValueError("Unbalanced observations")
        if name.startswith("distinct") and len({r["digest"] for r in panel})!=10000:
            raise ValueError("Supplement is not unique")
    pairs = read("pairs")
    if (len(pairs)!=done["pairs"]*6 or len({r["digest"] for r in pairs})!=done["pairs"] or
            any(int(r["chosen"])==int(r["alternative"]) or float(r["q_gap"])<0 for r in pairs)):
        raise ValueError("Incomplete forks")
    for r in read("models"):
        if int(r["n"])!=5000000 or abs(sum(float(r[f"points{i}"]) for i in range(1,5))-1)>1e-9:
            raise ValueError("Score inconsistency")
    for r in read("examples"):
        doc = load(DEST/f"examples/{r['label']}.json")
        if r["digest"]!=doc["digest"] or any(c["action"]!=c["ranking"][0] for c in doc["choices"]):
            raise ValueError("Representative mismatch")


def operations():
    state = load(OUT/"complete.json")
    result = load(DEST/"done.json")
    yield "監督経過分",(state["ended"]-state["started"])/60
    for name,b in state["bars"].items():
        if not b["complete"] or b["count"]!=b["total"]:
            raise ValueError("Partial stage")
        yield name+"秒",b["elapsed"]
    with (OUT/"scheduler.jsonl").open() as f:
        logs = [v for v in map(json.loads,f) if v["event"]=="memory"]
    for key in ("ram","vram","commit"):
        yield "最小空き"+key+"（GiB）",min(r[key] for r in logs)/GIB
    for key in ("locks","states","pairs","clips"):
        yield key,result[key]
    yield "保存MiB",directory_bytes(OUT)/2**20


def export():
    audit()
    write_csv(DEST/"pilot.csv",load(OUT/"pilot.json")["trials"])
    # Exploratory subset: the actual two opposed actions are a skip and a double.
    final = [r for r in read("pairs") if r["kind"]=="B" and r["horizon"]=="500"
             and {r["chosen_lines"],r["alternative_lines"]}=={"0","2"}]
    rows = []
    for r in read("opportunity"):
        if r["maximum"]!="2":
            continue
        subset = [float(v["delta_score"]) for v in final if v["root"]==r["root"]]
        rows.append(r|dict(skip=int(r["selected0"])/int(r["opportunities"]),
                      pairs=len(subset),score_difference=mean(subset) if subset else None))
    write_csv(DEST/"double-skip.csv",rows)
    write_csv(DEST/"runtime.csv",(dict(name=k,value=v) for k,v in operations()))


def render():
    tables = {}
    models = read("models")
    def profile(name,title,fields):
        tables[name] = table("学習seed "+title,([r["root"]]+values(r,fields) for r in models))
    profile("score","点/100 上限比 空洞 2行率 3行率 4行率 3行得点寄与 4行得点寄与",
            "points100 %max_ratio holes %share2 %share3 %share4 %points3 %points4")
    profile("wells","列 空列率 井戸率 維持固定 再形成率 最深列移動 左半分 両端井戸率 中央井戸率",
            "focus %focus_empty %focus_well focus_duration %focus_reform %movement %left %edge %center")
    profile("i","即置 格納 取出待ち 縦置 横置 井戸投入 1行 2行 3行 4行",
            "%now %store_rate wait %vertical_rate %horizontal %inserted %usage1 %usage2 %usage3 %usage4")
    profile("triple","I J L 準備固定 見送り回数 次消去まで 連続消去",
            "%mix_I %mix_J %mix_L preparation skips next_clear %repeat")
    tables["opportunity"] = table("学習seed 3行機会 千固定当たり 最大数を選択 2行選択 1行選択 0行選択",
        ([r["root"],r["opportunities"]]+values(r,"per1000 %execution")+
         [r["selected2"],r["selected1"],r["selected0"]] for r in read("opportunity") if r["maximum"]=="3"))
    tables["double"] = table("学習seed 2行機会 2行実行率 1行選択 0行選択 0行率 介入組数 見送り得点差",
        ([r["root"],r["opportunities"],number(r["execution"],"p"),r["selected1"],r["selected0"],
          number(r["skip"],"p"),r["pairs"],number(r["score_difference"],"d")] for r in read("double-skip")))
    profile("four","4行可能回数 発生率 実行率 見送り 深井戸時2・3行 深井戸時4行 仮説列での4行",
            "opportunities4 %chance %execution skipped4 %deep_multi %deep_four %focus_four")
    tables["closure"] = table("学習seed 仮説列 平均深さ 最大深さ 列配置のみ 列配置と消去 他列消去 その他",
        ([r["root"],r["column"]]+values(r,"depth deepest %exit_1_0_rate %exit_1_1_rate %exit_0_1_rate %exit_0_0_rate")
         for r in read("columns") if FOCUS[int(r["root"])]==int(r["column"])-1))
    tables["context"] = table("学習seed 条件 件数 井戸率 仮説列井戸率 HOLD 複数行 空洞 高さ 10手後空洞",
        ([r["root"],r["kind"],r["n"]]+values(r,"%well %focus %store %multi holes height later_holes")
         for r in read("contexts") if int(r["n"])))
    tables["before"] = table("学習seed 固定前 高さ 空洞 最大深さ 仮説列深さ 仮説列井戸率",
        ([r["root"],r["lag"]]+values(r,f"height holes depth focus_depth %well{FOCUS[int(r['root'])]+1}")
         for r in read("trends") if r["root"]==str(ROOTS[2]) or r["lag"] in ("1","0")))
    for key in ("id","rho","top3"):
        data = {(int(r["root"]),int(r["other"])):r for r in read("matrices") if r["group"]=="all"}
        tables[key] = table("学習seed "+" ".join(map(str,ROOTS)),
              ([str(root)]+[number(data[root,o][key],"n" if key=="rho" else "p") for o in ROOTS] for root in ROOTS))
    tables["common"] = table("学習seed 対象 高さ差 空洞差 維持 解消配置 形成 見送り HOLD I使用",
        ([r["root"],r["group"]]+values(r,"max_change holes_change %well_keep %well_fill %well_new %skip %hold %uses_I")
          for r in read("common") if r["group"] in ("all","foreign","from_"+r["root"])))
    tables["strata"] = table("層 件数 726215 170902193 454643389 981238613 1742201237",
        ([str(i),g[0]["n"]]+[number(r["clear"],"p") for r in g] for i in range(6)
            for g in [[v for v in read("common") if v["group"]==f"stratum_{i}"]] if g))
    for kind in ("well","empty"):
        data = {(v["root"],v["group"]):v for v in read("hypotheses") if v["kind"]==kind}
        extra = {v["root"]:v for v in read("distinct/hypotheses") if v["kind"]==kind and v["group"]=="all"}
        tables[kind] = table("学習seed 列 対象 本人 他4平均 差 相対Q差 自己外件数 自己外差 重複除外補充差",
            ([r,d["column"],d["n"]]+values(d,"%keep %others %diff relative_q")+
             [f["n"],number(f["diff"],"p"),number(extra[r]["diff"],"p")]
             for r in map(str,ROOTS) for d,f in [(data[r,"all"],data[r,"foreign"])]))
    tables["effects"] = table("条件 学習seed n 左選択 得点差 中央値 行差 複数回差 空洞差 高さ差 井戸数差 左勝率 Q差 割引実績差",
        ([r["kind"],r["root"],r["n"]]+values(r,"%left delta_score score_median delta_lines delta_multi delta_holes delta_height delta_wells %win q delta_discounted")
         for r in sorted(read("effects"),key=lambda x:(x["kind"],int(x["root"]))) if r["horizon"]=="500"))
    totals = {(r["kind"],r["horizon"]):r for r in read("effects-all")}
    tables["horizon"] = table("条件 5固定 10固定 20固定 50固定 100固定 500固定 左勝率 右勝率 同点 終了件数",
        ([kind]+[number(totals[kind,str(t)]["delta_score"],"d") for t in (5,10,20,50,100,500)]
          +values(totals[kind,"500"],"%win %loss %tie exits") for kind in "ABCDE"))
    tables["pilot"] = table("CPU並列 共通稼働秒 固定/秒 順位検査 通常生成秒 ベクトル生成秒",
        ([r["width"]]+values(r,"overlap rate checks ref fast") for r in read("pilot")))
    tables["runtime"] = table("項目 実測",([r["name"],number(r["value"])] for r in read("runtime")))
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

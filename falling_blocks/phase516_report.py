"""Verify the study cohort and build every published numeric table from CSVs."""
from collections import Counter
import csv
from itertools import groupby
import json
from statistics import mean
import sys

from .evolution_monitor import directory_bytes
from .experiment import write_csv
from .phase516 import ROOT,OUT,GIB,ROOTS,guests,check as check_panel,load
from .phase516_tables import stats
from .phase5_catalog import csv_rows
from .phase59_report import number,table
from .phase514_report import values

DEST = OUT/"analysis"
REPORT = ROOT/"docs/phase516-report.md"


def read(name):
    return csv_rows(DEST/f"{name}.csv")


def audit():
    check_panel()
    done = load(DEST/"done.json")
    panel = read("panel")
    ids = {(x["source"],x["seed"],x["step"]):x["digest"] for x in panel}
    if len(ids)!=len(panel) or any(int(r["seed"]) not in range(20000,20005) for r in panel):
        raise ValueError("Duplicate or out-of-panel decision")
    switches = sum(len(guests(int(x["source"]))) for x in panel if x["short"]=="True")
    if (done["locks"]!=25000000 or len(panel)!=done["states"] or done["swap"]!=5*switches or
            done["relay"]!=5*len(panel) or len(read("relay-matrix"))!=25*6):
        raise ValueError("Incomplete cohort")
    for name,n,horizons in (("relay",done["relay"],6),("swap",done["swap"],4)):
        size = 0
        with (DEST/f"{name}.csv").open() as stream:
            for r in csv.DictReader(stream):
                if (int(r["score"])!=sum(10*k*k*int(r[f"n{k}"]) for k in range(1,5))
                    or (r["receiver"]==r["source"] and int(r["diff_score"])!=0)
                    or (name=="swap" and int(r["score"])!=int(r["prefix"])+int(r["post"]))):
                    raise ValueError("Invalid paired record")
                size += 1
        if size!=n*horizons:
            raise ValueError("Wrong horizon count")
    for r in read("examples"):
        if r["paths"]=="0":
            continue
        clip = load(DEST/f"examples/{r['label']}.json")
        keys = {(b["receiver"],b["duration"]) for b in clip["branches"]}
        if (len(keys)!=int(r["paths"]) or clip["digest"]!=ids[r["source"],r["seed"],r["step"]] or
                any(b["ranking"][0]["action"]!=b["actions"][0] for b in clip["branches"])):
            raise ValueError("Bad replay reference")
    if sum(int(r["n"]) for r in read("spin"))!=10000:
        raise ValueError("Bad shape panel")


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
    for key in ("locks","states","reused","relay","swap","distinct_returns","clips","ends"):
        yield key,result[key]
    yield "補足集計秒",sum(float(r["seconds"]) for r in read("../holes/games"))
    yield "保存MiB",directory_bytes(OUT)/2**20


def export():
    audit()
    write_csv(DEST/"pilot.csv",load(OUT/"pilot.json")["trials"])
    if len(read("../holes/games"))!=25:
        raise ValueError("Incomplete post-hoc decomposition")
    counts = Counter((r["source"],r["kind"]) for r in read("panel"))
    write_csv(DEST/"samples.csv",[dict(root=m,**{k:counts[str(m),k] for k in "ABCDE"}) for m in ROOTS])
    effects = read("decomposition")
    rows = []
    for m in map(str,ROOTS):
        for t in ("20","500"):
            g = [r for r in effects if r["metric"]=="score" and r["horizon"]==t]
            vals = [r for r in g if r["source"]==m]
            a = next(r for r in vals if r["receiver"]==m)
            rows.append(dict(root=m,t=t,origin=a["origin"],controller=a["controller"],
                             home=a["interaction"],maximum=max(abs(float(r["interaction"])) for r in vals)))
    write_csv(DEST/"main-effects.csv",rows)
    pairs = read("swap-matrix")
    signs = read("swap-signs")
    outcomes = []
    for s,m in sorted({(r["source"],r["receiver"]) for r in pairs}):
        g = [r for r in pairs if r["source"]==s and r["receiver"]==m and r["horizon"]=="500"]
        v = next(r for r in g if r["duration"]=="20")
        wins = next(r for r in signs if r["source"]==s and r["receiver"]==m and r["duration"]=="20"
                    and r["horizon"]=="500" and r["metric"]=="diff_score")
        row = dict(source=s,receiver=m,**{"score"+r["duration"]:r["diff_score"] for r in g})
        outcomes.append(row|{k:v[k] for k in ("diff_prefix","diff_post","diff_post3","vs1_score")}|
                       {k:wins[k] for k in ("n","positive","negative","ties","median","sd")})
    write_csv(DEST/"directions.csv",outcomes)
    spin = read("spin")
    write_csv(DEST/"cavities.csv",[dict(root=s,**{k:sum(int(r[k]) for r in spin if int(r["root"])==s)
          for k in spin[0] if k not in ("root","seed")}) for s in ROOTS])
    aggregate = []
    games = read("relay-games")
    transfers = read("transfer")
    for root in map(str,ROOTS):
        for t in ("20","500"):
            rows = [r for r in games if r["receiver"]==root
                     and r["source"]!=root and r["horizon"]==t]
            env = [mean(float(r["diff_score"]) for r in rows if int(r["seed"])==s) for s in range(20000,20005)]
            estimate = stats(env)
            recorded = next(float(r["diff_score"]) for r in transfers
                            if r["root"]==root and r["horizon"]==t and r["group"]=="incoming")
            if abs(estimate["mean"]-recorded)>1e-8:
                raise ValueError("Different game weights")
            estimate["mean"] = recorded
            aggregate.append(dict(root=root,horizon=t,**estimate,positive=sum(x>0 for x in env),
                                  ties=env.count(0),negative=sum(x<0 for x in env)))
    write_csv(DEST/"recipient-stats.csv",aggregate)
    by_source = []
    for root in map(str,ROOTS):
        row = dict(root=root)
        for kind,stat in (("D","hit3"),("E","hit4")):
            g = [r for r in games if r["source"]==root and r["kind"]==kind and r["horizon"]=="20"]
            row[kind+"_home"] = mean(float(r[stat]) for r in g if r["receiver"]==root)
            row[kind+"_away"] = mean(float(r[stat]) for r in g if r["receiver"]!=root)
        by_source.append(row)
    write_csv(DEST/"carry.csv",by_source)
    with (DEST/"relay.csv").open() as stream:
        absent = Counter(r["horizon"] for r in csv.DictReader(stream) if not r["first"])
    write_csv(DEST/"first-missing.csv",[dict(t=t,n=absent[str(t)]) for t in (5,10,20,50,100,500)])
    write_csv(DEST/"runtime.csv",(dict(name=k,value=v) for k,v in operations()))


def render():
    tables = {}
    def show(key,file,ids,title,fields,keep=lambda r:True):
        tables[key] = table(title,([r[k] or "—" for k in ids.split()]+values(r,fields)
                                   for r in read(file) if keep(r)))
    show("sample","samples","root A B C D E","学習seed A B C D E","")
    show("absent","first-missing","t n","追跡固定 初の複数行未達","")
    show("style","models","root n3 n4","学習seed 3行件数 4行件数 点/100 空洞 2行率 3行率 4行率 4行得点寄与",
         "points100 holes %share2 %share3 %share4 %points4")
    show("two","models","root two runs same renew after_clear longest skip_n",
         "学習seed 最大2行 連続区間 同一対 別の対 消去後 最長 前回n 平均長 見送り率 次9手内3行 前回対照差",
         "length %skip %three_after_skip skip_delta")
    show("column","fifth-column","well5 chosen n","5列井戸 消去数 判断件数 次9手内3行 うちL うち5列井戸",
         "%success %share_L %well_at_hit",lambda r:r["root"]==str(ROOTS[2]) and r["chosen"]!="1")
    show("trend","trend","root goal lag","学習seed 目標 残り手 高さ 空洞 井戸深 5列井戸 2行見送り L使用 Q 次点差 AUC",
         "high holes depth %well5 %skip2 %used_L q gap auc",
         lambda r:(r["root"],r["goal"]) in ((str(ROOTS[2]),"3"),(str(ROOTS[3]),"4")))
    show("lead","models","root lead3 lead4","学習seed 3行最遠 4行最遠","")
    show("matched","balanced","root goal success","学習seed 目標 達成 対応数/環境 空洞 深さ L操作 I保持 I予告 2行見送り",
         "matched holes depth %current_L %hold_I %next_I %skip_two",
         lambda r:(r["root"],r["goal"]) in ((str(ROOTS[2]),"3"),(str(ROOTS[3]),"4")))
    show("well","well","root","学習seed 同列成功 解消 期限 待ち手 空洞増分 失敗後復帰 I保持",
         "%success %lost %timeout wait entry_delta %recovery %hold",lambda r:r["access"]=="0")
    show("four","models","root","学習seed 井戸進入/千 4行機会/千 深井戸率 I格納率 I待ち 消去前20点 消去後20点",
         "entries1000 chance1000 %deep_rate %store_rate wait before20 after20")
    show("holes","../holes/models","root","学習seed 空洞あり 条件付個数 発生/千 持続 増加/千 深井戸寄与 4行前寄与 両方除外後",
         "%any_holes conditional start1000 duration gain1000 %share_deep %share_near4 outside_both")
    show("hand","contexts","root hand","学習seed 手札 井戸維持 4行機会 I使用 空洞変化",
         "%same %op4 %used holes_delta",lambda r:r["group"]=="deep" and r["hand"] in ("held","next","missing"))
    matrix = read("relay-matrix")
    for t in ("20","500"):
        tables["score"+t] = table("生成元→受け手 "+" ".join(map(str,ROOTS)),([str(s)]+
              [number(next(r["score"] for r in matrix if r["source"]==str(s)
                           and r["receiver"]==str(m) and r["horizon"]==t)) for m in ROOTS] for s in ROOTS))
    show("prep","preparation","source kind receiver","生成元 層 受け手 実現率 自己との差 元井戸4行 得点差",
         "%target %gain %at_origin diff_score",lambda r:r["horizon"]=="20")
    show("carry","carry","root","生成元 D本人3行 D他者3行 E本人4行 E他者4行",
         "%D_home %D_away %E_home %E_away")
    show("effects","main-effects","root t","学習seed 固定 生成元効果 受け手効果 自己残差 最大絶対残差",
         "origin controller home maximum")
    show("transfer","transfer","root horizon","受け手 固定 他盤面−自盤面 交代−自己 3行差 4行差 井戸継続 区間点/100",
         "other_vs_home diff_score diff_n3 diff_n4 %kept block100",lambda r:r["group"]=="incoming"
           and r["horizon"] in ("5","10","20","500"))
    show("probe","probe","seed states edges type_a type_b common","検証環境 操作状態 遷移 A結果 B結果 共通 A秒","a_s")
    show("stats","recipient-stats","root horizon positive ties negative",
         "受け手 固定 勝 同 負 平均差 中央値 標本SD 最小 最大","mean median sd minimum maximum")
    show("swap","directions","source receiver","元 客 1手 3手 5手 10手 20手 20手中 復帰後 復帰後3行差",
         "score1 score3 score5 score10 score20 diff_prefix diff_post diff_post3")
    show("signs","directions","source receiver positive ties negative","元 客 勝 同 負 中央値 標本SD 20手−1手",
         "median sd vs1_score")
    show("brief","swap-matrix","source duration","元 介入長 介入中3行差 復帰後3行差 全3行差 復帰後得点差",
         "diff_prefix3 diff_post3 diff_n3 diff_post",
         lambda r:r["receiver"]==str(ROOTS[2]) and r["horizon"]=="500")
    show("spin","cavities","root n boards centres unreachable_centres available with_t vertical_t",
         "学習seed 盤面 地形あり 中心数 垂直不可中心 T可用 両方 垂直到達も可","")
    show("clips","examples","label source seed step kind horizon paths","事例 生成元 環境 固定 層 窓 分岐","")
    show("pilot","pilot","width checks","CPU並列 順位照合 固定/秒 通常秒 ベクトル秒","rate ref fast")
    show("runtime","runtime","name","項目 実測","value")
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

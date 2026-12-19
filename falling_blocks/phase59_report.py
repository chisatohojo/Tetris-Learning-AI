"""Generate and verify all numeric tables in the published Japanese report."""
import csv
import json
import sys
from itertools import groupby
from statistics import mean

from .phase59 import ROOT, OUT, CONTROL, MATCH, COMBO, load

REPORT = ROOT/"docs/phase59-report.md"
POLICIES = (*CONTROL,"R1",*MATCH,"H4")


def read(name):
    with (OUT/f"analysis/{name}.csv").open(encoding="utf8",newline="") as f:
        return list(csv.DictReader(f))


def number(x,kind="n"):
    if x in ("",None):
        return "—"
    if kind=="p":
        return f"{100*float(x):.2f}%"
    if kind=="i":
        return str(int(x))
    if kind=="d":
        return f"{float(x):+.2f}"
    return f"{float(x):,.2f}"


def table(header,body):
    def row(fields):
        return "|"+"|".join(fields)+"|"
    return "\n".join([row(header.split()),row(["---"]+["---:"]*(len(header.split())-1)),
                       *(row(r) for r in body)])


def operational():
    state = load(OUT/"complete.json")
    pilot = load(OUT/"pilot.json")
    elapsed = state["ended"]-state["started"]
    data = [("見積（分）",load(OUT/"estimate.json")["seconds"]/60),
            ("監督実測（分）",elapsed/60)]
    data.extend((str(r["width"])+"並列（固定/秒）",r["pps"]) for r in pilot["runs"])
    data.extend((k+"（分）",v["elapsed"]/60) for k,v in state["bars"].items())
    with (OUT/"scheduler.jsonl").open(encoding="utf8") as f:
        memory = [r for r in map(json.loads,f) if r["event"]=="memory"]
    for k in ("ram","vram","commit"):
        data.append((k+" 最小残量（GiB）",min(r[k] for r in memory)/2**30))
    for k in ("validation","adjust","transfer","formal"):
        data.append((k+" 新規固定",sum(load(p)["locks"] for p in (OUT/k).glob("*/done.json"))))
    return data


def export():
    path = OUT/"analysis/runtime.csv"
    if not path.exists():
        with path.open("x",encoding="utf8",newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["measure","value"])
            writer.writerows(operational())


def render():
    choice = load(OUT/"choice.json")
    winner = choice["winner"]
    summary = {(r["factor"],r["role"],r["split"],r["policy"],r["metric"]):r for r in read("summary")}
    diff = {(r["factor"],r["role"],r["split"],r["policy"],r["base"],r["metric"]):r
            for r in read("paired-summary")}
    def metric(t,k,f="D",role="final",split="L",field="mean"):
        return summary[f,role,split,t,k][field]
    def stats(t,fields,**kw):
        return [number(metric(t,k,**kw),fmt) for k,fmt in fields]
    output = {}
    output["calibration"] = table("方策 閾値 境界介入割合 初回検証率 再校正検証率 採用検証率 L介入率 LのP4との差（pt）",
        ([t,str(choice["rules"][t]["threshold"]) if t in MATCH else "—",
          number(choice["rules"][t]["fraction"],"p") if t in MATCH else "—",
          number(load(OUT/"adjust.json")["rates"].get(t),"p"),number(choice["second_rates"].get(t),"p"),
          number(metric(t,"intervention_rate",split="long"),"p"),number(metric(t,"intervention_rate"),"p"),
          number(100*(float(metric(t,"intervention_rate"))-float(metric("P4","intervention_rate"))),"d")]
         for t in ("P4","R1",*MATCH,"H4")))
    output["combo"] = table("危険域外のΔQ上限 長期検証固定 得点 行 100固定得点",
        ([str(v)]+[number(x) for x in choice["candidates"][k]] for k,v in COMBO.items()))
    perf = [("pieces","n"),("lines","n"),("score","n"),("score_per_100","n"),("multi","p"),("capped","p")]
    for key,short,long in [("validation","short","long"),("formal","S","L")]:
        output[key] = table("方策 短期固定 短期行 短期得点 長期固定 長期行 長期得点 100固定得点 複数行率 長期打切",
            ([t]+stats(t,perf[:3],split=short)+stats(t,perf,split=long) for t in POLICIES))
    def paired(t,b,f="D",role="final"):
        if t==b:
            return "—"
        r = diff[f,role,"L",t,b,"pieces"]
        return number(r["mean"],"d")+"（"+r["increased"]+"/5）"
    output["paired"] = table("方策 中央値 標本SD 最小 最大 対P0 対P1 対P4",
        ([t]+[number(metric(t,"pieces",field=k)) for k in ("median","sd","minimum","maximum")]
         +[paired(t,b) for b in CONTROL] for t in POLICIES))
    def contrast(t,k):
        r = diff["D","final","L",t,"P4",k]
        return number(r["mean"],"d")+" ± "+number(r["sd"])+"（"+r["increased"]+"/5）"
    output["contrast"] = table("対P4 固定差 得点差 100固定得点差",
        ([t]+[contrast(t,k) for k in ("pieces","score","score_per_100")] for t in POLICIES if t!="P4"))
    output["transfer"] = table("モデル P0 P1 P4 採用方策 対P0 対P1 対P4",
        ([f+label]+[number(metric(t,"pieces",f,role)) for t in (*CONTROL,winner)]
         +[paired(winner,b,f,role) for b in CONTROL]
         for f,role,label in [("D","final","500万"),("C","final","500万"),("C","selected","選択"),("D","selected","選択")]))
    output["behavior"] = table("方策 介入数 見送り率 空洞 最大高 中央高 凹凸 HOLD率 L判断/秒 長期検証判断/秒",
        ([t]+stats(t,[("interventions","n"),("skip_rate","p"),("holes","n"),("height","n"),
                      ("center_peak","n"),("bumpiness","n"),("hold_rate","p"),("policy_pps","n")])
              +[number(metric(t,"policy_pps",split="long"))] for t in POLICIES))
    output["reach"] = table("方策 1000 2000 3000 5000 10000",
        ([t]+stats(t,[(f"reach_{k}","p") for k in (1000,2000,3000,5000,10000)]) for t in POLICIES))
    front = {r["policy"]:r["pareto"] for r in read("pareto") if
             (r["factor"],r["role"],r["split"])==("D","final","L")}
    output["efficiency"] = table("方策 100固定得点（総量比） 1行 2行 3行 4行 パレート",
        ([t]+stats(t,[("score_pooled","n")]+[(f"share_{k}","p") for k in range(1,5)])+
         ["○" if front[t]=="1" else ""] for t in POLICIES))
    risk = {(r["policy"],r["metric"]):r["mean"] for r in read("danger-summary")}
    output["danger"] = table("方策 危険到達率 危険盤面割合 進入/千固定 復旧判定対象 除外 復旧率",
        ([t]+[number(risk[t,k],fmt) for k,fmt in [("reach","p"),("frequency","p"),("entries_per_1000","n"),
              ("eligible","n"),("excluded","n"),("recovery","p")]] for t in POLICIES))
    hazard = {(r["policy"],r["feature"],int(r["lower"])):r["mean"] for r in read("hazards-summary")
              if r["metric"]=="risk"}
    output["hazard"] = table("指標 区間 P0 P1 P4 採用方策",
        ([label,str(lo)+"〜"+str(hi)]+[number(hazard[t,k,lo],"p") for t in (*CONTROL,winner)]
         for k,label in (("height","最大高"),("center_peak","中央高"),("holes","空洞"))
         for lo,hi in ([(0,9),(10,19),(20,24),(25,29),(30,"")] if k=="holes" else
                       [(0,9),(10,13),(14,15),(16,17),(18,"")])))
    single = {(r["danger"],r["metric"]):r for r in read("single-event-summary")}
    output["single"] = table("分岐前 状態数 ゲーム数 ルート数 得点差 得点差SD 生存率差（pt）",
        ([name]+[str(sum(int(r[k]) for r in read("single-event") if r["danger"]==a)) for k in ("states","games")]+
         [single[a,"score"]["n"],number(single[a,"score"]["mean"],"d"),number(single[a,"score"]["sd"]),
          number(100*float(single[a,"survival"]["mean"]),"d")] for a,name in (("0","危険域外"),("1","危険域内"))))
    tail = read("terminal-windows")
    output["end"] = table("方策 終端までの固定数 最大列高 中央高 空洞 凹凸",
        ([t,w]+[number(mean(float(r[k]) for r in tail if r["policy"]==t and r["window"]==w))
                 for k in ("height","center_peak","holes","bumpiness")] for t in ("P0","P4",winner)
         for w in ("100","50","30","10")))
    life = {(r["policy"],r["lifetime"],r["metric"]):r for r in read("lifetime-summary")}
    output["life"] = table("方策 寿命 ルート数 HOLD率 見送り率 複数行率 空洞 中央高",
        ([t,label,life[t,l,"games"]["n"]]+[number(life[t,l,k]["mean"],fmt)
           for k,fmt in [("hold_rate","p"),("skip_rate","p"),("multi","p"),("holes","n"),("center_peak","n")]]
         for t in (*CONTROL,winner) for l,label in [("short","短命"),("long","長寿")] if (t,l,"games") in life))
    output["clips"] = table("用途 方策 環境seed 学習ルート 分岐・確認手 得点差 危険進入 復旧",
        ([r[k] or "—" for k in ("label","policy","seed","root","step","score_delta","entry","recovered")]
         for r in read("replay-index") if r["policy"]!="P0"))
    operations = read("runtime")
    if [(r["measure"],float(r["value"])) for r in operations]!=operational():
        raise ValueError("Runtime measurement mismatch")
    output["runtime"] = table("工程・測定項目 実測・見積",
        ([r["measure"],number(r["value"])] for r in operations))
    return output


def check_report():
    lines = REPORT.read_text(encoding="utf8").splitlines()
    actual = ["\n".join(g) for is_table,g in groupby(lines,key=lambda x:x.startswith("|")) if is_table]
    expected = render()
    if sorted(actual)!=sorted(expected.values()):
        raise ValueError("CSV mismatch in report: "+str([k for k,v in expected.items() if v not in actual]))
    return len(actual)


if __name__=="__main__":
    if "--export" in sys.argv:
        export()
    print(check_report())

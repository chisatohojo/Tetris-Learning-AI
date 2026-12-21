"""Read-only, single-instance Phase 5.7 dashboard."""
import ctypes
from datetime import datetime, timedelta
from time import time

from .phase57 import OUT, STAGES, NAMES, GIB, load
from .evolution_monitor import resources, duration, directory_bytes


def cpu_temperature():
    """Read only labelled CPU sensors. ACPI thermal zones can be unrelated."""
    import subprocess
    query = """
    foreach ($vendor in 'LibreHardwareMonitor','OpenHardwareMonitor') {
        $sensor = Get-CimInstance -Namespace "root/$vendor" -ClassName Sensor -ErrorAction SilentlyContinue |
          Where-Object { $_.SensorType -eq 'Temperature' -and $_.Name -match 'CPU Package|CPU Core' } |
          Measure-Object -Property Value -Maximum
        if ($sensor.Count) { $sensor.Maximum; break }
    }"""
    try:
        data = subprocess.check_output(["powershell.exe","-NoProfile","-Command",query],
                 creationflags=subprocess.CREATE_NO_WINDOW,timeout=4,stderr=subprocess.DEVNULL)
        return f"{float(data):.0f}℃"
    except (ValueError,OSError,subprocess.SubprocessError):
        return "温度センサー未取得"


def progress(state, stages=STAGES):
    bars = state.get("bars", {})
    rows = {}
    weight = sum(b["weight"] for b in bars.values())
    total = remaining = 0
    for stage, bar in bars.items():
        n, size, seconds = bar["count"], bar["total"], bar["elapsed"]
        ratio = min(n/size, 1 if bar.get("complete") else .99999)
        speed = bar.get("actual",n)/seconds if seconds else 0
        rate = bar.get("eta_rate",n/seconds if seconds else 0)
        eta = (size-n)/rate if n and rate and not bar.get("complete") else bar["weight"]*(1-ratio)
        rows[stage] = ratio, n, size-n, speed, seconds, eta
        total += ratio*bar["weight"]
        remaining += eta
    overall = total/weight if weight else 0
    elapsed = state.get("ended", time()) - state.get("started", time())
    done = sum(b.get("complete",False) for b in bars.values())
    rows["all"] = overall, done, len(stages)-done, overall*100/max(1,elapsed), elapsed, remaining
    return rows


def main(output=OUT, stages=STAGES, names=NAMES, phase="5.7", units=None):
    kernel = ctypes.WinDLL("kernel32",use_last_error=True)
    kernel.CreateMutexW.restype = ctypes.c_void_p
    handle = kernel.CreateMutexW(None, False, f"Local\\FallingBlocksPhase{phase.replace('.', '')}Monitor")
    if not handle or ctypes.get_last_error() == 183:
        return
    import tkinter as tk
    from tkinter import ttk
    ui = tk.Tk()
    ui.title(f"Phase {phase}   Afterstate")
    body = ttk.Frame(ui,padding=16)
    body.pack(fill="both",expand=True)
    head = ttk.Label(body,font=("Yu Gothic UI",14,"bold"))
    head.grid(row=0,column=0,columnspan=8,sticky="w",pady=8)
    for j, name in enumerate(["工程","進捗","完了","残り","件/秒","経過","残り時間","終了見込"]):
        ttk.Label(body,text=name).grid(row=1,column=j,padx=6)
    widgets = {}
    for i, key in enumerate(("all", *stages),2):
        title = {"all":"総合（%/秒）",**names}[key]
        ttk.Label(body,text=title).grid(row=i,column=0,sticky="w")
        bar = ttk.Progressbar(body,length=165,maximum=100)
        bar.grid(row=i,column=1,padx=5,pady=7)
        labels = [ttk.Label(body) for _ in range(6)]
        for j, label in enumerate(labels,2):
            label.grid(row=i,column=j,sticky="e",padx=8)
        widgets[key] = bar,labels
    detail = ttk.Label(body,justify="left",wraplength=930,font=("Yu Gothic UI",10))
    detail.grid(row=max(10,len(stages)+3),column=0,columnspan=8,pady=14,sticky="w")
    last = size = 0
    cpu = ""
    def refresh():
        nonlocal last, size, cpu
        ui.after(7000,refresh)
        try:
            state = load(output/"status.json")
        except (OSError,ValueError):
            head["text"] = f"Phase {phase}   起動待ち"
            return
        data = progress(state, stages)
        head["text"] = f"Phase {phase}   {state.get('label','準備中')}     総合 {100*data['all'][0]:.3f}%"
        prior = 0
        for key in (*stages,"all"):
            if key not in data:
                continue
            ratio,n,rest,speed,elapsed,eta = data[key]
            bar,labels = widgets[key]
            bar["value"] = 100*ratio
            end = datetime.now()+timedelta(seconds=eta+(0 if key=="all" else prior))
            prior += eta
            prefix = f"{ratio:.1%}   " if state.get("estimate") else ""
            values = [prefix+f"{n:,}",f"{rest:,}",f"{speed:.5g}",duration(elapsed),duration(eta),
                      end.strftime("%m/%d %H:%M") if rest and eta else "—"]
            for label,v in zip(labels,values):
                label["text"] = v
        h = resources()
        if time()-last > 60:
            size = directory_bytes(output)
            if phase in ("5.13","5.14","5.15","5.16"):
                cpu = cpu_temperature()
            last = time()
        text = [units or "単位　学習は追加固定、検証・S/Lはゲーム、分岐はモデル、集計は%、総合は工程数"]
        if phase in ("5.12","5.17") and (e:=state.get("estimate")):
            text.append(f"開始前見積　{duration(e['seconds'])}　保存 {e['estimated_GiB']} GiB　"
                        f"追加 RAM {e['ram_GiB']:.1f} GiB　VRAM {e['vram_GiB']:.1f} GiB")
        if phase=="5.13":
            text.append(f"完了 {state.get('games',0)}/55   最長 {state.get('longest',0):,}固定   "
                        f"最高 {state.get('high',0):,}点   CPU {cpu}")
            if e:=state.get("estimate"):
                text.append(f"全件完走時の事前見積 {duration(e['seconds'])}   保存 {e['storage']:.2f} GiB")
        if phase=="5.14":
            b = state["finished"]
            text.append(f"完了 B {b['B']}/25    D {b['D']}/25    H-B3 {b['H']}/5    "
                        f"自然終了 {state['natural']} 件    CPU {cpu}")
        if phase in ("5.15","5.16","6") and (trial:=state.get("estimate")):
            text.append(f"CPU 最大{trial['width']}並列   パイロット {trial['rate']:.0f}固定/秒   {cpu}")
        for r in state.get("active",[]):
            if phase=="6":
                text.append(f"処理中 {r['factor']}   環境 {r.get('point','—')}    完了 {r.get('count',0):,}")
                continue
            if phase in ("5.15","5.16"):
                text.append(f"学習 {r.get('root','—')}    環境 {r['seed']}     処理済 {r['count']:,}")
                continue
            if phase=="5.14":
                n = r.get("point",0)
                score = r.get("score",0)
                text.append(f"{r['factor']}   学習 {r['root']}   環境 {r['seed']}   {n:,}固定    "
                            f"{r.get('lines',0):,}行    {score:,}点    {100*score/max(1,n):.2f}点/100固定")
                continue
            if phase=="5.13":
                text.append(f"{r['factor']}   学習 {r.get('root','—')}   環境 {r['seed']}   "
                            f"{r.get('point',0):,}固定   {r.get('lines',0):,}行   {r.get('score',0):,}点")
                continue
            text.append(f"AS-{r['factor']}   seed {r['seed']}   {r.get('point',0):,} 固定    "
                        f"平均 {r.get('mean_lines',0):.2f} 行 / {r.get('mean_pieces',0):.1f} 固定    "
                        f"最高 {r.get('best_lines',0)} 行 / {r.get('best_pieces',0)} 固定")
        text.append(f"CPU {h['cpu_pct']}%    GPU {h.get('gpu_pct')}%   {h.get('temperature')}℃    "
                    f"RAM {h['ram_used']/GIB:.1f} GiB   VRAM {h.get('vram_used')} MiB    "
                    f"コミット残 {h['commit_free']/GIB:.2f} GiB    保存 {size/GIB:.2f} GiB")
        wait = state.get("waiting")
        if wait:
            missing = max(0,wait["commit_required_bytes"]-h["commit_free"])/GIB
            text.append(f"{wait['waiting_reason']}   {wait['resume_condition']}   不足 {missing:.2f} GiB")
        if state.get("error"):
            text.append(state["error"])
        detail["text"] = "\n\n".join(text)
    refresh()
    ui.mainloop()


if __name__ == "__main__":
    main()

"""Read-only Windows dashboard for the evolution experiment."""

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from time import monotonic, time

import psutil

from .phase21 import ROOT
from .q_memory import GIB, windows_commit

DEFAULT = ROOT / "artifacts/phase3"


def directory_bytes(directory):
    total = 0
    for path in directory.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            continue
    return total


def resources():
    ram = psutil.virtual_memory()
    used, limit = windows_commit()
    result = {"cpu_pct": psutil.cpu_percent(), "ram_used": ram.total - ram.available,
              "ram_total": ram.total, "ram_free": ram.available, "committed": used,
              "commit_limit": limit, "commit_free": max(0, limit - used)}
    try:
        raw = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True,
                             timeout=2, creationflags=subprocess.CREATE_NO_WINDOW)
        gpu, temperature, used, total = map(int, raw.stdout.splitlines()[0].split(","))
        result.update(gpu_pct=gpu, temperature=temperature, vram_used=used, vram_total=total)
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        pass
    return result


def duration(seconds):
    return "—" if seconds is None else str(timedelta(seconds=max(0, round(seconds))))


def values(state, hardware, bytes_used):
    pieces = state.get("placements", 0)
    budget = state.get("total_pieces", 0)
    run_pieces = state.get("run_pieces", 0)
    run_budget = state.get("run_budget", 0)
    if state.get("stage") in ("正式評価", "集計とテスト"):
        run_pieces = run_budget
    if state.get("stage") == "完了":
        run_pieces = run_budget = 0
    progress = 100 * pieces / budget if budget else 0
    eta = state.get("remaining_s")
    if state.get("started"):
        start = state["started"]
        elapsed = max(0, state.get("ended", time()) - start)
    else:
        elapsed = None
    rows = {
        "Phase / 状態": f"{state.get('phase', '—')} / {state.get('stage', '起動待ち')}",
        "学習方式 / 学習ルート": f"{state.get('method', '—')} / {state.get('seed', '—')}",
        "完了ラン": f"{state.get('done_runs', 0)} / {state.get('total_runs', 30)}",
        "全体・固定ピース": f"{pieces:,} / {budget:,} ({progress:.2f}%)" if budget else "—",
        "現ラン・固定ピース": f"{run_pieces:,} / {run_budget:,} ({100 * run_pieces / run_budget:.2f}%)" if run_budget else "—",
        "現在世代": str(state.get("generation", "—")),
        "最高 / 平均スコア": f"{state.get('max_score', '—')} / {state.get('mean_score', '—')}",
        "最高消去行数": str(state.get("max_lines", "—")),
        "処理速度": f"{state['pieces_per_s']:,.0f} 固定/秒" if "pieces_per_s" in state else "—",
        "経過 / 推定残り時間": f"{duration(elapsed)} / {duration(eta)}",
        "終了予定（学習）": (datetime.now() + timedelta(seconds=eta)).strftime("%m/%d %H:%M:%S") if eta else "—",
        "CPU / GPU / GPU温度": (f"{hardware['cpu_pct']:.0f}% / "
                                   f"{hardware.get('gpu_pct', '—')}% / {hardware.get('temperature', '—')} °C"),
        "RAM / VRAM使用量": (f"{hardware['ram_used'] / GIB:.1f}/{hardware['ram_total'] / GIB:.1f} GiB / "
                             f"{hardware.get('vram_used', '—')}/{hardware.get('vram_total', '—')} MiB"),
        "Windowsコミット残量": f"{hardware['commit_free'] / GIB:.2f} GiB（上限 {hardware['commit_limit'] / GIB:.2f} GiB）",
        "成果物 / ドライブ空き": f"{bytes_used / GIB:.2f} GiB / {shutil.disk_usage(ROOT).free / GIB:.1f} GiB",
        "エラー状態": state.get("error") or "—",
    }
    if "updates" in state:
        del rows["現在世代"]
        rows["最適化更新回数"] = f"{state['updates']:,}"
    if "current_lines" in state:
        rows["直近の消去行 / 生存固定数"] = f"{state['current_lines']} / {state['current_pieces']}"
    if "mean_lines" in state:
        rows["平均消去行 / 生存固定数"] = f"{state['mean_lines']} / {state['mean_pieces']}"
    if state.get("phase") == "5.3":
        rows["終了予定（現工程）"] = rows.pop("終了予定（学習）")
    if state.get("waiting_reason"):
        rows["待機理由"] = state["waiting_reason"]
        rows["再開条件"] = state.get("resume_condition", "—")
        if "commit_required_bytes" in state:
            required = state["commit_required_bytes"]
            missing = max(0, required - hardware["commit_free"])
            rows["不足コミット容量"] = f"{missing / GIB:.2f} GiB（起動に必要な残量 {required / GIB:.2f} GiB）"
        if "ram_required_bytes" in state:
            ram = max(0, state["ram_required_bytes"] - hardware["ram_free"])
            vram = max(0, state["vram_required_mib"] - hardware.get("vram_total", 0) + hardware.get("vram_used", 0))
            rows["不足 RAM / VRAM"] = f"{ram / GIB:.2f} GiB / {vram} MiB"
    return progress, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    def read():
        try:
            return json.loads((args.output / "status.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    if args.once:
        print(json.dumps(values(read(), resources(), directory_bytes(args.output))[1], ensure_ascii=True, indent=2))
        return

    import tkinter as tk
    from tkinter import ttk

    window = tk.Tk()
    phase = {"phase5": "Phase 5", "phase4": "Phase 4"}.get(args.output.name[:6], "Phase 3")
    window.title(f"Tetris Learning AI · {phase}")
    window.minsize(610, 570)
    body = ttk.Frame(window, padding=20)
    body.pack(fill="both", expand=True)
    title = ttk.Label(body, text=f"{phase} 進捗モニター", font=("Yu Gothic UI", 16, "bold"))
    title.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 12))
    progress_bar = ttk.Progressbar(body, maximum=100)
    progress_bar.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 12))
    body.columnconfigure(1, weight=1)
    status = {}
    updated, used = -600., 0
    last = {}

    def refresh():
        nonlocal updated, used, last
        if monotonic() - updated > 60:
            used, updated = directory_bytes(args.output), monotonic()
        last = read() or last
        progress, rows = values(last, resources(), used)
        progress_bar["value"] = progress
        for old in status.keys() - rows.keys():
            label, displayed = status.pop(old)
            label.destroy()
            displayed.destroy()
        for i, (name, value) in enumerate(rows.items(), 2):
            if name not in status:
                status[name] = ttk.Label(body, text=name), ttk.Label(body, wraplength=385)
            label, displayed = status[name]
            label.grid(row=i, column=0, sticky="nw", padx=(0, 18), pady=3)
            displayed.grid(row=i, column=1, sticky="w", pady=3)
            displayed["text"] = str(value)
        window.after(7000, refresh)

    refresh()
    window.mainloop()


if __name__ == "__main__":
    main()

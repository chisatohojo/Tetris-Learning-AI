"""Local viewing page and private, muted Windows playback tests."""
from pathlib import Path
import json
import subprocess

from .endurance_draw import timecode
from .endurance_source import THEMES, store, read, digest
from .endurance_finish import duration, FPS
from .phase85 import names


def page(folder,c):
    buttons = []
    for i,(slug,title) in enumerate(names(c).items()):
        ids = c["films"][slug]
        color = THEMES[ids[0]][1] if len(ids)==1 else "#FFD48A"
        buttons.append(f'<button data-slug="{slug}" aria-pressed="{str(i==0).lower()}" '
            f'style="--hue:{color}"><b>0{i+1}　 /　 {"SOLO" if len(ids)==1 else "VS"}</b>{title}</button>')
    template = Path(__file__).with_name("endurance.html").read_text(encoding="utf8")
    values = dict(buttons="".join(buttons),first=next(iter(c["films"])),intro=c["intro_seconds"],
        rate=c["locks_per_second"],duration=timecode(duration(c)//FPS),locks=f'{c["end"]-c["start"]+1:,}')
    for key,value in values.items():
        template = template.replace("@"+key+"@",str(value))
    (folder/"index.html").write_text(template,encoding="utf8")


def browser(folder,c):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        app = p.chromium.launch(channel="msedge",headless=True)
        try:
            tab = app.new_page(viewport={"width":1440,"height":900})
            tab.goto((folder/"index.html").as_uri())
            tab.evaluate("window.v=document.querySelector('video');v.muted=true")
            tests = {}
            for i,slug in enumerate(c["films"]):
                tab.locator("nav button").nth(i).click()
                tab.wait_for_function("s=>v.currentSrc.endsWith(s+'.mp4') && !v.paused && v.currentTime>.15",
                                      arg=slug,timeout=15000)
                seconds = duration(c)/FPS
                if not tab.evaluate("s=>v.videoWidth===1920&&v.videoHeight===1080&&Math.abs(v.duration-s)<.02",seconds):
                    raise ValueError("Edge video format")
                positions = []
                for t in (c["intro_seconds"],seconds/2,seconds-1):
                    if t==c["intro_seconds"]:
                        tab.locator("#play").click()
                    else:
                        tab.evaluate("t=>{v.currentTime=t;v.play()}",t)
                    tab.wait_for_function("t=>!v.seeking&&!v.error&&v.currentTime>t+.12&&v.currentTime<t+1.5",
                                          arg=t,timeout=12000)
                    positions.append(tab.evaluate("v.currentTime"))
                tab.wait_for_function("v.ended",timeout=7000)
                tests[slug] = dict(positions=positions,ended=True)
            for width in (1440,390):
                tab.set_viewport_size({"width":width,"height":900})
                if tab.evaluate("document.documentElement.scrollWidth>innerWidth"):
                    raise ValueError(f"Overflow {width}")
            return dict(version=app.version,films=tests,widths=[1440,390])
        finally:
            app.close()


def windows_player(folder,slug,seconds):
    # Private Windows Media Player control. Do not change system mixer settings.
    script = r"""
    $ErrorActionPreference = 'Stop'
    Add-Type -AssemblyName System.Windows.Forms
    function Wait-Playback([int]$ms) {
        $until = [DateTime]::UtcNow.AddMilliseconds($ms)
        while ([DateTime]::UtcNow -lt $until) {
            [System.Windows.Forms.Application]::DoEvents()
            Start-Sleep -Milliseconds 20
        }
    }
    $player = New-Object -ComObject WMPlayer.OCX
    try {
        $player.settings.autoStart = $true
        $player.settings.mute = $true
        $player.URL = (Resolve-Path -LiteralPath './MOVIE.mp4').Path
        $player.controls.play()
        Wait-Playback 2800
        $start = $player.controls.currentPosition
        $duration = $player.currentMedia.duration
        $player.controls.currentPosition = $duration / 2
        Wait-Playback 1200
        $mid = $player.controls.currentPosition
        $player.controls.currentPosition = $duration - 2
        Wait-Playback 1100
        $tail = $player.controls.currentPosition
        Wait-Playback 1800
        [PSCustomObject]@{duration=$duration;start=$start;mid=$mid;tail=$tail;
            errors=$player.error.errorCount;ended=$player.playState} | ConvertTo-Json -Compress
    } finally { $player.close() }
    """.replace("MOVIE",slug)
    proc = subprocess.run(["powershell.exe","-NoProfile","-STA","-Command",script],
        cwd=folder,capture_output=True,text=True,timeout=30,creationflags=subprocess.CREATE_NO_WINDOW,check=True)
    r = json.loads(proc.stdout)
    if (abs(r["duration"]-seconds)>.05 or r["start"]<=0 or r["mid"]<=seconds/2
            or r["tail"]<=seconds-2 or r["errors"] or r["ended"] not in (1,8)):
        raise ValueError(r)
    return r


def publish(folder,c,results):
    page(folder,c)
    report = dict(config=c,benchmark=read(folder/"pilot.json"),films=results)
    path = folder/"quality-report.json"
    store(path,report)
    report["edge"] = browser(folder,c)
    report["windows_media_player_ocx"] = {}
    for slug in c["films"]:
        if results[slug]["sha256"]!=digest(folder/(slug+".mp4")):
            raise ValueError("MP4 changed")
        report["windows_media_player_ocx"][slug] = windows_player(folder,slug,duration(c)/FPS)
        store(path,report)

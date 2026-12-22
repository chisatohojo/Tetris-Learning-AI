"""Exercise the actual file:// page in an isolated browser and the Windows media framework."""
import json
import subprocess
from .film_run import store, read
from .film_source import OUT, digest


def browser(job,channel="msedge"):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        driver = p.chromium.launch(channel=channel,headless=True)
        try:
            tab = driver.new_page(viewport={"width":1440,"height":900})
            tab.goto((job/"index.html").as_uri())
            tab.wait_for_function("document.querySelector('video').readyState >= 1",timeout=12000)
            events = []
            tab.evaluate("document.querySelector('video').muted=true")
            for index,cut in enumerate(read(job/"edits.json")):
                t = cut["start"]/60
                tab.locator("nav button").nth(index).click()
                tab.wait_for_function("""t=>{let v=document.querySelector('video');
                    return !v.error&&!v.seeking&&!v.paused&&v.currentTime>t+.12&&v.currentTime<t+2}""",
                    arg=t,timeout=8000)
                events.append(tab.evaluate("document.querySelector('video').currentTime"))
            tab.evaluate("()=>{let v=document.querySelector('video');v.currentTime=v.duration-.8;v.play()}")
            tab.wait_for_function("document.querySelector('video').ended",timeout=6000)
            report = tab.evaluate("""()=>{let v=document.querySelector('video');
                return {duration:v.duration,width:v.videoWidth,height:v.videoHeight,ended:v.ended,
                   images:[...document.images].every(im=>im.naturalWidth>0),
                   overflow:document.documentElement.scrollWidth>innerWidth}}""")
            tab.set_viewport_size({"width":390,"height":844})
            report["mobile_overflow"] = tab.evaluate("document.documentElement.scrollWidth>innerWidth")
            if not report["images"] or report["overflow"] or report["mobile_overflow"]:
                raise ValueError(report)
            return dict(report,channel=channel,version=driver.version,positions=events)
        finally:
            driver.close()


def windows_media(job):
    # A private, muted playback object. No changes to the user's player or mixer.
    script = r"""
    Add-Type -AssemblyName PresentationCore
    $player = New-Object System.Windows.Media.MediaPlayer
    $player.IsMuted = $true
    $player.Open([uri](Resolve-Path -LiteralPath '.\preview.mp4').Path)
    try {
        $player.Play()
        Start-Sleep -Milliseconds 2000
        if (!$player.NaturalDuration.HasTimeSpan) {throw 'No Windows decoder'}
        $d = $player.NaturalDuration.TimeSpan.TotalSeconds
        $start = $player.Position.TotalSeconds
        $player.Position = [TimeSpan]::FromSeconds($d-3)
        Start-Sleep -Milliseconds 1500
        [PSCustomObject]@{width=$player.NaturalVideoWidth;height=$player.NaturalVideoHeight;duration=$d;
            start=$start;afterSeek=$player.Position.TotalSeconds} | ConvertTo-Json -Compress
    } finally {$player.Close()}
    """
    result = subprocess.run(["powershell.exe","-NoProfile","-STA","-Command",script],
        cwd=job,capture_output=True,text=True,timeout=18,creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode:
        return {"verified":False}
    rec = json.loads(result.stdout)
    rec["verified"] = bool(rec["width"]==1920 and rec["start"]>0 and rec["afterSeek"]>rec["duration"]-3)
    return rec


def run(job=OUT):
    report = read(job/"quality-report.json")
    if digest(job/"preview.mp4")!=report["sha256"]:
        raise ValueError("MP4 has changed")
    report["browser"] = browser(job)
    report["windows_wpf"] = windows_media(job)
    store(job/"quality-report.json",report)
    print(report["browser"],report["windows_wpf"])


if __name__=="__main__":
    from .phase7 import run_lock
    with run_lock(OUT):
        run()

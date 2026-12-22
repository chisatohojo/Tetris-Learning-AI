"""Phase 7 dashboard, workstation limits and resumable archive audit."""
import json
import subprocess
import sys
from time import time, sleep
from .atomic import replace
from .q_memory import measure, Headroom, GIB, run_lock
from .q_study_scheduler import MINIMUM, CRITICAL
from .film_source import OUT, INDEX, audit, digest

STAGES = dict(archive="素材再生",render="描画・フレーム",mux="結合",decode="復号・フレーム",publish="検査・公開用ページ")
MODULE = "falling_blocks.film_run"


def store(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf8")
    replace(tmp,path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


class Monitor:
    def __init__(self,total,show=True):
        self.stage = None
        self.checked = 0
        self.state = dict(started=time(),bars={k:dict(weight=w,count=0,total=n,elapsed=0)
            for k,n,w in zip(STAGES,[41,total,1,total,1],[60,total/45,2,total/120,6])})
        if show:
            from pathlib import Path
            subprocess.Popen([str(Path(sys.executable).with_name("pythonw.exe")),"-m",MODULE,"monitor"],
                            creationflags=subprocess.CREATE_NO_WINDOW)

    def publish(self):
        store(OUT/"status.json",self.state)

    def update(self,k,n):
        now = time()
        new = k!=self.stage
        if new:
            self.start = now
            self.stage = k
        b = self.state["bars"][k]
        if n>b["total"] or n<b["count"]:
            raise ValueError("Invalid progress")
        b.update(count=n,elapsed=now-self.start,complete=n==b["total"])
        self.state.update(label=STAGES[k])
        if new or now-self.checked>4:
            self.checked = now
            while True:
                free,_ = measure()
                limit = MINIMUM if new else CRITICAL
                reserve = GIB//3 if new else 0
                if free.allows(limit,Headroom(0,reserve,0)):
                    self.state.pop("waiting",None)
                    break
                self.state["waiting"] = dict(waiting_reason="メモリ待機",resume_condition="RAM 2.5GiB、VRAM 1900MiB、コミット 2.34GiB",
                                             commit_required_bytes=MINIMUM.commit+GIB//3)
                self.publish()
                sleep(8)
                new = True
        if new or now-getattr(self,"sent",0)>1 or b["complete"]:
            self.sent = now
            self.publish()

    def assets(self):
        f = OUT/"materials-audit.json"
        self.update("archive",0)
        if f.exists() and read(f)["index"]==digest(INDEX):
            from .film_source import check_asset
            for r in read(f)["assets"]:
                check_asset(r)
            self.update("archive",41)
        else:
            records = audit(lambda n:self.update("archive",n))
            if len(records)!=41:
                raise ValueError("Archive count")
            store(f,dict(index=digest(INDEX),assets=records,elapsed=self.state["bars"]["archive"]["elapsed"]))


if __name__=="__main__":
    if sys.argv[1:]==["monitor"]:
        from .phase57_monitor import main
        main(OUT,tuple(STAGES),STAGES,"7","描画と復号の件/秒は fps。完成した場面を保存して再開します。")
    else:
        with run_lock(OUT):
            Monitor(6600).assets()

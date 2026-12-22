"""Offline 1080p composition. Decisions are cuts, never fabricated controller inputs."""
import os
from functools import lru_cache
from pathlib import Path
from math import sin, pi
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageColor

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT","1")
from .render import VIDEO_SIZE, VIDEO_FPS, Engine
from .film_source import MODELS, tracks, catalog, DATA, rows, SIX

FPS = VIDEO_FPS
W,H = VIDEO_SIZE
INK, PALE, TEAL, GOLD, PINK = "#F3F7FD","#A5B9D5","#52E3DC","#FFC16E","#FF8892"
PANEL, LINE = "#10233C","#294360"
TILES = ("","","#52DACB","#FFB958","#BE99FF","#FF8495","#94DE8F","#699FFF","#F08E57")
JP = Path(os.getenv("WINDIR","C:/Windows"))/"Fonts/NotoSansJP-Bold.ttf"
NUM = JP.with_name("bahnschrift.ttf")
LETTERS = "  IOTSZJL"
USED = set()


def ease(t):
    t = min(1,max(0,t))
    return t*t*(3-2*t)


def tint(a,b,t):
    return tuple(round(i+(j-i)*t) for i,j in zip(ImageColor.getrgb(a),ImageColor.getrgb(b)))


@lru_cache(100)
def font(size,num):
    return ImageFont.truetype(str(NUM if num else JP),size)


@lru_cache(640)
def mask(value,size,num):
    f = font(size,num)
    l,u,r,b = f.getbbox(value)
    im = Image.new("L",(r-l,b-u))
    ImageDraw.Draw(im).text((-l,-u),value,font=f,fill=255)
    return im


@lru_cache(1)
def backdrop():
    y,x = np.ogrid[:H,:W]
    halo = np.exp(-((x-1320)**2+(y-340)**2)/650000)
    a = np.uint8(np.array([6,14,30])+halo[...,None]*[9,18,29])
    return Image.fromarray(a)


@lru_cache(160)
def tile(c,n):
    im = Image.new("RGBA",(n,n))
    p = ImageDraw.Draw(im)
    m = max(1,n//26)
    p.rounded_rectangle((m,m,n-m-1,n-m-1),max(2,n//8),fill=tint(c,"#061323",.33))
    p.rounded_rectangle((m,m,n-m-1,n-m-max(2,n//10)),max(2,n//8),fill=c)
    p.line((n*.2,n*.13,n*.8,n*.13),fill=tint(c,INK,.43),width=max(1,n//28))
    return im


def geometry(board):
    occ = board!=0
    holes = np.maximum.accumulate(occ,axis=0)&~occ
    h = np.where(occ.any(0),20-occ.argmax(0),0)
    edge = np.r_[20,h,20]
    return holes,h,np.maximum(0,np.minimum(edge[:-2],edge[2:])-h)


@lru_cache(40)
def grid(cell,n):
    im = Image.new("RGB",(10*cell,n*cell),"#071326")
    d = ImageDraw.Draw(im)
    for y in range(n):
        for x in range(10):
            d.rounded_rectangle((x*cell+1,y*cell+1,(x+1)*cell-2,(y+1)*cell-2),
                                cell//10,fill="#0E2038" if (x+y)%2 else "#0D1E35")
    return im


def track_times(scene,length):
    """Integer boundaries, one completed placement per interval even in slow motion."""
    n = scene["frames"]-scene.get("tail",0)
    slow = scene.get("slow",1)
    if n<length+slow-1 or slow<1 or length<1:
        raise ValueError("Too few frames to show all steps")
    return [i*n//(length-1+slow) for i in range(length)]+[n]


def sample(times,i):
    k = min(len(times)-2,int(np.searchsorted(times,i,side="right"))-1)
    return k,min(1,(i-times[k]+1)/(times[k+1]-times[k]))


def stats():
    table = {(r["role"],r["metric"]):float(r["pooled_estimate"]) for r in rows(SIX/"analysis/summary.csv")
             if r["split"]=="L" and r["pooled_estimate"]}
    return table


def meta(spec,record):
    name = spec["id"]
    key = spec.get("receiver")
    if name in ("tetra","million"):
        key = 981238613 if name=="tetra" else 454643389
    if name.startswith("D") and "_" in name:
        key = int(name.split("_")[0][1:])
    title,color = MODELS.get(key,(name,TEAL))
    if name.startswith(("CNN-","AS-","DQN-")) and name.split("-")[-1].isdigit():
        method = f"{name.split('-')[0]}   /   {int(name.split('-')[-1]):,} 固定学習"
    elif key:
        point = int(name.split("_")[1].split("-")[0]) if "_" in name else 1000000
        method = f"CNN-Binary   /   {point//10000}万固定学習"
    else:
        method = {"R-A":"直接操作","R-B":"配置指定","H-B3":"手設計ルール","H-B2":"手設計ルール",
                  "recovery":"MLP-Binary","failure":"MLP-Binary","first":"学習中の探索"}.get(name,name)
    return spec.get("title",title),spec.get("color",color),method,record["seed"]


class Scene:
    def __init__(self,s):
        self.s = s
        self.data = tracks(s)
        self.n = len(self.data)
        self.style = s.get("style","play")
        self.length = s["frames"]
        self.meta = [meta(spec,catalog()[spec["id"]]) for spec,_ in self.data]
        self.gridrows = s.get("rows",20)
        if not 1<=self.gridrows<=20 or (self.n==3 and self.gridrows!=20):
            raise ValueError("Invalid viewport")
        self.times = []
        self.sounds = []
        self.ledger = []
        for j,(spec,events) in enumerate(self.data):
            count = max(len(d) for _,d in self.data) if s.get("sync") else len(events)
            clock = track_times(s,count)[:len(events)+1]
            self.times.append(clock)
            for i,e in enumerate(events):
                if not e.direct and (e.before["board"][:20-self.gridrows].any() or
                                     e.selected[0].min()<20-self.gridrows):
                    raise ValueError(f"Cropped piece {spec} {i}")
                span = clock[i+1]-clock[i]
                frame = clock[i]+max(0,int(np.ceil(span*self.threshold(e)))-1)
                if not s.get("still"):
                    self.sounds.append((frame,e.info["lines_cleared"],j))
                self.ledger.append([j,frame,e.action,e.info["placed"],e.info["score"],e.info["lines"]])
        if self.style=="chart":
            self.results = stats()
        if s.get("curve"):
            self.curve = [(int(r["point"]),float(r["pieces"])) for r in
                rows(DATA/"phase517/analysis/validation.csv") if r["method"]=="A" and r["root"]=="726215"]
        self.fields = s.get("fields",["score","lines","count","efficiency","latest","queue","skip","rank"])
        self.background = backdrop().copy()
        self.im = self.background
        self.d = ImageDraw.Draw(self.im)
        self.header()

    def threshold(self,e):
        if self.style=="split":
            return .78
        if self.s.get("sync"):
            return .72
        if e.direct:
            return .5
        return .72 if e.full else .48

    def text(self,x,y,value,size,color=INK,align="l",width=None,num=False):
        value = str(value)
        USED.update((c,num) for c in value if not c.isspace())
        glyph = mask(value,size,num)
        if width and glyph.width>width:
            glyph = mask(value,int(size*width/glyph.width)-1,num)
        x = int(x-{"l":0,"c":.5,"r":1}[align]*glyph.width)
        y = int(y-glyph.height/2)
        if x<0 or x+glyph.width>W or y<0 or y+glyph.height>H:
            raise ValueError(f"Off-screen text {value}")
        self.im.paste(color,(x,y,x+glyph.width,y+glyph.height),glyph)

    def box(self,x,y,w,h,c,r=0):
        if w>=1 and h>=1:
            self.d.rounded_rectangle((x,y,x+w-1,y+h-1),r,fill=c)

    def header(self):
        for j,(x,y) in enumerate([(0,0),(0,1),(1,1),(2,1)]):
            self.box(70+x*20,47+y*20,17,17,TEAL if j!=3 else GOLD,4)
        self.text(152,66,"BLOCK LAB",34,num=True)
        self.text(385,66,"SEASON  01",24,PALE,num=True)
        self.box(567,48,2,37,LINE)
        self.text(604,66,self.s["chapter"],32,TEAL,num=True)
        self.text(673,65,self.s["title"],36,width=917)
        self.text(1848,65,"REPLAY    /    60 FPS",22,PALE,"r",num=True)
        self.box(70,116,1780,2,LINE)
        self.box(70,928,1780,2,LINE)

    def piece(self,x,y,p,n=17):
        if not p:
            self.text(x,y,"—",25,PALE,"c")
            return
        ys,xs = np.nonzero(Engine.TETROMINOES[p-2].matrix)
        for i,j in zip(xs,ys):
            t = tile(TILES[p],n)
            self.im.paste(t,(int(x+(i-(xs.max()+xs.min()+1)/2)*n),
                             int(y+(j-(ys.max()+ys.min()+1)/2)*n)),t)

    def queue(self,x,y,obs,unit=19):
        if "queue" not in self.fields:
            return
        for dx,label in ((0,"HOLD"),(132,"NEXT")):
            self.text(x+dx,y,label,22,PALE,num=True)
        self.piece(x+40,y+57,int(obs["hold"].max()),unit)
        for j,p in enumerate(obs["next"]):
            self.piece(x+167+j*(unit*4+15),y+57,int(p),unit)

    def board(self,x,y,c,e,p,color,emphasis=True):
        n = self.gridrows
        self.im.paste(grid(c,n),(x,y))
        self.d.rounded_rectangle((x-4,y-4,x+10*c+3,y+n*c+3),6,outline=LINE,width=2)
        committed = p>=self.threshold(e)
        obs = e.after if committed else e.before
        board = obs["board"].copy()
        proposed = not e.direct and not committed and self.s.get("still")!="before"
        if e.direct:
            live = obs["active"]
            board[live!=0] = live[live!=0]
        def pos(i,j):
            return int(x+j*c),int(y+(i+n-20)*c)
        if self.s.get("well") or self.s.get("holes"):
            holes,h,w = geometry(obs["board"])
            if self.s.get("well") and max(w)>=2:
                j = int(w.argmax())
                units = int(min(w[j],n-h[j]))
                a,b = pos(20-int(h[j])-units,j)
                if units>=2:
                    self.box(a+4,b+3,c-8,units*c-6,"#124355",6)
                    self.text(a+c/2,b+c/2,units,min(c-6,32),TEAL,"c",num=True)
            if self.s.get("holes"):
                for i,j in zip(*np.nonzero(holes)):
                    if i>=20-n:
                        a,b = pos(i,j)
                        self.d.ellipse((a+.34*c,b+.34*c,a+.66*c,b+.66*c),fill=PINK)
        for i,j in zip(*np.nonzero(board)):
            if i<20-n:
                continue
            t = tile(TILES[int(board[i,j])],c)
            self.im.paste(t,pos(i,j),t)
        if not e.direct and (proposed or (committed and not e.full)):
            rr,cc,k = e.selected
            if proposed:
                for i,j in zip(rr,cc):
                    a,b = pos(i,j)
                    self.box(a+2,b+2,c-4,c-4,tint("#0B1D36",TILES[k],.34+.26*ease(p*2)),c//7)
            if proposed or emphasis:
                for i,j in zip(rr,cc):
                    a,b = pos(i,j)
                    self.d.rounded_rectangle((a+2,b+2,a+c-3,b+c-3),c//8,
                        outline=INK if emphasis else color,width=max(2,c//15))
            if proposed and self.style!="split":
                a,b = pos(rr.min(),cc.min())
                if b>y+c*.9:
                    offset = int(c*(.48-.14*sin(p*10)))
                    self.d.polygon([(a+c*.32,b-offset),(a+c*.68,b-offset),(a+c*.5,b-offset+c*.16)],fill=color)
        if proposed and e.full and p>.29:
            for i in e.full:
                a,b = pos(i,0)
                self.d.rectangle((a,b,a+10*c-1,b+c-1),outline=GOLD,width=3)
                self.box(a,b+c-5,int(10*c*ease((p-.29)/.4)),5,INK)
        return obs,e.info if committed else e.prev

    def meter(self,x,y,label,value,color=INK,w=180,size=43):
        self.text(x,y,label,23,PALE,width=w)
        self.text(x,y+59,value,size,color,width=w,num=True)

    def current(self,j,i):
        k,p = sample(self.times[j],i)
        mode = self.s.get("still")
        return self.data[j][1][k],0 if mode=="before" else 1 if mode=="after" else p

    def single(self,i):
        name,color,method,seed = self.meta[0]
        e,p = self.current(0,i)
        c = min(69,704//self.gridrows)
        x = 1430-5*c
        obs,m = self.board(x,521-self.gridrows*c//2,c,e,p,color)
        n = m["placed"]
        self.text(97,189,"次の一手" if self.style=="question" else name,51,color,width=490)
        self.text(965,192,method,26,PALE,"r",380)
        self.text(1430,153,f"下{self.gridrows}段を拡大" if self.gridrows<20 else "盤面全体",23,PALE,"c")
        if self.style=="question":
            self.text(94,355,"棒のまま？",93)
            self.text(94,500,"HOLD で交換？",77,GOLD)
            self.piece(740,354,int(obs["current"]),50)
            self.piece(740,498,int(obs["hold"].max()),50)
            self.text(97,663,"共通の盤面・操作ピース・NEXT・HOLD",34,PALE)
        else:
            if self.style=="strategy":
                self.text(98,295,f"固定  {n:,}    /    環境 {seed}",28,PALE)
                clear = e.info["lines_cleared"]
                if clear and p>.28:
                    self.text(93,419,f"{clear}行同時消去" if clear>1 else "1行消去",88,color)
                    self.text(97,557,f"実得点  +{10*clear**2} 点" if m is e.info else "金色の枠が消去対象",37)
                else:
                    self.text(93,419,"消去を見送る" if e.skipped and "skip" in self.fields else "次の配置へ",82)
                    self.text(97,557,"水色の数字は最も深い井戸の深さ",30,PALE)
            else:
                if "count" in self.fields:
                    self.text(99,301,f"固定数    /    環境 {seed}",30,PALE)
                    self.text(87,429,f"{n:,}",151,INK,width=850,num=True)
                if self.style=="hero":
                    self.box(101,563,805,10,LINE,5)
                    self.box(101,563,805*(n-999980)/20,10,color,5)
                    self.text(101,602,"耐久試験   /   最後の20固定",25,PALE)
                elif e.ranking and "rank" in self.fields:
                    self.text(100,561,"  ".join(f"{a}位  Q {v['q']:.1f}" for a,v in enumerate(e.ranking[:3],1)),28,TEAL)
            for j,(field,label,value) in enumerate(self.values(m)):
                self.meter(100+225*j,671,label,value,color if j==0 else INK,w=209)
        self.queue(99,804,obs,22)
        if "latest" in self.fields and self.style!="question":
            self.text(976,850,f"直近  {m['lines_cleared']} 行",30,PALE,"r")

    def values(self,m):
        n = m["placed"]
        return [(k,label,v) for k,label,v in (
           ("score","実得点",f"{m['score']:,}"),("lines","消去行数",f"{m['lines']:,}"),
           ("efficiency","点 / 100固定",f"{100*m['score']/n:,.2f}" if n else "-")) if k in self.fields]

    def multi(self,i):
        early = self.style=="early"
        for j,(name,color,method,seed) in enumerate(self.meta):
            x = 85+600*j
            e,p = self.current(j,i)
            if j:
                self.box(x-25,169,2,700,LINE)
            self.text(x,179,name,42,color,width=334)
            self.text(x+546,183,f"環境 {seed}",23,PALE,"r")
            obs,m = self.board(x,242,30,e,p,color)
            left = x+332
            if "count" in self.fields:
                self.meter(left,263,"固定数",f"{m['placed']:,}",color)
            for k,(_,label,value) in enumerate(self.values(m)):
                self.meter(left,379+k*103,label,value,w=205,size=35)
            if m["end_reason"]=="top_out":
                self.text(left,744,"ゲーム終了",34,PINK)
            elif early:
                self.text(left,744,method,27,PALE,width=185)
            elif e.skipped and "skip" in self.fields:
                self.text(left,744,"消去見送り",27,GOLD)
            elif "latest" in self.fields:
                self.text(left,744,f"直近  {m['lines_cleared']} 行",26,PALE)
            if self.s.get("curve"):
                self.text(left,792,"検証平均固定数",19,PALE)
                a = [(left+int(194*v/1e6),870-int(47*y/1000)) for v,y in self.curve]
                self.d.line(a,LINE,width=4)
                stamp = int(self.data[j][0]["id"].split("-")[1])
                seq = [pt for pt,(v,_) in zip(a,self.curve) if v<=stamp]
                self.d.line(seq,color,width=4)
                xx,yy = seq[-1]
                self.d.ellipse((xx-7,yy-7,xx+7,yy+7),fill=color)
            elif early:
                self.text(left,833,"●  空洞",26,PINK)
        self.text(960,895,"別々の記録を同じ尺で再生   /   赤い点は空洞" if early else
                  "CNN-Binary    /    固定番号で同期    /    検証曲線は学習0〜100万固定、上限1,000個",23,PALE,"c")

    def duo(self,i):
        values = []
        for j,(name,color,method,seed) in enumerate(self.meta):
            x = 96+j*906
            e,p = self.current(j,i)
            c = min(48,505//self.gridrows)
            obs,m = self.board(x,270,c,e,p,color)
            values.append(m["score"])
            self.text(x,188,name,46,color,width=465)
            self.text(x+809,189,f"環境 {seed}",26,PALE,"r")
            if self.gridrows<20:
                self.text(x,232,f"下{self.gridrows}段を拡大",21,PALE)
            for k,(_,label,value) in enumerate(self.values(m)):
                self.meter(x+509,287+k*117,label,value,color if not k else INK,w=296,size=50)
            if "count" in self.fields:
                self.text(x+509,670,f"固定   {m['placed']:,}",31,width=263)
            if "latest" in self.fields:
                self.text(x+509,732,f"直近   {m['lines_cleared']} 行",28,PALE)
            self.queue(x,794,obs,17)
            if e.ranking and "rank" in self.fields:
                self.text(x+807,836,f"1位  Q {e.ranking[0]['q']:.1f}",27,color,"r")
            elif e.skipped and "skip" in self.fields:
                self.text(x+807,836,"消去見送り",26,GOLD,"r")
        self.box(953,170,2,711,LINE)
        if "score" in self.fields:
            self.text(960,895,f"現在の累計得点差（右 − 左）   {values[1]-values[0]:+,} 点",24,PALE,"c")

    def five(self,i):
        u = i/self.length
        for j,(name,color,method,seed) in enumerate(self.meta):
            e,p = self.current(j,i)
            x = 84+356*j
            focus = (u<.245 or (.245<=u<.5 and e.action<40) or
                     (.5<=u<.75 and e.action>=40) or u>=.75)
            self.box(x,157,324,6,color if focus else LINE,3)
            self.text(x+162,219,name,39,color,"c",320)
            c = min(32,364//self.gridrows)
            self.board(x+162-c*5,304,c,e,p,color,focus)
            k = e.selected[2] if not e.direct else int(e.before["current"])
            self.text(x+162,652,("HOLD   /   " if not e.direct and e.action>=40 else "そのまま   /   ")+LETTERS[k],31,
                      INK if focus else PALE,"c")
            label = f"配置 ID   {e.action:02d}"
            if self.style=="split" and .25<=u<.75:
                col = e.action%10+1
                label = f"{col} 列目" if e.action<40 else f"{col}・{col+1} 列目"
            self.text(x+162,723,label,28,color,"c")
            if self.style=="split" and focus:
                self.box(x,604,320,5,LINE)
                self.box(x,604,320*ease((u*4)%1),5,color)
                a = min(e.selected[1])
                b = max(e.selected[1])
                mid = int(x+2+c*(a+b+1)/2)
                v = round(253+6*sin(u*16*pi))
                self.d.polygon([(mid-11,v),(mid+11,v),(mid,v+13)],fill=color)
            if e.ranking and "rank" in self.fields:
                for m,r in enumerate(e.ranking[:2]):
                    self.text(x+162,790+49*m,f"{m+1}位    Q  {r['q']:,.2f}",26,INK if not m else PALE,"c")
        if self.style=="split":
            self.text(960,893,"456,037 個目    /    下9段    /    枠は選択位置    /    Q は保存された候補評価値",24,PALE,"c")

    def chart(self,i):
        for j,(key,title,c) in enumerate([("H-B3","手設計  H-B3","#7FB6FF"),("final","CNN-Binary",TEAL)]):
            x = 106+j*900
            self.text(x,221,title,43,c)
            self.text(x,358,f"{self.results[key,'points100']:.2f}",124,num=True)
            self.text(x+461,392,"点 / 100固定",32,PALE)
            self.box(x,468,755,18,LINE,8)
            self.box(x,468,755*ease(i/84)*self.results[key,"points100"]/900,18,c,8)
            self.text(x,595,"同時に消した行数の内訳",30,PALE)
            for a in range(4):
                k = self.results[key,f"share{a+1}"]
                top = 656+a*59
                self.text(x,top,f"{a+1} 行",26)
                self.box(x+90,top-9,503,18,LINE,4)
                self.box(x+90,top-9,503*k*ease((i-a*9)/82),18,c,4)
                self.text(x+755,top,f"{k:.2%}",32,c if k>.5 else INK,"r",num=True)
        self.text(1808,221,"約 1.91 倍",47,GOLD,"r")
        self.text(960,895,"独立 L 評価   /   50 環境、上限 10,000 固定   /   CNN は 5 モデルの平均",24,PALE,"c")

    def credits(self,i):
        self.text(104,239,"累計学習固定数",43,TEAL)
        self.text(88,419,"335,000,000",166,INK,num=True,width=1380)
        for j,(x,tag,value) in enumerate([(110,"新規学習ラン","215"),(756,"100万固定耐久試験   /   CNN-Binary 完走","25 / 25")]):
            self.box(x,597,520 if not j else 993,3,LINE)
            self.text(x,664,tag,34,PALE)
            self.text(x,782,value,106,GOLD if j else TEAL,num=True)
        for j in range(25):
            k = ease((i-18-j*6)/35)
            self.box(1370+j%5*79,187+j//5*79,65,65,tint(LINE,TEAL,k),12)

    def frame(self,i):
        if not 0<=i<self.length:
            raise IndexError(i)
        self.im = self.background.copy()
        self.d = ImageDraw.Draw(self.im)
        if self.style=="chart":
            self.chart(i)
        elif self.style=="credits":
            self.credits(i)
        else:
            {1:self.single,2:self.duo,3:self.multi,5:self.five}[self.n](i)
        active = [z for z in self.s.get("captions",[]) if z["at"]<=i<z.get("end",self.length)]
        if active:
            cap = active[-1]
            t = ease((i-cap["at"]+2)/12)
            self.text(960,995+round(10*(1-t)),cap[self.s.get("language","ja")],48,
                      tint("#65788D",INK,t),"c",1735)
        # Elapsed chapter ruler. A moving marker remains visible in explanation holds.
        w = round((i+1)*1780/self.length)
        self.box(70,927,w,4,TEAL)
        self.box(65+w,924,10,10,INK,5)
        fade = self.s.get("fade",12)
        if fade and min(i+1,self.length-i)<fade:
            self.im = Image.blend(Image.new("RGB",VIDEO_SIZE,"#060F20"),self.im,
                                  ease(min(i+1,self.length-i)/fade))
        return self.im

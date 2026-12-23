"""1080p scoreboard. Compose cached sprites directly on the BT.709 planes."""
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw

from .endurance_source import FPS, THEMES
from .film_draw import font, tile, tint, INK, PALE, GOLD, TILES, grid, backdrop
from .baselines import SPAWN_CELLS

PANEL = "#10213A"
LINE = "#27415D"
DARK = "#09172B"
KINDS = ("SINGLE","DOUBLE","TRIPLE","QUAD")


def label(im,x,y,text,size,color=INK,jp=False,align="left",limit=1920):
    draw = ImageDraw.Draw(im)
    while True:
        face = font(size,not jp)
        l,u,r,b = face.getbbox(text)
        if r-l<=limit:
            break
        size -= 1
    x -= {"left":0,"center":(r-l)//2,"right":r-l}[align]
    y -= (b-u)//2
    if min(x,y)<0 or x+r-l>im.width or y+b-u>im.height:
        raise ValueError((text,x,y,im.size))
    draw.text((x-l,y-u),text,font=face,fill=color)


def panel(im,x,y,w,h,fill=PANEL,edge=None,r=20):
    ImageDraw.Draw(im).rounded_rectangle((x,y,x+w-1,y+h-1),r,fill,edge,width=2)


def planar(im):
    import av
    f = av.VideoFrame.from_image(im).reformat(format="yuv420p",dst_colorspace="ITU709")
    return f.to_ndarray().ravel()


def planes(data,w,h):
    n = w*h
    return (data[:n].reshape(h,w),data[n:n+n//4].reshape(h//2,w//2),
            data[n+n//4:].reshape(h//2,w//2))


def sprite(im):
    return planes(planar(im),*im.size)


@lru_cache(512)
def number(ch,size,color,bg):
    w = 2*round(size*(.15 if ch in ",.:" else .31))
    im = Image.new("RGB",(w,size+8),bg)
    label(im,w//2,im.height//2+(int(size*.32) if ch in ",." else 0),
          ch,size,color,align="center",limit=w-2)
    return sprite(im)


@lru_cache(280)
def block(piece,n,phase=0):
    base = "#0C1E36"
    im = Image.new("RGB",(n,n),base)
    if not piece:
        return sprite(grid(n,1).crop((0,0,n,n)))
    c = TILES[piece]
    if phase<0:
        p = -phase
        ImageDraw.Draw(im).rounded_rectangle((2,2,n-3,n-3),n//7,
            tint(base,c,.18+.04*p),tint(c,INK,.30+.09*p),max(2,n//14))
    else:
        color = c if not phase else "#%02x%02x%02x"%tint(c,INK,phase*.085)
        t = tile(color,n)
        im.paste(t,(0,0),t)
    return sprite(im)


@lru_cache(200)
def miniature(k,n,w,h,highlight=False):
    im = Image.new("RGB",(w,h),PANEL)
    if k:
        y,x = SPAWN_CELLS[k-2][0]
        y = y-y.min()
        t = tile(TILES[k],n)
        for a,b in zip(x,y):
            im.paste(t,((w-(x.max()+1)*n)//2+a*n,(h-(y.max()+1)*n)//2+b*n),t)
    else:
        label(im,w//2,h//2,"–",30,PALE,align="center")
    if highlight:
        panel(im,0,h-6,w,5,GOLD,r=2)
    return sprite(im)


@lru_cache(84)
def cue(n,w,color):
    im = Image.new("RGB",(w,72),PANEL)
    if n:
        label(im,0,36,KINDS[n-1],min(42,w//8),GOLD if n>=3 else color)
        label(im,w,36,f"+{10*n*n}",min(42,w//8),INK,align="right")
    return sprite(im)


def timecode(seconds):
    minutes,s = divmod(seconds,60)
    return f"{minutes//60:02}:{minutes%60:02}:{s:02}" if minutes>=60 else f"{minutes:02}:{s:02}"


def layout(count,j):
    # board x/y, cell, results x/width, queue x/width
    if count==1:
        return 710,24,50,140,496,1284,496
    if count==2:
        return (300 if not j else 1140),28,48,(24 if not j else 1640),256,(800 if not j else 976),144
    return 54+384*j,108,28,18+384*j,348,18+384*j,348


class Screen:
    def __init__(self,c,ids):
        self.ids = ids
        self.c = c
        self.n = len(ids)
        self.step = FPS//c["locks_per_second"]
        self.positions = [layout(self.n,j) for j in range(self.n)]
        im = backdrop().copy()
        self.queues = []
        for j,root in enumerate(ids):
            name,color = THEMES[root]
            bx,by,k,x,w,q,v = self.positions[j]
            panel(im,bx-6,by-6,k*10+12,k*20+12,DARK,tint(color,DARK,.42),10)
            empty = grid(k,1).crop((0,0,k,k))
            for a in range(10):
                for b in range(20):
                    im.paste(empty,(bx+a*k,by+b*k))
            self.static(im,j,name,color)
        if self.n==1:
            self.clock = (1284,686,496,338)
        elif self.n==2:
            self.clock = (800,714,320,274)
        else:
            self.clock = (16,1000,1888,58)
        x,y,w,h = self.clock
        panel(im,x,y,w,h)
        if self.n==5:
            label(im,x+24,y+29,"固定数",22,PALE,True)
            label(im,x+1140,y+29,"経過時間",22,PALE,True)
            self.rail = (600,1028,500)
        else:
            pad = 32 if self.n==1 else 20
            label(im,x+pad,y+38,"固定数",24,PALE,True)
            label(im,x+w-pad,y+38,f'/ {c["end"]:,}',30,PALE,limit=w-130,align="right")
            label(im,x+pad,y+h-54,"経過時間",22,PALE,True)
            if self.n==2:
                label(im,x+pad,y+146,"得点差",22,PALE,True)
            self.rail = (x+pad,y+h-92,w-2*pad)
        panel(im,24,1062,1872,8,LINE,r=4)
        self.raw = planar(im)
        self.p = planes(self.raw,1920,1080)

    def static(self,im,j,name,color):
        bx,by,k,x,w,q,v = self.positions[j]
        if self.n==5:
            label(im,x+w//2,50,name,34,color,True,"center")
            panel(im,x,690,w,298)
            for i,s in enumerate(("HOLD","NOW","NEXT")):
                label(im,x+34+i*56,710,s,16,PALE,align="center")
            self.queues.append([(x+6+i*56,728,12,56,34) for i in range(6)])
            for i,s in enumerate(("得点","行","点/100固定")):
                label(im,x+[12,140,206][i],784,s,16,PALE,True)
            for i,s in enumerate(KINDS):
                label(im,x+12+84*i,850,s,16,color)
            return
        solo = self.n==1
        d = 32 if solo else 18
        panel(im,x,28,w,490)
        panel(im,x,538,w,450)
        panel(im,x+d,62,44,7,color,r=3)
        label(im,x+d+58,66,"PLAYER  0"+str(j+1),21,color)
        label(im,x+d,128,name,50 if solo else 34,INK,True,limit=w-2*d)
        for i,s in enumerate(("得点","消去行数","点 / 100固定")):
            label(im,x+d,[208,338,436][i],s,24 if solo else 21,PALE,True)
        label(im,x+d,582,"消去回数",26 if solo else 22,INK,True)
        for i,s in enumerate(KINDS):
            y = 652+64*i
            for z in range(i+1):
                panel(im,x+d,y+7-z*6,20,4,color,r=2)
            label(im,x+d+34,y,s,30 if solo else 21,PALE)
        panel(im,x+d,886,w-2*d,2,LINE,r=0)
        if solo:
            for i,s in enumerate(("HOLD","NOW")):
                left = q+i*258
                panel(im,left,28,238,256)
                label(im,left+119,76,s,30,PALE,align="center")
            panel(im,q,308,v,354)
            label(im,q+32,356,"NEXT",30,PALE)
            places = [(q+18+i*258,116,42,202,130) for i in range(2)]
            for i in range(4):
                a,b = q+26+(i%2)*230,410+(i//2)*122
                label(im,a,b+42,str(i+1),24,PALE)
                places.append((a+24,b,36,172,90))
        else:
            places = []
            for i,s in enumerate(("HOLD","NOW","NEXT")):
                y = 28+i*144
                panel(im,q,y,v,130 if i<2 else 380)
                label(im,q+72,y+30,s,24,PALE,align="center")
                if i<2:
                    places.append((q+8,y+50,26,128,68))
            places += [(q+8,374+78*i,24,128,68) for i in range(4)]
        self.queues.append(places)

    def put(self,x,y,data):
        for p,s in zip(self.p,data):
            h,w = s.shape
            p[y:y+h,x:x+w] = s
            if p is self.p[0]:
                x //= 2
                y //= 2

    def num(self,x,y,w,text,size,color=INK,right=False):
        self.erase(x,y-size//2-4,w,size+8)
        chars = [number(ch,size,color,PANEL) for ch in text]
        length = sum(v[0].shape[1] for v in chars)
        if length>w:
            return self.num(x,y,w,text,size-2,color,right)
        if right:
            x += w-length
        for ch in chars:
            self.put(x,y-size//2-4,ch)
            x += ch[0].shape[1]

    def erase(self,x,y,w,h):
        for i,p in enumerate(self.p):
            p[y:y+h,x:x+w] = BG[i]
            if i==0:
                x,y,w,h = x//2,y//2,w//2,h//2

    def metrics(self,j,i,r,swap=False):
        _,_,_,x,w,_,_ = self.positions[j]
        color = THEMES[self.ids[j]][1]
        for t,(a,b,n,u,v) in enumerate(self.queues[j]):
            self.put(a,b,miniature(int(r["queue"][t]),n,u,v,t==0 and swap))
        score = f'{r["score"]:,}'
        lines = f'{r["lines"]:,}'
        eff = f'{100*int(r["score"])/max(i,1):.1f}'
        if self.n==5:
            self.num(x+12,816,122,score,26,color)
            self.num(x+140,816,64,lines,22)
            self.num(x+206,816,126,eff,24)
            for t,count in enumerate(r["counts"]):
                self.num(x+12+t*84,882,78,str(count),20)
        else:
            solo = self.n==1
            d = 32 if solo else 18
            for y,s,f in ((270,score,80 if solo else 58),(386,lines,50),(482,eff,46)):
                self.num(x+d,y,w-2*d,s,f,color if y==270 else INK)
            for t,count in enumerate(r["counts"]):
                self.num(x+w//2+14,652+64*t,w//2-d-14,f"{count:,}",36 if solo else 30,
                         right=True)
        self.message(j,0)

    def message(self,j,n):
        _,_,_,x,w,_,_ = self.positions[j]
        d = 32 if self.n==1 else 18
        self.put(x+d,906,cue(n,w-2*d,THEMES[self.ids[j]][1]))

    def counters(self,i,rows,seconds):
        x,y,w,h = self.clock
        if self.n==5:
            self.num(x+130,1030,440,f'{i:,}  /  {self.c["end"]:,}',30)
            self.num(x+1290,1030,560,timecode(seconds),30)
        else:
            solo = self.n==1
            pad = 32 if solo else 20
            self.num(x+pad,y+(136 if solo else 92),w-2*pad,f"{i:,}",90 if solo else 54)
            self.num(x+122,y+h-54,w-122-pad,timecode(seconds),44 if solo else 32,right=True)
            if self.n==2:
                gap = int(rows[0]["score"])-int(rows[1]["score"])
                color = THEMES[self.ids[int(gap<0)]][1] if gap else INK
                self.num(x+100,y+146,w-120,f"{abs(gap):,}",36,color,True)

    def clockwork(self,frame):
        # A continuous four-second sweep makes individual frames identifiable.
        x,y,w = self.rail
        offset = sweep(frame,w)
        self.p[0][y:y+6,x:x+w] = 66
        self.p[0][y:y+6,x+offset:x+offset+12] = 202
        width = round(1872*(frame+1)/((self.c["end"]-self.c["start"]+1)*self.step))
        self.p[0][1062:1070,24:24+width] = 191

    def frames(self,tracks,start,end):
        for j,track in enumerate(tracks):
            bx,by,k,*_ = self.positions[j]
            board = track[start-1]["board"]
            for y,x in zip(*np.nonzero(board)):
                self.put(bx+int(x)*k,by+int(y)*k,block(int(board[y,x]),k))
        for i in range(start,end+1):
            prev = [t[i-1] for t in tracks]
            rows = [t[i] for t in tracks]
            at = (i-self.c["start"])*self.step
            self.counters(i-1,prev,at//FPS)
            moves = []
            for j,(r,p) in enumerate(zip(rows,prev)):
                self.metrics(j,i-1,p,r["action"]>=40)
                bx,by,k,*_ = self.positions[j]
                y,x = r["cells"].T
                temp = p["board"].copy()
                temp[y,x] = r["piece"]
                full = np.flatnonzero(temp.all(axis=1))
                if len(full)!=r["clear"]:
                    raise ValueError("Clear mismatch")
                changed = (temp!=r["board"])
                changed[y,x] = True
                changed[full] = True
                place = [(bx+int(a)*k,by+int(b)*k,int(r["piece"])) for b,a in r["cells"]]
                glow = [(bx+a*k,by+int(b)*k,int(temp[b,a])) for b in full for a in range(10)]
                after = [(bx+int(a)*k,by+int(b)*k,int(r["board"][b,a]))
                         for b,a in zip(*np.nonzero(changed))]
                moves.append((k,place,glow,after))
            lock = self.step//3
            settle = 2*self.step//3
            for f in range(self.step):
                if f==lock:
                    self.counters(i,rows,at//FPS)
                for j,(k,place,glow,after) in enumerate(moves):
                    if f==lock:
                        self.metrics(j,i,rows[j])
                        self.message(j,int(rows[j]["clear"]))
                    if f<settle:
                        phase = -1-3*f//lock if f<lock else 5-4*(f-lock)//(settle-lock)
                        for a,b,piece in place:
                            self.put(a,b,block(piece,k,phase))
                        if f>=lock:
                            for a,b,piece in glow:
                                self.put(a,b,block(piece,k,6+(f-lock)*4//(settle-lock)))
                    elif f==settle:
                        for a,b,piece in after:
                            self.put(a,b,block(piece,k))
                self.clockwork(at+f)
                yield self.raw


def sweep(frame,width):
    return round(abs((frame+120)%240-120)*(width-12)/120)


# BT.709 studio range for the panel fill
BG = (43,141,120)

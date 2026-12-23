"""Bookends and thumbnail from measured results and real settled positions."""
import numpy as np
from PIL import Image, ImageDraw

from .endurance_draw import (label, panel, tile, backdrop, tint, PANEL, PALE, GOLD,
                             DARK, INK, KINDS, TILES)
from .endurance_source import THEMES


def opening(c,ids,tracks,thumbnail=False):
    im = backdrop().copy()
    draw = ImageDraw.Draw(im)
    colors = [THEMES[r][1] for r in ids]
    for j,t in enumerate((tracks[0],tracks[-1])):
        color = colors[-1 if j else 0]
        # Side crops of the actual highest recorded stack. No synthetic moves.
        pos = int(np.argmax(t["peak"][c["start"]:c["end"]+1]))+c["start"]
        board = t[pos]["board"]
        k = 92
        for row,col in zip(*np.nonzero(board)):
            x = int(col)*k-644 if not j else 1644+int(col)*k
            y = 1080-(20-int(row))*k
            if x+k<=0 or x>=1920:
                continue
            a = (1-abs(x+k/2-960)/960)
            s = .06+.74*a if thumbnail else .32+.83*a
            shade = tint(TILES[board[row,col]],DARK,s)
            piece = tile("#%02x%02x%02x"%shade,k)
            im.paste(piece,(x,y),piece)
        draw.line((530+j*690,120,700+j*690,120),color,5)
    label(im,960,120,"AI   /   ENDURANCE",38,PALE,align="center")
    if len(ids)==2:
        for j,r in enumerate(ids):
            label(im,866 if not j else 1054,288,THEMES[r][0],74,colors[j],True,
                  "left" if j else "right",550)
        label(im,960,288,"VS",68,GOLD,align="center")
    else:
        label(im,960,282,"  /  ".join(THEMES[r][0] for r in ids),112,colors[0],True,"center",1220)
    locks = c["end"]-c["start"]+1
    label(im,1172,518,f"{locks:,}",290,INK,align="right",limit=808)
    label(im,1434,546,"固定",110,INK,True,"right")
    label(im,960,732,"ノーカットチャレンジ",84 if thumbnail else 76,GOLD,True,"center")
    panel(im,470,868,980,104,PANEL)
    label(im,960,920,"学習量 100万固定　 /　教師データなし",43,INK,True,"center")
    return im


def closing(c,ids,tracks):
    im = backdrop().copy()
    n = len(ids)
    title = f'{c["end"]:,} 固定で計測終了'
    label(im,960,94,title,76,INK,True,"center")
    label(im,960,198,"全区間を完走しました" if c["start"]>1 else "チャレンジ完走",
          44,GOLD,True,"center")
    w = {1:1040,2:812,5:352}[n]
    for j,(t,root) in enumerate(zip(tracks,ids)):
        x = (1920-n*(w+20)+20)//2+j*(w+20)
        y = 274
        name,color = THEMES[root]
        r = t[c["end"]]
        small = n==5
        pad = 18 if small else 56
        panel(im,x,y,w,650,PANEL)
        panel(im,x+pad,y+117,w-2*pad,3,color,r=1)
        label(im,x+w//2,y+60,name,38 if small else 52,color,True,"center",w-36)
        for k,(s,v) in enumerate(zip(("最終得点","消去行数","点 / 100固定","最高盤面高"),
                (f'{r["score"]:,}',f'{r["lines"]:,}',f'{100*int(r["score"])/c["end"]:,.2f}',
                 f'{r["peak"]} 段'))):
            mid = y+176+k*86
            label(im,x+pad,mid,s,19 if small else 34,PALE,True)
            label(im,x+w-pad,mid,v,32 if small else 56,color if not k else INK,
                  k==3,"right",w//2-pad)
        panel(im,x+pad,y+478,w-2*pad,2,DARK,r=0)
        for k,count in enumerate(r["counts"]):
            cx = x+w*(2*k+1)//8
            label(im,cx,y+528,KINDS[k],18 if small else 28,PALE,align="center")
            label(im,cx,y+590,f"{count:,}",24 if small else 42,color,align="center",limit=w//4-6)
    if c["start"]==1:
        text = "規定の固定数に到達したため、ここで記録の再生を終了します。"
    else:
        text = f'{c["start"]:,} 〜 {c["end"]:,} 固定を再生しました。成績はゲーム開始からの累計です。'
    label(im,960,1002,text,32,PALE,True,"center")
    return im

"""Build templates/badges.npz: one badge template per digit and colour, learned
from the frames in labels/sand_test.json. Needs data/crops/btmpl.npz from a first pass; the
result is committed, so this is a record of how it was made.
"""
import numpy as np,json,sys,cv2;sys.path.insert(0,'.')
from PIL import Image
import label
z=np.load("data/crops/btmpl.npz");T=json.load(open("labels/sand_test.json"));F=list(T);D="sessions/20261211-005658/"
C=lambda f:label.model_crop(np.asarray(Image.open(D+f).convert("RGB"))).astype(np.float32)
fr=[C(f) for f in F]
# exemplar (frame, x, y, colour) per digit
ex={4:("red",0,444,340),5:("red",25,1230-1136,335+60),3:("blue",30,1797-1704,204+60),6:("blue",47,134,218)}
def refine(col,t,n=25):
    g=[]
    for c in fr:
        m=cv2.matchTemplate(c,t.astype(np.float32),cv2.TM_CCOEFF_NORMED)
        while m.max()>.80:
            y,x=np.unravel_index(int(m.argmax()),m.shape);g.append((m[y,x],c[y:y+20,x:x+20].copy()));m[max(0,y-8):y+8,max(0,x-8):x+8]=-1
    g.sort(key=lambda q:-q[0]);print(col,len(g));return np.mean([q[1] for q in g[:n]],0)
t={d:(col,refine(col,fr[i][y-10:y+10,x-10:x+10])) for d,(col,i,x,y) in ex.items()}
ch={"red":1,"blue":0};glyph={}
for d,(col,im) in t.items():
    k=im[...,ch[col]];inner=np.zeros((20,20),bool);inner[3:17,3:17]=1
    glyph[d]=np.clip((k-95)/(235-95),0,1)*inner
base={}
for col in ("red","blue"):
    ims=[im for c,im in t.values() if c==col];ims=np.array(ims);al=np.array([glyph[d] for d,(c,_) in t.items() if c==col])
    w=(1-al)**3+1e-3;b=(ims*w[...,None]).sum(0)/w.sum(0)[...,None]
    cov=al.min(0)>.5;b[cov]=np.median(b[5:15,5:15][~cov[5:15,5:15]],0);base[col]=b
out={}
for col in base:
    for d in glyph:
        out[f"{col}_{d}"]=(t[d][1] if t[d][0]==col else base[col]*(1-glyph[d][...,None])+252*glyph[d][...,None]).astype(np.uint8)
np.savez("templates/badges.npz",**out)
s=np.concatenate([np.concatenate([cv2.resize(out[f"{c}_{d}"],(80,80)) for d in (3,4,5,6)],1) for c in base]);Image.fromarray(s).save("data/crops/bd.png")

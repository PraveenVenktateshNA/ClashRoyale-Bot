"""Group the harvested crops so a person can label 200 groups, not 14,500 crops.
Draws montages to data/crops/clus*.jpg; names go in labels/crop_clusters.json.
New groups get new numbers, so relabel after re-running.
"""
import json,sys;sys.path.insert(0,'.')
import numpy as np,torch
from PIL import Image,ImageDraw
import label,pathlib
H="data/crops/";rows=json.load(open(H+"rows.json"));X=np.load(H+"feats.npy");X/=np.linalg.norm(X,axis=1,keepdims=True)
K=200;rng=np.random.default_rng(0);x=torch.tensor(X).to("mps")
c=x[rng.choice(len(X),K,replace=False)]
for _ in range(40):
    a=(x@c.T).argmax(1);n=torch.zeros_like(c).index_add_(0,a,x);c=n/(n.norm(dim=1,keepdim=True)+1e-6)
a=(x@c.T).argmax(1).cpu().numpy();np.save(H+"clus.npy",a)
order=sorted(range(K),key=lambda k:-(a==k).sum())
import collections
need={};N=12
for k in order:
    ix=np.flatnonzero(a==k);need[k]=rng.permutation(ix)[:N]
byf=collections.defaultdict(list)
for k,v in need.items():
    for j,i in enumerate(v):byf[(rows[i]["s"],rows[i]["f"])].append((k,j,i))
T={}
for (s,f),v in byf.items():
    im=Image.fromarray(label.model_crop(np.asarray(Image.open(f"sessions/{s}/{f}").convert("RGB"))))
    for k,j,i in v:
        b=rows[i]["box"];cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2;r=max(b[2]-b[0],b[3]-b[1])/2*1.25+4
        T[(k,j)]=im.crop((int(cx-r),int(cy-r),int(cx+r),int(cy+r))).resize((66,66))
for pg in range(5):
    s=Image.new("RGB",(2*(N*68+70),20*70));d=ImageDraw.Draw(s)
    for q,k in enumerate(order[pg*40:pg*40+40]):
        x0=(q//20)*(N*68+70);y0=q%20*70
        d.text((x0+2,y0+10),f"#{k}",fill=(255,255,0));d.text((x0+2,y0+26),f"n{(a==k).sum()}",fill=(200,200,200))
        tm=np.mean([rows[i]["team"]==-1 for i in np.flatnonzero(a==k)]);d.text((x0+2,y0+42),f"e{tm:.0%}",fill=(255,120,120))
        for j in range(len(need[k])):s.paste(T[(k,j)],(x0+60+j*68,y0+2))
    s.save(f"data/crops/clus{pg}.jpg",quality=88)

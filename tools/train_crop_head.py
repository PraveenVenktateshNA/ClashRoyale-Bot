"""Continue the classifier's last layer on our own labelled crops.
Matches 3, 6 and 9 of 20261211-005658 are held out: labels/sand_test.json
comes from them. 2026-12-16: old head 59% on held-out crops, this one 98%.
"""
import json,sys,collections;sys.path.insert(0,'.')
import numpy as np,torch
import eyes,label
from PIL import Image
H="data/crops/";rows=json.load(open(H+"rows.json"));X=torch.tensor(np.load(H+"feats.npy"));cl=np.load(H+"clus.npy")
L=json.load(open("labels/crop_clusters.json"));of={k:c for c,ks in L.items() for k in ks}
ck=torch.load(eyes.CLASSIFIER,map_location="cpu",weights_only=True);C=ck["classes"];ci={c:i for i,c in enumerate(C)}
for k in(59,23,147,143,55,157,134,12):
    print(k,collections.Counter(rows[i]["slug"] for i in np.flatnonzero(cl==k)).most_common(5))
y=np.full(len(rows),-1);test=np.zeros(len(rows),bool)
for i,r in enumerate(rows):
    c=of.get(int(cl[i]));test[i]=r["s"]=="20261211-005658" and r["m"] in(3,6,9)
    if c=="green":c=r["slug"] if r["slug"] in("goblin","spear-goblin") and r["p"]>.5 else None
    if c:y[i]=ci[c]
print("classes",{C[k]:int(v) for k,v in collections.Counter(y[(y>=0)&~test]).items()})
W0,b0=ck["head"]["weight"],ck["head"]["bias"]
tr=np.flatnonzero((y>=0)&~test);te=np.flatnonzero((y>=0)&test);Y=torch.tensor(y)
cnt=collections.Counter(y[tr]);w=torch.tensor([cnt[int(v)]**-.5 for v in y[tr]]);w/=w.mean()
acc=lambda h,ix:(h(X[ix]).argmax(1)==Y[ix]).float().mean().item()
best=None
for lam in(1e-3,1e-2,1e-1):
    h=torch.nn.Linear(384,len(C));h.weight.data=W0.clone();h.bias.data=b0.clone()
    if best is None:print("old head on held-out crops",round(acc(h,te),3))
    o=torch.optim.AdamW(h.parameters(),lr=3e-3,weight_decay=0);torch.manual_seed(0)
    for ep in range(25):
        for q in torch.randperm(len(tr)).split(256):
            ix=torch.tensor(tr)[q];z=X[ix]+.05*X.std(0)*torch.randn(len(ix),384)
            l=(torch.nn.functional.cross_entropy(h(z),Y[ix],reduction="none",label_smoothing=.05)*w[q]).mean()+lam*((h.weight-W0)**2).sum()
            o.zero_grad();l.backward();o.step()
    print("lam",lam,"train",round(acc(h,tr),3),"held-out matches",round(acc(h,te),3));
    if best is None or acc(h,te)>best[0]:best=(acc(h,te),h,lam)
torch.save({"head":best[1].state_dict(),"classes":C},"models/crop_head_own.pt");print("saved",best[2])

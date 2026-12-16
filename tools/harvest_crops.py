"""Cut out every unit both detectors find in our recordings, with classifier
features. Output: data/crops/rows.json and feats.npy.

    python tools/harvest_crops.py data/crops
"""
import sys,json,pathlib,time;sys.path.insert(0,'.')
import numpy as np
from PIL import Image
import eyes,label,detect
out=pathlib.Path(sys.argv[1]);out.mkdir(exist_ok=True)
E=eyes.Eyes();rows=[];feats=[];t0=time.time()
for sess in ("20261211-005658","20261210-234903"):
    S=pathlib.Path("sessions")/sess;n=0;last=-9;cur=None
    for l in open(S/"log.jsonl"):
        e=json.loads(l)
        if e["kind"]=="match_start":n=e["n"];last=-9
        if e["kind"]=="match_end":n=0
        if e["kind"]!="reading" or not n or not e["frame"] or e["t"]-last<.75 or e["t"]<4:continue
        last=e["t"]
        c=label.model_crop(np.asarray(Image.open(S/e["frame"]).convert("RGB")))
        f=E.find(c)
        if not f:continue
        with E.classifier.torch.no_grad():
            z=E.classifier.features(c,[x["box"] for x in f]);p=E.classifier.torch.softmax(E.classifier.head(z),1).cpu().numpy();z=z.cpu().numpy()
        for x,q,zz in zip(f,p,z):
            rows.append({"s":sess,"m":n,"t":e["t"],"f":e["frame"],"box":[round(v,1) for v in x["box"]],"found":round(x["found"],3),"votes":[(a,round(b,2)) for a,b in x["votes"]],"slug":E.classifier.classes[int(q.argmax())],"p":round(float(q.max()),3),"team":detect.team_by_badge(c,x["box"])});feats.append(zz)
    print(sess,len(rows),round(time.time()-t0),flush=True)
json.dump(rows,open(out/"rows.json","w"));np.save(out/"feats.npy",np.array(feats,np.float32))

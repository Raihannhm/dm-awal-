import hashlib, pandas as pd
from pathlib import Path
def md5(p):
    h=hashlib.md5()
    with open(p,"rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()
an=Path("animals"); amap={}
for d in an.iterdir():
    if not d.is_dir(): continue
    for p in d.iterdir():
        if p.is_file(): amap.setdefault(md5(p), d.name)
print("animals files hashed, unique md5",len(amap))
meta=pd.read_pickle("outputs/cache/meta.pkl"); test=meta[meta.split=="test"]
train=meta[meta.split=="train"]
nmap=0; sample=[]
for i,r in test.iterrows():
    m=md5(r["path"])
    if m in amap:
        nmap+=1
        if len(sample)<5: sample.append((r["image_id"],amap[m]))
print("test mapped",nmap,"of",len(test))
print(sample)
# how many test md5 in train md5
trainset=set(train.md5) if "md5" in train else set()
print("test md5 also in train", sum(1 for i,r in test.iterrows() if r["md5"] in trainset))

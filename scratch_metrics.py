import json, numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster, cophenet
from scipy.spatial.distance import pdist
from sklearn.metrics import adjusted_rand_score
classes=json.load(open("outputs/artifacts/space_final.json",encoding="utf-8"))["classes"]
P=np.load("outputs/artifacts/class_prototypes.npy")
tax=pd.read_csv("outputs/tables/taxonomy.csv")
COARSE=dict(zip(tax.class_name,tax.coarse_group)); SUB=dict(zip(tax.class_name,tax.subgroup))
n=len(classes)
rows=[]
for method in ["average","complete","ward"]:
    Z=linkage(P,method=method,metric="euclidean" if method=="ward" else "cosine")
    coph=cophenet(Z,pdist(P,metric="cosine"))[0]
    members={i:{classes[i]} for i in range(n)}
    pure=0; tot=0
    for k,row in enumerate(Z):
        a,b=int(row[0]),int(row[1]); nid=n+k
        members[nid]=members[a]|members[b]
        if len(members[nid])>=3:
            tot+=1
            vc=pd.Series([SUB[c] for c in members[nid]]).value_counts()
            p=vc.iloc[0]/len(members[nid])
            pure+= (p>=0.9)
    npur=pure/tot if tot else 0
    l6=fcluster(Z,t=6,criterion="maxclust"); l12=fcluster(Z,t=12,criterion="maxclust")
    s6=pd.Series(l6).value_counts().max(); s12=pd.Series(l12).value_counts().max()
    ari=adjusted_rand_score([COARSE[c] for c in classes],fcluster(Z,t=len(set(COARSE.values())),criterion="maxclust"))
    rows.append(dict(method=method,coph=coph,node_purity=round(npur,4),largest_k6=int(s6),largest_k12=int(s12),n_pure=tot,ari=round(ari,4)))
df=pd.DataFrame(rows)
def mm(s):
    s=pd.Series(s,dtype=float); lo,hi=s.min(),s.max(); return (s-lo)/(hi-lo) if hi>lo else pd.Series(np.ones(len(s)),index=s.index)
df["score"]=(mm(df.coph)+mm(df.node_purity)+mm(1-df.largest_k6/n))/3
print(df.round(4).to_string())

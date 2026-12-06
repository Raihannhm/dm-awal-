import json, numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster, cophenet, dendrogram
from scipy.spatial.distance import pdist
classes=json.load(open("outputs/artifacts/space_final.json",encoding="utf-8"))["classes"]
P=np.load("outputs/artifacts/class_prototypes.npy"); P=P/np.linalg.norm(P,axis=1,keepdims=True)
tax=pd.read_csv("outputs/tables/taxonomy.csv"); SUB=dict(zip(tax.class_name,tax.subgroup))
m=len(classes); idx={c:i for i,c in enumerate(classes)}
HYB={"Mamalia":["Karnivora","Ungulata","Primata","Rodentia_Insektivora","Marsupial","Mamalia_Laut"],
 "Burung":["Burung_Pemangsa","Burung_Air","Burung_Lain"],"Reptil":["Reptil"],"Ikan":["Ikan"],
 "Arthropoda":["Serangga","Krustasea"],"Invertebrata":["Moluska","Cnidaria"]}
sub_mem={}
for c in classes: sub_mem.setdefault(SUB[c],[]).append(c)
Zrows=[]; nid=m; nodes={i:{"members":{classes[i]}} for i in range(m)}
def cent(mem):
    ii=[idx[c] for c in mem]; return P[ii].mean(0)
def add(a,b,d):
    global nid
    mem=nodes[a]["members"]|nodes[b]["members"]; Zrows.append([a,b,d,len(mem)]); nodes[nid]={"members":mem}; r=nid; nid+=1; return r
def build_set(items, roots):
    if len(items)==1: return roots[items[0]]
    Q=np.stack([cent(nodes[roots[x]]["members"]) for x in items])
    Z=linkage(Q,method="average",metric="cosine"); local={i:roots[items[i]] for i in range(len(items))}
    for k,row in enumerate(Z):
        a,b,d=int(row[0]),int(row[1]),float(row[2]); local[len(items)+k]=add(local[a],local[b],d)
    return local[len(items)+len(Z)-1]
sroots={}
for s,mem in sub_mem.items():
    Q=P[[idx[c] for c in mem]]; local={i:idx[mem[i]] for i in range(len(mem))}
    if len(mem)==1: sroots[s]=local[0]; continue
    Z=linkage(Q,method="average",metric="cosine")
    for k,row in enumerate(Z):
        a,b,d=int(row[0]),int(row[1]),float(row[2]); local[len(mem)+k]=add(local[a],local[b],d)
    sroots[s]=local[len(mem)+len(Z)-1]
croots={g:build_set(subs,sroots) for g,subs in HYB.items()}
root=build_set(list(HYB.keys()),croots)
Z=np.array(Zrows)
print("m",m,"nodes",nid,"root",root,"rows",len(Z))
coph=cophenet(Z,pdist(P,metric="cosine"))[0]
pure=0; tot=0
for i,nd in nodes.items():
    mem=nd["members"]
    if len(mem)>=3:
        tot+=1; vc=pd.Series([SUB[c] for c in mem]).value_counts(); pure+=vc.iloc[0]/len(mem)>=0.9
l6=fcluster(Z,t=6,criterion="maxclust"); l12=fcluster(Z,t=12,criterion="maxclust")
s6=pd.Series(l6).value_counts().max(); s12=pd.Series(l12).value_counts().max()
print(dict(coph=round(coph,4),node_purity=round(pure/tot,4),largest_k6=int(s6),largest_k12=int(s12),nprime=tot))
leaves=dendrogram(Z,no_plot=True)["leaves"]; print("dendro leaves ok",len(leaves))

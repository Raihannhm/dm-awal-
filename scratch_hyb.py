import json, numpy as np, pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster, cophenet, dendrogram
from scipy.spatial.distance import pdist
classes=json.load(open("outputs/artifacts/space_final.json",encoding="utf-8"))["classes"]
P=np.load("outputs/artifacts/class_prototypes.npy")
P=P/np.linalg.norm(P,axis=1,keepdims=True)
tax=pd.read_csv("outputs/tables/taxonomy.csv")
SUB=dict(zip(tax.class_name,tax.subgroup)); CG=dict(zip(tax.class_name,tax.coarse_group))
m=len(classes); idx={c:i for i,c in enumerate(classes)}
# hybrid top groups
HYB={
 "Mamalia":["Karnivora","Ungulata","Primata","Rodentia_Insektivora","Marsupial","Mamalia_Laut"],
 "Burung":["Burung_Pemangsa","Burung_Air","Burung_Lain"],
 "Reptil":["Reptil"],"Ikan":["Ikan"],
 "Arthropoda":["Serangga","Krustasea"],"Invertebrata":["Moluska","Cnidaria"]}
Zrows=[]; nid=m
def centroid(members):
    ii=[idx[c] for c in members]; return P[ii].mean(0)
def add(a,b,d,members):
    global nid
    Zrows.append([a,b,d,len(members)]); r=nid; nid+=1; return r
sub_root={}
for g,subs in HYB.items():
    for s in subs:
        mem=sorted([c for c in classes if SUB[c]==s]); sub_root[s]=mem
print({s:len(v) for s,v in sub_root.items()})
print("classes not covered", set(classes)-set(c for v in sub_root.values() for c in v))

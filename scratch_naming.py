import json, pandas as pd
t=json.load(open("outputs/artifacts/tree.json",encoding="utf-8"))
tax=pd.read_csv("outputs/tables/taxonomy.csv"); CO=dict(zip(tax.class_name,tax.coarse_group))
IND={"Mamalia":"Mamalia","Burung":"Burung","Reptil":"Reptil","Ikan":"Ikan","Serangga":"Serangga","Invertebrata Laut":"Invertebrata Laut","Mammalia":"Mamalia","Aves":"Burung","Reptilia":"Reptil","Actinopterygii":"Ikan Bersirip","Chondrichthyes":"Ikan Bertulang Rawan","Insecta":"Serangga","Scyphozoa":"Ubur-ubur","Malacostraca":"Krustasea","Cephalopoda":"Sefalopoda","Bivalvia":"Kerang","vertebrate":"Vertebrata","invertebrate":"Invertebrata"}
lookup=tax.set_index("class_name")[["coarse_group","class","vertebrate_status"]].to_dict("index")
LEVELS=["coarse_group","class","vertebrate_status"]
N={n["node_id"]:n for n in t["nodes"]}
def auto(pm=0.9):
    out={}
    for nid,n in N.items():
        if n["is_leaf"]: continue
        mem=n["member_classes"]; label=None; pur=0
        for lv in LEVELS:
            vals=[lookup.get(c,{}).get(lv) for c in mem]; vals=[v for v in vals if v]
            if not vals: continue
            vc=pd.Series(vals).value_counts(); p=vc.iloc[0]/len(vals)
            if p>=pm: label=IND.get(vc.index[0],str(vc.index[0])); pur=float(p); break
        out[nid]={"label":label,"purity":pur}
    out[t["root_id"]].update({"label":"Hewan","purity":1.0})
    for nid,info in out.items():
        pid=N[nid]["parent_id"]; pl=out.get(pid,{}).get("label") if pid is not None else None
        info["active"]= bool(nid==t["root_id"] or (len(N[nid]["member_classes"])>=3 and info["label"] is not None and info["label"]!=pl))
    return out
a=auto(0.9)
act=[(nid,i["label"],len(N[nid]["member_classes"]),round(i["purity"],3)) for nid,i in a.items() if i["active"]]
print("active",len(act))
for x in sorted(act,key=lambda z:-z[2]): print(x)
print("---violations---")
for nid,i in a.items():
    if i["active"] and i["label"]=="Burung" and "lizard" in N[nid]["member_classes"]: print("Burung+lizard",nid)
    if i["active"] and i["label"]=="Mamalia" and any(CO.get(c)!="Mamalia" for c in N[nid]["member_classes"]): print("Mamalia+non",nid,[c for c in N[nid]["member_classes"] if CO.get(c)!="Mamalia"])

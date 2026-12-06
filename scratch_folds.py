import pandas as pd, sys
sys.path.insert(0,".")
from hosr_utils import make_class_folds_repeated
meta=pd.read_pickle("outputs/cache/meta.pkl"); train=meta[meta.split=="train"]
tax=pd.read_csv("outputs/tables/taxonomy.csv")
folds=make_class_folds_repeated(train,tax,n_folds=12,held_size=18,seed=42)
sub=tax.set_index("class_name").subgroup.to_dict()
groups={}
for c in train.class_name.unique(): groups.setdefault(sub[c],set()).add(c)
for f in folds:
    held=set(f["unknown_classes"]); known=set(f["known_classes"])
    rel=any((cl&held) and (cl&known) for cl in groups.values())
    norel=any(cl<=held for cl in groups.values())
    print(f["fold"],len(held),len(known),rel,norel)
print("all classes ever held", set(c for f in folds for c in f["unknown_classes"])==set(train.class_name.unique()))

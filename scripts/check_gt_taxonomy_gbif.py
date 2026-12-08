"""Cek configs/gt_unknown_taxonomy.json terhadap GBIF Backbone Taxonomy.

Untuk tiap kelas unknown, nama ilmiahnya dicocokkan lewat API publik GBIF
(https://api.gbif.org/v1/species/match). Peringkat filum/kelas/ordo/famili
hasil GBIF lalu diuji terhadap aturan tiap label proyek (mis. Karnivora =
ordo Carnivora). Hasil: outputs/tables/gt_taxonomy_gbif_check.csv.

Pemakaian (butuh internet; tidak dijalankan oleh notebook):
    python scripts/check_gt_taxonomy_gbif.py
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Nama ilmiah yang dipakai sebagai kueri (takson paling khas untuk nama umum).
QUERY = {
    "badger": "Meles meles", "bat": "Chiroptera", "bear": "Ursidae", "bee": "Apis mellifera",
    "beetle": "Coleoptera", "boar": "Sus scrofa", "butterfly": "Papilionidae",
    "caterpillar": "Lepidoptera", "cow": "Bos taurus", "crab": "Brachyura",
    "deer": "Cervidae", "donkey": "Equus asinus", "duck": "Anas platyrhynchos",
    "elephant": "Elephantidae", "fox": "Vulpes vulpes", "hare": "Lepus",
    "horse": "Equus caballus", "hummingbird": "Trochilidae", "hyena": "Hyaenidae",
    "ladybugs": "Coccinellidae", "penguin": "Spheniscidae", "possum": "Didelphis virginiana",
    "raccoon": "Procyon lotor", "reindeer": "Rangifer tarandus", "seal": "Phocidae",
    "sparrow": "Passer domesticus", "squirrel": "Sciuridae", "starfish": "Asteroidea",
    "swan": "Cygnus olor", "turkey": "Meleagris gallopavo",
}

WATERBIRD_ORDERS = {"Anseriformes", "Sphenisciformes", "Pelecaniformes", "Phoenicopteriformes",
                    "Charadriiformes", "Gaviiformes", "Podicipediformes", "Suliformes"}
RAPTOR_ORDERS = {"Accipitriformes", "Falconiformes", "Strigiformes"}
MARINE_INVERT_CLASSES = {"Malacostraca", "Asteroidea", "Echinoidea", "Cephalopoda", "Bivalvia",
                         "Scyphozoa", "Anthozoa", "Hydrozoa"}

# Aturan: label proyek -> fungsi(peringkat GBIF) -> benar/salah.
RULES = {
    "Vertebrata": lambda t: t["phylum"] == "Chordata",
    "Invertebrata": lambda t: t["phylum"] not in (None, "Chordata"),
    "Mamalia": lambda t: t["class"] == "Mammalia",
    "Burung": lambda t: t["class"] == "Aves",
    "Serangga": lambda t: t["class"] == "Insecta",
    "Ikan": lambda t: t["class"] in {"Actinopterygii", "Elasmobranchii", "Chondrichthyes"},
    "Reptil": lambda t: t["class"] in {"Reptilia", "Squamata", "Testudines"},
    "Invertebrata Laut": lambda t: t["class"] in MARINE_INVERT_CLASSES
    or t["phylum"] in {"Mollusca", "Cnidaria", "Echinodermata"},
    "Karnivora": lambda t: t["order"] == "Carnivora",
    "Ungulata": lambda t: t["order"] in {"Artiodactyla", "Perissodactyla"},
    "Primata": lambda t: t["order"] == "Primates",
    "Rodentia_Insektivora": lambda t: t["order"] in {"Rodentia", "Eulipotyphla"},
    "Marsupial": lambda t: t["order"] in {"Didelphimorphia", "Diprotodontia",
                                          "Dasyuromorphia", "Peramelemorphia"},
    "Mamalia_Laut": lambda t: t["order"] in {"Cetacea", "Sirenia"}
    or t["family"] in {"Phocidae", "Otariidae", "Odobenidae"},
    "Burung_Air": lambda t: t["order"] in WATERBIRD_ORDERS,
    "Burung_Pemangsa": lambda t: t["order"] in RAPTOR_ORDERS,
    "Burung_Lain": lambda t: t["class"] == "Aves"
    and t["order"] not in WATERBIRD_ORDERS | RAPTOR_ORDERS,
    "Krustasea": lambda t: t["class"] == "Malacostraca",
    "Moluska": lambda t: t["phylum"] == "Mollusca",
    "Cnidaria": lambda t: t["phylum"] == "Cnidaria",
}


def gbif_match(name):
    url = "https://api.gbif.org/v1/species/match?" + urllib.parse.urlencode({"name": name})
    req = urllib.request.Request(url, headers={"User-Agent": "hosr-taxonomy-check"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def main():
    tax = json.loads((ROOT / "configs" / "taxonomy.json").read_text(encoding="utf-8"))
    gt = json.loads((ROOT / "configs" / "gt_unknown_taxonomy.json").read_text(encoding="utf-8"))
    vs = tax["label_vertebrate_status"]
    subgroups_of = {}
    for v in tax["classes"].values():
        if v["subgroup"] != v["coarse_group"]:
            subgroups_of.setdefault(v["coarse_group"], set()).add(v["subgroup"])

    rows = []
    for cls, e in sorted(gt["classes"].items()):
        m = gbif_match(QUERY[cls])
        t = {r: m.get(r) for r in ["kingdom", "phylum", "class", "order", "family"]}
        mapped = [vs[e["vertebrate_status"]], e["coarse_group"]]
        mapped += [x for x in [e.get("subgroup"), *e.get("also_correct", [])] if x]
        failed = [lab for lab in mapped if not RULES[lab](t)]
        # Subgroup null harus berarti: tidak ada sub-kelompok known yang cocok.
        fitting = sorted(sg for sg in subgroups_of.get(e["coarse_group"], ()) if RULES[sg](t))
        if e.get("subgroup") is None and fitting:
            failed.append(f"null tetapi cocok: {fitting}")
        rows.append({"kelas": cls, "kueri": QUERY[cls], "gbif_match": m.get("scientificName"),
                     "match_type": m.get("matchType"), **t,
                     "label_config": " / ".join(mapped),
                     "subgroup_yang_cocok_gbif": ", ".join(fitting) or "-",
                     "ok": not failed, "catatan": "; ".join(failed)})
        time.sleep(0.2)
    df = pd.DataFrame(rows)
    out = ROOT / "outputs" / "tables" / "gt_taxonomy_gbif_check.csv"
    df.to_csv(out, index=False)
    print(df[["kelas", "kueri", "class", "order", "family", "label_config", "ok", "catatan"]]
          .to_string(index=False))
    print(f"\n{int(df.ok.sum())}/{len(df)} cocok. Tersimpan: {out}")
    return 0 if df.ok.all() else 1


if __name__ == "__main__":
    sys.exit(main())

# %% [markdown]
# ## Seksi 1 - Discovery Dataset & Metadata
#
# Seksi ini memindai seluruh berkas gambar pada `train/<kelas>/` dan `test/`,
# lalu menghitung metadata satu kali: resolusi, rasio aspek, mode warna, ukuran
# berkas, kecerahan, ketajaman, MD5, dan pHash 64-bit. Hasilnya disimpan ke
# `outputs/cache/meta.pkl` agar seksi berikutnya tidak membaca ulang gambar.
#
# Taksonomi (kolom `coarse_group`, `class`, `vertebrate_status`) juga disiapkan
# di sini. Taksonomi dipakai untuk memberi nama sub-cluster dan mengevaluasi
# kewajaran hierarki; ia tidak pernah memakai label test.

# %%
DATA_DIR = find_dataset(ROOT)
CFG["DATA_DIR"] = str(DATA_DIR)
print(f"Dataset terdeteksi di: {DATA_DIR}")

meta_path = Path(CFG["CACHE_DIR"]) / "meta.pkl"
meta_df = scan_images(DATA_DIR, cache_path=meta_path, force=False)
print(f"Metadata: {len(meta_df)} gambar (cache: {meta_path})")
meta_df.head(3)

# %%
train_df = meta_df[meta_df.split == "train"].reset_index(drop=True)
test_df = meta_df[meta_df.split == "test"].reset_index(drop=True)
classes = sorted(train_df.class_name.unique())

print(f"Train: {len(train_df)} gambar, {train_df.class_name.nunique()} kelas")
print(f"Test : {len(test_df)} gambar (tanpa label)")
n_err = int((meta_df["mode"] == "ERROR").sum())
print(f"Gambar rusak/tak terbaca: {n_err}")
if n_err:
    display(meta_df[meta_df.mode == "ERROR"][["image_id", "error"]].head(10))

# %%
# Taksonomi 60 kelas hewan. coarse_group = kategori luas berbahasa Indonesia,
# class = kelas Linnaean, vertebrate_status = status vertebrata.
TAXONOMY = {}
_mamalia = """antelope bison cat chimpanzee coyote dog dolphin goat gorilla hamster
hedgehog hippopotamus kangaroo koala leopard lion mouse okapi orangutan otter ox
panda pig porcupine rat rhinoceros sheep tiger whale wolf wombat zebra""".split()
_burung = """crow eagle flamingo goose hornbill owl parrot pelecaniformes pigeon
sandpiper woodpecker""".split()
_reptil = "lizard snake turtle".split()
_ikan = {"goldfish": "Actinopterygii", "seahorse": "Actinopterygii",
         "shark": "Chondrichthyes"}
_serangga = "cockroach dragonfly fly grasshopper mosquito moth".split()
_invert = {"jellyfish": "Scyphozoa", "lobster": "Malacostraca",
           "octopus": "Cephalopoda", "squid": "Cephalopoda", "oyster": "Bivalvia"}

for c in _mamalia:
    TAXONOMY[c] = ("Mamalia", "Mammalia", "vertebrate")
for c in _burung:
    TAXONOMY[c] = ("Burung", "Aves", "vertebrate")
for c in _reptil:
    TAXONOMY[c] = ("Reptil", "Reptilia", "vertebrate")
for c, lc in _ikan.items():
    TAXONOMY[c] = ("Ikan", lc, "vertebrate")
for c in _serangga:
    TAXONOMY[c] = ("Serangga", "Insecta", "invertebrate")
for c, lc in _invert.items():
    TAXONOMY[c] = ("Invertebrata Laut", lc, "invertebrate")

missing = [c for c in classes if c not in TAXONOMY]
extra = [c for c in TAXONOMY if c not in classes]
assert not missing, f"Kelas belum punya taksonomi: {missing}"
for c in extra:
    TAXONOMY.pop(c)

taxonomy_df = pd.DataFrame([
    {"class_name": c, "coarse_group": g, "class": lc, "vertebrate_status": vs}
    for c, (g, lc, vs) in TAXONOMY.items()
]).sort_values("class_name").reset_index(drop=True)

# Subgroup taksonomi (tingkat antara coarse_group dan spesies). Dipakai untuk
# metrik kemurnian hierarki dan untuk hierarki hibrida. Uncertain menandai
# kelas yang penempatan subgrupnya paling diperdebatkan.
SUBGROUP = {
    "Karnivora": "cat dog wolf coyote lion tiger leopard panda otter".split(),
    "Ungulata": ("antelope bison ox goat sheep okapi zebra pig hippopotamus "
                 "rhinoceros").split(),
    "Primata": "gorilla chimpanzee orangutan".split(),
    "Rodentia_Insektivora": "rat mouse hamster porcupine hedgehog".split(),
    "Marsupial": "kangaroo koala wombat".split(),
    "Mamalia_Laut": "whale dolphin".split(),
    "Burung_Pemangsa": "eagle owl".split(),
    "Burung_Air": "goose flamingo pelecaniformes sandpiper".split(),
    "Burung_Lain": "crow pigeon parrot woodpecker hornbill".split(),
    "Ikan": "goldfish seahorse shark".split(),
    "Reptil": "lizard snake turtle".split(),
    "Serangga": "cockroach dragonfly fly grasshopper moth mosquito".split(),
    "Krustasea": "lobster".split(),
    "Moluska": "octopus squid oyster".split(),
    "Cnidaria": "jellyfish".split(),
}
CLASS_SUBGROUP = {c: sg for sg, lst in SUBGROUP.items() for c in lst}
UNCERTAIN = {"panda", "otter", "hedgehog", "lobster", "pelecaniformes"}
assert len(CLASS_SUBGROUP) == len(classes) == 60, (
    f"subgroup {len(CLASS_SUBGROUP)} kelas, data {len(classes)} kelas")
assert set(CLASS_SUBGROUP) == set(classes), (
    f"subgroup tidak cocok: {set(CLASS_SUBGROUP) ^ set(classes)}")
taxonomy_df["subgroup"] = taxonomy_df.class_name.map(CLASS_SUBGROUP)
taxonomy_df["uncertain"] = taxonomy_df.class_name.isin(UNCERTAIN)
assert taxonomy_df.subgroup.notna().all()
assert len(taxonomy_df) == 60
taxonomy_df = taxonomy_df[["class_name", "coarse_group", "subgroup", "class",
                           "vertebrate_status", "uncertain"]]

tax_path = Path(CFG["TABLE_DIR"]) / "taxonomy.csv"
taxonomy_df.to_csv(tax_path, index=False)
print(f"Taksonomi disimpan: {tax_path} ({len(taxonomy_df)} kelas)")
print(taxonomy_df.subgroup.value_counts().to_string())
taxonomy_df.head(8)

# %%
# Ringkasan cepat per kelompok (bukan EDA lengkap; EDA ada di Seksi 2).
_grp = (train_df.merge(taxonomy_df, on="class_name")
        .groupby("coarse_group")
        .agg(n_kelas=("class_name", "nunique"), n_gambar=("image_id", "size"))
        .reset_index())
_grp["rata2_per_kelas"] = (_grp.n_gambar / _grp.n_kelas).round(1)
display(_grp.sort_values("n_gambar", ascending=False).reset_index(drop=True))

# %% [markdown]
# ### Temuan Seksi 1
#
# Seluruh gambar berhasil diindeks dan sebuah taksonomi lengkap untuk 60 kelas
# tersedia. Distribusi kelas tidak seimbang namun tidak ekstrem; test berisi
# lebih dari dua ribu gambar tanpa label sehingga semua evaluasi pada test
# bersifat **observasi**, bukan akurasi.

# %%
from IPython.display import Markdown, display

_rata = train_df.groupby("class_name").size()
display(Markdown(
    f"**Temuan.** Dataset: **{len(train_df)}** gambar train pada **{len(classes)} kelas known** "
    f"dan **{len(test_df)}** gambar test tanpa label. Jumlah gambar per kelas berkisar "
    f"**{_rata.min()}–{_rata.max()}** (median {int(_rata.median())}). "
    f"Taksonomi memakai {taxonomy_df.coarse_group.nunique()} kelompok luas "
    f"({', '.join(sorted(taxonomy_df.coarse_group.unique()))}). "
    f"Gambar rusak: **{n_err}**."
))

# %% [markdown]
# ## Seksi 10 - Visualisasi
#
# Visualisasi di seksi ini menjawab pertanyaan inti: **gambar yang tidak dikenal
# masuk ke mana?** Distribusi jarak dan porsi suara menunjukkan mengapa sebuah
# gambar berhenti di leaf, naik ke sub-cluster/root, atau ditolak sebagai
# out-of-domain; contoh dan galeri memperlihatkan data test secara visual.
# Semua figur disimpan ke `outputs/figures/`.

# %%
LEVELS = ["leaf", "sub_cluster", "root", "out_of_domain"]
LEVEL_COLORS = {"leaf": "#264653", "sub_cluster": "#2a9d8f", "root": "#e9c46a",
                "out_of_domain": "#e76f51"}


def path_text(path_ids):
    """Jalur node taksonomi -> teks 'lion -> Karnivora -> Mamalia -> ...'."""
    if len(path_ids) == 0:
        return TAXO.out_label
    return " -> ".join(TAXO.nodes[int(n)].label for n in path_ids)


# %% [markdown]
# ### 10.1 Dua keputusan: lolos leaf? lalu seberapa yakin rutenya?
#
# Panel kiri: rasio `jarak leaf / threshold leaf`; di bawah 1 berarti tetap
# menjadi spesies. Known seharusnya menumpuk di kiri, pseudo-unknown di kanan.
# Panel kanan: untuk gambar yang naik, porsi suara pemenang pada rute
# taksonomi (garis putus-putus = alpha).

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
bins = np.linspace(0, 2.0, 40)
axes[0].hist(np.clip(known_df.d1 / known_df.tau_leaf, 0, 2), bins=bins, alpha=0.6,
             label="Known", color="#2a9d8f")
axes[0].hist(np.clip(pu_df.d1 / pu_df.tau_leaf, 0, 2), bins=bins, alpha=0.6,
             label="Pseudo-unknown", color="#e76f51")
axes[0].axvline(1.0, color="black", ls="--", lw=1.5, label="d = tau")
axes[0].set_title("Leaf: jarak / threshold (dipotong di 2)")
bins = np.linspace(0, 1.0, 26)
axes[1].hist(known_df.route_share.dropna(), bins=bins, alpha=0.6, label="Known yang naik",
             color="#2a9d8f")
axes[1].hist(pu_df.route_share.dropna(), bins=bins, alpha=0.6, label="Pseudo-unknown",
             color="#e76f51")
axes[1].axvline(ROUTE_ALPHA, color="black", ls="--", lw=1.5, label=f"alpha = {ROUTE_ALPHA:g}")
axes[1].set_title(f"Rute: porsi suara pada label yang keluar\n(pseudo-unknown tanpa "
                  f"kesepakatan -> Hewan: {pu_df.level.eq('root').mean():.1%}, tidak digambar)")
for ax in axes:
    ax.set_ylabel("Jumlah sampel"); ax.legend(); ax.grid(alpha=0.25)
fig.suptitle("Known vs Pseudo-Unknown pada Dua Tahap Keputusan", fontsize=13)
fig.tight_layout(); fig.savefig(FIG / "distance_distributions.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 10.2 Distribusi level: known val, pseudo-unknown, dan test

# %%
level_share = pd.DataFrame({"Known val": known_df.level.value_counts(normalize=True),
                            "Pseudo-unknown": pu_df.level.value_counts(normalize=True),
                            "Test": test_pred_df.level.value_counts(normalize=True)}
                           ).reindex(LEVELS).fillna(0)
fig, ax = plt.subplots(figsize=(10, 5))
bottom = np.zeros(len(level_share.columns))
for level in LEVELS:
    ax.bar(level_share.columns, level_share.loc[level], bottom=bottom, label=level,
           color=LEVEL_COLORS[level])
    bottom += level_share.loc[level].values
ax.set_ylabel("Proporsi")
ax.set_title("Distribusi Level Prediksi: Known, Pseudo-Unknown, dan Test")
ax.legend(title="level", bbox_to_anchor=(1.01, 1), loc="upper left")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout(); fig.savefig(FIG / "level_distribution.png", bbox_inches="tight")
plt.show()
display(level_share.round(3))

# %% [markdown]
# ### 10.3 Contoh scope widening pada gambar test
#
# Tiap panel memperlihatkan gambar, level, rasio jarak/threshold, dan jalur
# pohon dari node tempat ia berhenti sampai root.

# %%
example_idx = [i for level in LEVELS
               for i in test_pred_df[test_pred_df.level == level]
               .sample(min(3, (test_pred_df.level == level).sum()), random_state=SEED).index][:12]
n_rows = int(np.ceil(len(example_idx) / 4))
fig, axes = plt.subplots(n_rows, 4, figsize=(18, 4.2 * n_rows))
for ax in axes.ravel():
    ax.axis("off")
for ax, idx in zip(axes.ravel(), example_idx):
    row = test_pred_df.loc[idx]
    ax.imshow(Image.open(test_df.path[idx]).convert("RGB"))
    ax.set_title(f"{row.prediction} [{row.level}]\n"
                 f"d/tau leaf={row.distance / max(row.threshold, 1e-9):.2f}\n"
                 f"{path_text(row.path)[:70]}", fontsize=8.5)
fig.suptitle("Contoh Prediksi Test (leaf -> sub-cluster taksonomi -> root -> OOD)", fontsize=14)
fig.tight_layout(); fig.savefig(FIG / "scope_widening_examples.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### 10.4 Galeri per label taksonomi
#
# Contoh gambar test untuk label sub-cluster yang menerima paling banyak
# gambar, sehingga isi tiap kategori bisa diperiksa secara visual.

# %%
sub_counts = test_pred_df[test_pred_df.level == "sub_cluster"].prediction.value_counts()
gallery_labels = [label for label in sub_counts.index if sub_counts[label] >= 8][:6]
fig, axes = plt.subplots(len(gallery_labels), 8, figsize=(20, 3.3 * len(gallery_labels)))
for r, label in enumerate(gallery_labels):
    members = test_pred_df[(test_pred_df.level == "sub_cluster")
                           & (test_pred_df.prediction == label)]
    members = members.sample(min(8, len(members)), random_state=SEED)
    for c, ax in enumerate(axes[r]):
        ax.axis("off")
        if c < len(members):
            ax.imshow(Image.open(test_df.path[members.index[c]]).convert("RGB"))
    axes[r, 0].set_title(label, fontsize=11, loc="left")
fig.suptitle("Galeri Gambar Test per Label Taksonomi (sub-cluster)", fontsize=14)
fig.tight_layout(); fig.savefig(FIG / "gallery_levels.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Temuan Seksi 10
#
# Known val 86,1% berhenti di leaf, sedangkan pseudo-unknown hanya 7,4% dan
# 86,2% naik ke sub-cluster/root; pada test 42,5% gambar tetap di leaf.
# Rasio jarak/threshold memisahkan known (kiri) dari pseudo-unknown (kanan),
# dan porsi suara rute menunjukkan makin kompak tetangga terdekat, makin
# spesifik label taksonominya.

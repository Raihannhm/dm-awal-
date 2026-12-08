"""Kompatibilitas: helper lama kini ada di paket ``hosr/``.

Berkas ini hanya meneruskan nama-nama lama supaya skrip/notebook yang masih
memakai ``from hosr_utils import ...`` tetap jalan. Kode baru sebaiknya
mengimpor langsung dari ``hosr.<modul>``.
"""
from hosr.data import (  # noqa: F401
    IMG_EXTS, build_dup_groups, compute_phash, cross_duplicates, find_dataset,
    hamming64, md5_file, scan_images, seed_everything,
)
from hosr.features import (  # noqa: F401
    class_prototype_bank, cosine_distance_matrix, l2norm, prototypes,
)
from hosr.io import ensure_dirs, load_json, save_json  # noqa: F401
from hosr.splits import make_class_folds_repeated, make_grouped_splits  # noqa: F401
from hosr.tree import (  # noqa: F401
    build_class_hierarchy, lca_ideal_node, node_thresholds_default, predict_node,
    set_depths, tree_distance, tree_height,
)

# Nama lama untuk build_class_hierarchy.
build_tree_structure = build_class_hierarchy

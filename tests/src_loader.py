"""Muat fungsi bantu dari berkas notebook `src/sec_*.py` tanpa menjalankan sel berat.

Hanya pernyataan import tingkat atas, konstanta literal (mis. tabel MD5), dan
definisi fungsi (``def``) yang dieksekusi; sel lain (memuat data, menghitung,
menggambar) dilewati.
"""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"


def _is_literal(value):
    try:
        ast.literal_eval(value)
        return True
    except ValueError:
        return False


def load_helpers(*src_files):
    """Namespace berisi semua fungsi dari berkas src yang diberikan (berurutan)."""
    namespace = {"np": np, "pd": pd, "Path": Path}
    for name in src_files:
        tree = ast.parse((SRC_DIR / name).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                try:
                    exec(compile(ast.Module([node], []), name, "exec"), namespace)
                except Exception:   # paket berat/opsional tidak dibutuhkan fungsi murni
                    pass
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) or (isinstance(node, ast.Assign)
                                                     and _is_literal(node.value)):
                exec(compile(ast.Module([node], []), name, "exec"), namespace)
    return SimpleNamespace(**namespace)

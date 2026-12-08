"""Rakit src/sec_*.py (format percent `# %%`) menjadi notebook Jupyter.

Pemakaian:
    python build_notebook.py                 # tulis notebook_hosr.ipynb
    python build_notebook.py --upto 9        # hanya seksi 00..09
    python build_notebook.py --execute       # rakit + eksekusi -> notebook_hosr_executed.ipynb

Aturan format berkas src:
- `# %% [markdown]` memulai sel markdown; tiap baris berawalan `# ` (atau `#`).
- `# %%` memulai sel kode.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
CELL_RE = re.compile(r"^# %%(?P<md>\s*\[markdown\])?.*$")


def _section_number(path: Path) -> int:
    m = re.match(r"sec_(\d+)", path.stem)
    return int(m.group(1)) if m else 10**6


def _flush(cells, kind, lines, src_name):
    text = "\n".join(lines).strip("\n")
    if not text.strip():
        return
    if kind == "markdown":
        md = "\n".join(re.sub(r"^# ?", "", ln) if ln.startswith("#") else ln
                       for ln in text.splitlines())
        cells.append(new_markdown_cell(md, metadata={"src": src_name}))
    else:
        cells.append(new_code_cell(text, metadata={"src": src_name}))


def parse_source(path: Path) -> list:
    """Pecah satu berkas src menjadi daftar sel notebook."""
    cells, kind, buf = [], None, []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        m = CELL_RE.match(line)
        if m:
            if kind is not None:
                _flush(cells, kind, buf, path.name)
            kind, buf = ("markdown" if m.group("md") else "code"), []
        elif kind is not None:
            buf.append(line)
    if kind is not None:
        _flush(cells, kind, buf, path.name)
    return cells


def build(upto: int | None = None) -> nbformat.NotebookNode:
    files = sorted(SRC_DIR.glob("sec_*.py"), key=_section_number)
    if upto is not None:
        files = [f for f in files if _section_number(f) <= upto]
    nb = new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python",
                                 "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    for f in files:
        nb.cells.extend(parse_source(f))
    return nb


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--upto", type=int, default=None, help="nomor seksi terakhir")
    ap.add_argument("--execute", action="store_true", help="eksekusi notebook")
    ap.add_argument("--out", default="notebook_hosr.ipynb")
    ap.add_argument("--timeout", type=int, default=3600, help="batas detik per sel")
    args = ap.parse_args(argv)

    nb = build(args.upto)
    out = ROOT / args.out
    nbformat.write(nb, out)
    print(f"Notebook dirakit: {out.name} ({len(nb.cells)} sel)")
    if not args.execute:
        return 0

    from nbclient import NotebookClient

    t0 = time.time()
    client = NotebookClient(nb, timeout=args.timeout, kernel_name="python3",
                            resources={"metadata": {"path": str(ROOT)}})
    try:
        client.execute()
    finally:
        exec_out = out.with_name(out.stem + "_executed.ipynb")
        nbformat.write(nb, exec_out)
        print(f"Notebook tereksekusi: {exec_out.name} ({time.time() - t0:.0f} detik)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

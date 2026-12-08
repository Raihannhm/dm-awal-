from pathlib import Path

import build_notebook as bn


def test_parse_source(tmp_path: Path):
    f = tmp_path / "sec_03_demo.py"
    f.write_text("# %% [markdown]\n# ## Judul\n#\n# teks\n\n# %%\nx = 1\nprint(x)\n",
                 encoding="utf-8")
    cells = bn.parse_source(f)
    assert [c.cell_type for c in cells] == ["markdown", "code"]
    assert cells[0].source == "## Judul\n\nteks"
    assert cells[1].source == "x = 1\nprint(x)"
    assert cells[1].metadata["src"] == "sec_03_demo.py"


def test_build_project_sections_in_order():
    nb = bn.build(upto=1)
    srcs = [c.metadata["src"] for c in nb.cells]
    assert srcs and all(s.startswith(("sec_00", "sec_01")) for s in srcs)
    assert srcs == sorted(srcs, key=lambda s: int(s[4:6]))

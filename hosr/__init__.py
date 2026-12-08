"""hosr - helper Hierarchical Open-Set Recognition (HOSR) gambar hewan.

Modul:
- ``io``        : simpan/muat JSON, buat folder.
- ``data``      : seed, deteksi dataset, scan metadata, duplikat (MD5/pHash).
- ``splits``    : 5-fold grouped, class-fold pseudo-unknown, indeks fit/probe.
- ``features``  : L2, jarak cosine, prototipe kelas, bank multi-prototipe.
- ``openset``   : keputusan leaf (threshold per kelas) dan root (Non-Hewan).
- ``taxonomy``  : pohon taksonomi biologis + rute unknown lewat voting.

Logika inti per seksi tetap ditulis di ``src/sec_*.py`` agar terbaca di
notebook; paket ini hanya berisi fungsi yang dipakai ulang lintas seksi.
"""

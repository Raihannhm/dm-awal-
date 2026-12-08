"""hosr - helper Hierarchical Open-Set Recognition (HOSR) gambar hewan.

Modul:
- ``io``        : simpan/muat JSON, buat folder.
- ``data``      : seed, deteksi dataset, scan metadata, duplikat (MD5/pHash).
- ``splits``    : 5-fold grouped dan class-fold pseudo-unknown.
- ``features``  : L2, jarak cosine, prototipe kelas, bank multi-prototipe.
- ``tree``      : pohon agglomerative tingkat kelas (analisis & threshold).
- ``taxonomy``  : pohon taksonomi biologis + rute unknown (metode utama).

Logika inti per seksi tetap ditulis di ``src/sec_*.py`` agar terbaca di
notebook; paket ini hanya berisi fungsi yang dipakai ulang lintas seksi.
"""

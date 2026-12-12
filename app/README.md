# Web App Lokal HOSR

Aplikasi Gradio untuk mengunggah satu gambar dan melihat hasil klasifikasi
hierarkis (Spesies / Kelompok / Hewan / Non-Hewan). Aplikasi hanya membutuhkan
`outputs/artifacts/` dan `configs/taxonomy.json`; tidak membutuhkan `data/`
maupun cache fitur.

## Install

Dari akar proyek:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt -r app/requirements.txt
```

## Jalankan

```bash
python app/main.py
```

Server hanya mengikat `127.0.0.1` (lokal) dengan `share=False`. Buka alamat yang
ditampilkan Gradio, biasanya <http://127.0.0.1:7860>.

## Catatan

- **Run pertama memerlukan internet** untuk mengunduh bobot DINOv2 (`dinov2_vits14`)
  dan CLIP (`clip_vitb16`) melalui `timm`/Hugging Face Hub. Setelah tersimpan di
  cache, run berikutnya tidak perlu internet.
- Backbone dimuat sekali saat startup. Inferensi memakai `build_runtime()` dan
  `predict_batch()` dari `src/sec_08_predict.py`; logika prediksi tidak disalin.
- Foto HP diputar sesuai EXIF sebelum diproses.
- Berkas rusak/format tidak didukung ditampilkan sebagai pesan error yang jelas.
- Angka yang tampil adalah jarak, threshold, dan kesepakatan tetangga — bukan
  probabilitas atau confidence model.

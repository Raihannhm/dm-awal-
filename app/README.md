# Web App Lokal HOSR

Aplikasi Gradio untuk mengunggah satu gambar dan melihat hasil klasifikasi
hierarkis (Spesies / Kelompok / Hewan / Non-Hewan). Aplikasi membutuhkan
`outputs/artifacts/`, `configs/taxonomy.json`, dan `configs/animal_gate.json`;
tidak membutuhkan `data/` maupun cache fitur.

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

- **Run pertama memerlukan internet** untuk mengunduh bobot DINOv2 (`dinov2_vits14`),
  CLIP rute (`clip_vitb16`), dan CLIP zero-shot (`ViT-B-16/openai`) melalui
  `timm`/`open_clip`/Hugging Face Hub. Setelah tersimpan di cache, run berikutnya
  tidak perlu internet.
- Backbone dimuat sekali saat startup. Inferensi memakai `build_runtime()` dan
  `predict_batch()` dari `src/sec_08_predict.py`; logika prediksi tidak disalin.
- Gerbang hewan zero-shot memakai margin kemiripan hewan dikurangi non-hewan.
  Ambang dan prompt ada di `configs/animal_gate.json`; gambar yang ditolak
  gerbang menjadi **Non-Hewan** meskipun pipeline dasarnya masih menerima.
  Gerbang bersifat OR dengan penolakan pipeline dan tidak mengubah artefak.
- Foto HP diputar sesuai EXIF sebelum diproses.
- Berkas rusak/format tidak didukung ditampilkan sebagai pesan error yang jelas.
- Angka yang tampil adalah jarak, threshold, dan kesepakatan tetangga — bukan
  probabilitas atau confidence model.
- Tombol **Jelaskan** terpisah dari **Klasifikasi** dan memakai model yang sudah
  dimuat. Ia menghitung SHAP partition explainer dengan image masker blur;
  prediksi biasa tidak memanggil SHAP sehingga tetap cepat. `max_evals` default
  50 (kecil). Pada mesin pengembangan, `max_evals=100` memakan rata-rata 54,8
  detik per gambar (leaf 64,1 s; sub_cluster 22,8 s; root 66,3 s; Non-Hewan
  65,9 s). Heatmap diberi keterangan kuantitas yang dijelaskan.
- SHAP membutuhkan `shap` dan `opencv-python-headless` (lihat
  `app/requirements.txt`).

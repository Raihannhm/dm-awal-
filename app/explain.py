"""SHAP partition explainer untuk hasil HOSR (opsional, terpisah dari prediksi).

Penjelasan yang dihitung:

- ``leaf``: skor kedekatan = negatif jarak cosine ke prototipe terdekat pada
  bank kelas teratas (nilai lebih tinggi = lebih dekat).
- ``sub_cluster``: kemiripan cosine CLIP ke prototipe rute terdekat di
  kelompok taksonomi yang keluar (nilai lebih tinggi = lebih mirip).
- ``root`` / ``out_of_domain``: jarak cosine ke centroid root (nilai lebih
  besar = lebih jauh dari pusat semua kelas hewan; untuk Non-Hewan jarak ini
  yang dibandingkan dengan threshold root).

SHAP memakai ``shap.maskers.Image`` dengan blur, sehingga tiap eval hanya
mengekstrak fitur untuk gambar yang sudah dimuat modelnya. Prediksi biasa tidak
memanggil modul ini sama sekali.
"""
from __future__ import annotations

import io
import time

import numpy as np
from PIL import Image, ImageOps


class ShapExplainer:
    def __init__(self, engine, image_size=224, blur=32):
        self.engine = engine
        self.runtime = engine.runtime
        self.H = engine.H
        self.image_size = int(image_size)
        self.blur = int(blur)

    # ------------------------------------------------------------------ image
    def _prepare(self, image):
        return np.asarray(
            ImageOps.fit(image.convert("RGB"), (self.image_size, self.image_size),
                         method=Image.Resampling.BICUBIC), dtype=np.uint8)

    # ------------------------------------------------------------------ score
    def _score_spec(self, record):
        rt = self.runtime
        level = record["level"]
        if level == "leaf":
            return {
                "backbone": rt["leaf_space"]["backbone"],
                "description": ("skor kedekatan leaf = -min jarak cosine ke prototipe "
                                "kelas terdekat"),
                "kind": "leaf",
            }
        if level == "sub_cluster":
            node = rt["taxonomy"].nodes[int(record["node_id"])]
            return {
                "backbone": rt["route_space"]["backbone"],
                "description": (f"kemiripan cosine CLIP ke prototipe rute terdekat di "
                                f"kelompok {node.label}"),
                "kind": "group",
                "member_classes": list(node.member_classes),
                "label": node.label,
            }
        if level in ("root", "out_of_domain"):
            return {
                "backbone": rt["leaf_space"]["backbone"],
                "description": "jarak cosine ke centroid root (makin besar = makin jauh)",
                "kind": "root",
            }
        raise ValueError(f"level tidak dikenal: {level}")

    def _model_fn(self, spec):
        import torch

        backbone = spec["backbone"]
        model, transform, device, _ = self.engine.models[backbone]
        rt = self.runtime

        def score(features):
            features = np.asarray(features, dtype=np.float32)
            if spec["kind"] == "leaf":
                distances = self.H.bank_distances(features, rt["leaf_bank"])
                return -distances.min(axis=1)
            if spec["kind"] == "group":
                idx = [rt["classes"].index(c) for c in spec["member_classes"]]
                sims = features @ rt["route_P"][idx].T
                return sims.max(axis=1)
            return 1.0 - features @ rt["root_centroid"]

        def fn(images):
            arr = np.asarray(images)
            if arr.ndim == 3:
                arr = arr[None]
            tensors = [transform(Image.fromarray(np.asarray(img, dtype=np.uint8)).convert("RGB"))
                       for img in arr]
            batch = torch.stack(tensors).to(device)
            with torch.no_grad():
                out = model.encode_image(batch) if hasattr(model, "encode_image") else model(batch)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                out = torch.nn.functional.normalize(out.float(), dim=1).cpu().numpy()
            return score(out).reshape(-1, 1)

        return fn

    # ------------------------------------------------------------------- shap
    def explain(self, image, record, max_evals=50):
        """Kembalikan dict: heatmap (PIL), description, seconds, base_value."""
        import shap

        spec = self._score_spec(record)
        arr = self._prepare(image)
        fn = self._model_fn(spec)
        masker = shap.maskers.Image(f"blur({self.blur},{self.blur})", arr.shape)
        explainer = shap.Explainer(fn, masker, output_names=["skor"])
        start = time.perf_counter()
        values = explainer(arr[None], max_evals=int(max_evals))
        seconds = time.perf_counter() - start
        heat = np.asarray(values.values)
        heat = heat.sum(axis=-1).sum(axis=-1)[0] if heat.ndim == 5 else np.asarray(heat)[0]
        base = np.asarray(values.base_values).ravel()[0]
        description = self._description(record, spec, base)
        pil = self._heatmap_pil(arr, heat, description)
        return {"heatmap": pil, "description": description, "seconds": seconds,
                "base_value": float(base), "max_evals": int(max_evals)}

    def explain_path(self, image_path, max_evals=50):
        record, image = self.engine.predict_file(image_path)
        out = self.explain(image, record, max_evals=max_evals)
        out["record"] = record
        out["image_path"] = str(image_path)
        return out

    # ------------------------------------------------------------ visualisasi
    def _description(self, record, spec, base):
        return ("**SHAP partition explainer** (image masker blur) — "
                f"level `{record['level']}`, hasil **{record['prediction']}**.\n\n"
                f"Yang dijelaskan: {spec['description']}. "
                f"Nilai dasar (base value) = {base:.4f}. "
                "Merah mendorong skor lebih tinggi, biru menurunkannya.")

    def _heatmap_pil(self, arr, heat, description):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import TwoSlopeNorm

        vmax = float(np.nanmax(np.abs(heat))) or 1.0
        norm = TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax)
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 5))
        axes[0].imshow(arr)
        axes[0].set_title("Gambar masukan")
        axes[0].axis("off")
        axes[1].imshow(arr)
        image = axes[1].imshow(heat, cmap="coolwarm", norm=norm, alpha=0.55)
        axes[1].set_title("SHAP per piksel (dijumlahkan per kanal)")
        axes[1].axis("off")
        fig.colorbar(image, ax=axes[1], fraction=0.046, pad=0.02,
                     label="kontribusi terhadap skor")
        plain = description.replace("**", "").replace("`", "")
        fig.suptitle(plain, fontsize=9.5, wrap=True)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=130)
        plt.close(fig)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

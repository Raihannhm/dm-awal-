"""Mesin inferensi app: runtime notebook + backbone dimuat sekali saat startup."""
from pathlib import Path
import sys
import tempfile

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.animal_gate import AnimalGate, apply_animal_gate  # noqa: E402
from app.src_loader import load_helpers  # noqa: E402
from extract_features import encode_paths, load_model  # noqa: E402


class ImageInputError(Exception):
    """Berkas upload tidak bisa dibaca sebagai gambar."""


class HosrEngine:
    def __init__(self, load_models=True):
        self.H = load_helpers("sec_00_setup.py", "sec_05_backbone_selection.py",
                              "sec_06_taxonomy.py", "sec_07_thresholds.py",
                              "sec_08_predict.py")
        globals_ = self.H.build_runtime.__globals__
        globals_["ART"] = ROOT / "outputs" / "artifacts"
        globals_["CFG"] = {"CONFIG_DIR": str(ROOT / "configs")}
        self.runtime = self.H.build_runtime()
        self.models = {}
        self.gate = None
        if load_models:
            names = {self.runtime["leaf_space"]["backbone"],
                     self.runtime["route_space"]["backbone"]}
            for name in names:
                self.models[name] = load_model(name)
            self.gate = AnimalGate()

    def _encode(self, backbone, path):
        model, transform, device, _ = self.models[backbone]
        return self.H.normalize(encode_paths(model, transform, device, [str(path)],
                                             batch_size=1))

    def predict_file(self, image_path):
        """Baca gambar (EXIF diputar benar), lalu prediksi; kembalikan (record, gambar)."""
        if not image_path:
            raise ImageInputError("Unggah satu gambar terlebih dahulu.")
        path = Path(image_path)
        if not path.is_file():
            raise ImageInputError("Berkas gambar tidak ditemukan.")
        try:
            with Image.open(path) as uploaded:
                image = ImageOps.exif_transpose(uploaded).convert("RGB")
        except Exception as exc:
            raise ImageInputError(
                f"Berkas tidak bisa dibaca sebagai gambar (rusak atau format tidak "
                f"didukung): {exc}") from exc

        gate_score = self.gate.score_image(image) if self.gate else None
        leaf_bb = self.runtime["leaf_space"]["backbone"]
        route_bb = self.runtime["route_space"]["backbone"]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                corrected = Path(tmp) / "upload.png"
                image.save(corrected, format="PNG")
                z = self._encode(leaf_bb, corrected)
                r = self._encode(route_bb, corrected)
        except Exception as exc:
            raise ImageInputError(f"Gagal memproses gambar: {exc}") from exc

        record = self.H.predict_batch(z, r, self.runtime)[0]
        if gate_score is not None:
            record = apply_animal_gate(record, self.runtime, gate_score)
        return record, image

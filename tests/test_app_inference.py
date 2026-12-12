import numpy as np
import pytest
from PIL import Image

from app.inference import HosrEngine, ImageInputError


@pytest.fixture(scope="module")
def engine():
    return HosrEngine(load_models=False)


def test_app_missing_path_has_clear_error(engine):
    with pytest.raises(ImageInputError, match="Unggah satu gambar"):
        engine.predict_file(None)


def test_app_corrupt_file_has_clear_error(tmp_path, engine):
    path = tmp_path / "rusak.jpg"
    path.write_bytes(b"bukan berkas gambar")
    with pytest.raises(ImageInputError, match="tidak bisa dibaca"):
        engine.predict_file(path)


def test_app_applies_exif_orientation(tmp_path, engine, monkeypatch):
    path = tmp_path / "hp.jpg"
    image = Image.new("RGB", (30, 10), (200, 50, 50))
    exif = Image.Exif()
    exif[274] = 6                     # EXIF orientation: putar 90 derajat
    image.save(path, exif=exif)

    leaf_dim = engine.runtime["leaf_bank"].shape[-1]
    route_dim = engine.runtime["route_P"].shape[1]
    monkeypatch.setattr(engine, "_encode", lambda backbone, _path:
                        np.zeros((1, leaf_dim if backbone == engine.runtime["leaf_space"]["backbone"]
                                  else route_dim), dtype=np.float32))
    _, preview = engine.predict_file(path)
    assert preview.size == (10, 30)

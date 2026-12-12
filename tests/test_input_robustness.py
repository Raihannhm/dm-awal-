import numpy as np
import pytest
import torch
from PIL import Image

from predict_support import H, make_runtime


class _DummyModel(torch.nn.Module):
    def forward(self, batch):
        return batch.mean(dim=(2, 3))


def _transform(image):
    image = image.resize((8, 8))
    array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return torch.from_numpy(array)


@pytest.fixture
def runtime(monkeypatch):
    import extract_features

    def fake_load_model(_name):
        return _DummyModel(), _transform, "cpu", "dummy"

    monkeypatch.setattr(extract_features, "load_model", fake_load_model)
    return make_runtime(dim=3)


def _save(tmp_path, name, mode, size, color):
    path = tmp_path / name
    Image.new(mode, size, color).save(path)
    return path


def test_grayscale_is_processed(tmp_path, runtime):
    record = H.predict_image(_save(tmp_path, "gray.png", "L", (16, 16), 120), runtime)
    assert record["level"] in {"leaf", "sub_cluster", "root", "out_of_domain"}


def test_transparent_rgba_is_processed(tmp_path, runtime):
    path = tmp_path / "rgba.png"
    Image.new("RGBA", (16, 16), (200, 100, 50, 0)).save(path)
    record = H.predict_image(path, runtime)
    assert record["level"] in {"leaf", "sub_cluster", "root", "out_of_domain"}


def test_very_small_image_is_processed(tmp_path, runtime):
    record = H.predict_image(_save(tmp_path, "tiny.png", "RGB", (1, 1), (10, 20, 30)),
                             runtime)
    assert record["level"] in {"leaf", "sub_cluster", "root", "out_of_domain"}


def test_corrupt_file_raises_clear_error(tmp_path, runtime):
    path = tmp_path / "corrupt.jpg"
    path.write_bytes(b"bukan berkas gambar")
    with pytest.raises(OSError) as excinfo:
        H.predict_image(path, runtime)
    assert "image" in str(excinfo.value).lower()

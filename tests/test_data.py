import io
import pickle
import tarfile

import numpy as np

from hosr.data import load_cifar10_images


def _tar_with(tmp_path, member_name, payload):
    path = tmp_path / "cifar.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo(f"cifar-10-batches-py/{member_name}")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    return path


def test_cifar_rejects_batch_with_wrong_md5(tmp_path):
    fake = pickle.dumps({b"data": np.zeros((10, 3072), np.uint8), b"labels": [0] * 10})
    images, reason = load_cifar10_images(_tar_with(tmp_path, "data_batch_1", fake), ["airplane"])
    assert images is None and "tidak ada batch" in reason


def test_cifar_missing_or_broken_archive(tmp_path):
    broken = tmp_path / "broken.tar.gz"
    broken.write_bytes(b"\x1f\x8b not really gzip")
    assert load_cifar10_images(broken, ["ship"])[0] is None
    assert load_cifar10_images(tmp_path / "missing.tar.gz", ["ship"])[0] is None

import io
import pickle
import tarfile

import numpy as np
from PIL import Image

from src_loader import load_helpers

H = load_helpers("sec_01_discovery.py", "sec_02_eda_duplikat.py", "sec_09_eval.py")


def _tar_with(tmp_path, member_name, payload):
    path = tmp_path / "cifar.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        info = tarfile.TarInfo(f"cifar-10-batches-py/{member_name}")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    return path


def test_cifar_rejects_batch_with_wrong_md5(tmp_path):
    fake = pickle.dumps({b"data": np.zeros((10, 3072), np.uint8), b"labels": [0] * 10})
    images, reason = H.load_cifar10_images(_tar_with(tmp_path, "data_batch_1", fake), ["airplane"])
    assert images is None and "tidak ada batch" in reason


def test_cifar_missing_or_broken_archive(tmp_path):
    broken = tmp_path / "broken.tar.gz"
    broken.write_bytes(b"\x1f\x8b not really gzip")
    assert H.load_cifar10_images(broken, ["ship"])[0] is None
    assert H.load_cifar10_images(tmp_path / "missing.tar.gz", ["ship"])[0] is None


def test_dup_groups_md5_and_phash():
    import pandas as pd

    df = pd.DataFrame({"md5": ["x", "x", "y", "z"],
                       "phash": [0b0, 0b1111111111, 0b11, 0b1111111111 << 30]})
    groups = H.build_dup_groups(df, phash_thr=6)
    assert groups[0] == groups[1]            # MD5 identik
    assert groups[2] == groups[0]            # pHash dekat dengan baris 0
    assert groups[3] != groups[0]
    assert groups.tolist() == [0, 0, 0, 1]   # nomor grup urut kemunculan


def test_phash_is_stable_for_resized_image():
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8))
    a, b = H.compute_phash(img), H.compute_phash(img.resize((128, 128)))
    assert H.hamming64(a, b) <= 6

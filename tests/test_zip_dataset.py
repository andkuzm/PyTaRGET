import zipfile

import pytest

from data_processing import zip_dataset as z


def test_zip_roundtrip_and_checksum(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.json"
    a.write_text("x|y\n" * 1000); b.write_text("{}")
    digest = z.make_zip(tmp_path / "out.zip", [a, b])
    with zipfile.ZipFile(tmp_path / "out.zip") as f:
        assert sorted(f.namelist()) == ["a.csv", "b.json"] and f.read("a.csv") == a.read_bytes()
    assert (tmp_path / "out.zip.sha256").read_text() == f"{digest}  out.zip\n" and digest == z.sha256_of(tmp_path / "out.zip")


def test_refuses_overwrite_and_duplicate_names(tmp_path):
    (tmp_path / "d1").mkdir(); (tmp_path / "d2").mkdir()
    for d in ("d1", "d2"): (tmp_path / d / "f.csv").write_text("1")
    (tmp_path / "out.zip").write_text("keep")
    with pytest.raises(SystemExit):
        z.main([str(tmp_path / "out.zip"), str(tmp_path / "d1/f.csv")])
    with pytest.raises(SystemExit):
        z.main([str(tmp_path / "new.zip"), str(tmp_path / "d1/f.csv"), str(tmp_path / "d2/f.csv")])
    assert (tmp_path / "out.zip").read_text() == "keep"

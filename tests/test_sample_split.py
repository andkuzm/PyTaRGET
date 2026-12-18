import json

from data_processing import sample_split as s


def test_sample_is_sorted_seeded_and_written_in_split_format(tmp_path):
    src = tmp_path / "valid.json"
    src.write_text("[\n" + ",\n".join(json.dumps({"i": i}) for i in range(20)) + "\n]\n")
    s.main(["--src", str(src), "--out", str(tmp_path / "o"), "--n", "5", "--seed", "7"])
    positions = json.loads((tmp_path / "o" / "valid_indices.json").read_text())
    rows = json.loads((tmp_path / "o" / "splits" / "test.json").read_text())
    assert positions == sorted(positions) and len(positions) == 5 and [r["i"] for r in rows] == positions
    s.main(["--src", str(src), "--out", str(tmp_path / "o2"), "--n", "5", "--seed", "7"])
    assert json.loads((tmp_path / "o2" / "valid_indices.json").read_text()) == positions

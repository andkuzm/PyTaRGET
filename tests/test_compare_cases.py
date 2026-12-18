import csv

from data_processing import compare_cases as c

HEADER = ["repository_name", "annotated_code", "relative_path", "broken_hash", "repaired_hash", "outdated_test_log", "test_name"]


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="|", quoting=csv.QUOTE_ALL)
        w.writerow(HEADER)
        for repo, test, b, r, code in rows:
            w.writerow([repo, code, "t.py", b, r, "log", test])


def test_equal_sets_ignore_order_and_text(tmp_path, capsys):
    write(tmp_path / "a.csv", [("o/r", "t1", "b1", "r1", "x\nmultiline"), ("o/r", "t2", "b1", "r1", "y")])
    write(tmp_path / "b.csv", [("o/r", "t2", "b1", "r1", "different text"), ("o/r", "t1", "b1", "r1", "z")])
    assert c.main([str(tmp_path / "a.csv"), str(tmp_path / "b.csv")]) == 0
    assert "shared 2 | only in first 0 | only in second 0" in capsys.readouterr().out


def test_differences_are_listed_per_repository(tmp_path, capsys):
    write(tmp_path / "a.csv", [("o/r", "t1", "b1", "r1", ""), ("o/q", "t1", "b1", "r1", "")])
    write(tmp_path / "b.csv", [("o/r", "t1", "b1", "r1", ""), ("o/r", "t9", "b1", "r1", "")])
    assert c.main([str(tmp_path / "a.csv"), str(tmp_path / "b.csv")]) == 1
    out = capsys.readouterr().out
    assert "shared 1 | only in first 1 | only in second 1" in out and "o/q: 1 only in first" in out and "o/r: 0 only in first, 1 only in second" in out

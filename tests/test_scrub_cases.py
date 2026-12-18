"""data_processing/scrub_cases.py: paths of the miner's machine and secret-looking strings are replaced, other text and columns stay byte for byte."""
import csv
import json
import sys

import pytest

from data_processing import scrub_cases as sc

HEADER = ["repository_name", "annotated_code", "outdated_test_log"]
RULES = sc.rules("kandrei")


def scrub(text, column="outdated_test_log"):
    return sc.scrub_text(text, column, RULES)


def test_miner_paths_become_placeholders():
    log = "/gpfs/helios/home/kandrei/repos_v2_pr59/slot2/pkg/mod.py:12: Error\nE   FileNotFoundError: /gpfs/helios/home/kandrei/.local/x"
    out = scrub(log)
    assert "kandrei" not in out and "/gpfs/" not in out
    assert out.startswith("<REPO>/slot2/pkg/mod.py:12: Error") and "<HOME>/.local/x" in out


def test_paths_are_only_changed_in_the_log_column():
    code = "path = '/gpfs/helios/home/kandrei/x'"
    assert scrub(code, "annotated_code") == code


def test_secret_shapes_are_replaced_in_every_column_and_the_replacement_is_clean():
    text = "k1=ghp_" + "A" * 36 + " k2=sk-ant-api03-" + "b" * 40 + " k3=AKIA" + "Z" * 16 + " k4=hf_" + "c" * 34
    for column in ("annotated_code", "outdated_test_log"):
        out = scrub(text, column)
        assert "AAAAAAAA" not in out and "bbbbbbbb" not in out and "ZZZZZZZZ" not in out and "cccccccc" not in out
        assert sc.leftovers(out, column, RULES) == []
    assert "ghp_<REDACTED>" in scrub(text) and "sk-ant-<REDACTED>" in scrub(text)


def test_private_key_block_is_removed():
    begin, end = "-----BEGIN RSA " + "PRIVATE KEY-----", "-----END RSA " + "PRIVATE KEY-----"      # built in pieces: the file itself must not look like a key to secret scanners
    out = scrub(f"a\n{begin}\nMIIabc\ndef\n{end}\nb", "annotated_code")
    assert "MIIabc" not in out and out.startswith("a\n") and out.endswith("\nb")


def test_ordinary_text_is_unchanged():
    text = "def test_x():\n    assert sk_learn('ask-me') == 'task-list'  # kandrei is not a path here\n"
    assert scrub(text, "annotated_code") == text


def test_file_roundtrip_counts_and_keeps_other_columns(tmp_path):
    source, target = tmp_path / "in.csv", tmp_path / "out.csv"
    rows = [["a/b", "line1\nline2 | pipe", "/gpfs/helios/home/kandrei/repos_v2_pr59/slot0/f.py:1\nghp_" + "x" * 30],
            ["c/d", "plain \"quoted\" code", "nothing here"]]
    with open(source, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="|", quoting=csv.QUOTE_ALL, lineterminator="\n")
        w.writerow(HEADER); w.writerows(rows)
    report = sc.scrub_file(source, target, user="kandrei")
    with open(target, newline="", encoding="utf-8") as f:
        out = list(csv.reader(f, delimiter="|"))
    assert out[0] == HEADER and len(out) == 3
    assert out[1][:2] == rows[0][:2] and out[2] == rows[1]
    assert out[1][2] == "<REPO>/slot0/f.py:1\nghp_<REDACTED>"
    assert report["input"] == "in.csv" and report["output"] == "out.csv"          # no directory in the report
    assert report["rows"] == 2 and report["rows_changed"] == 1
    assert report["replacements"]["miner_repo_dir"] == {"outdated_test_log": 1}
    assert report["columns_changed_by_secret_rules"] == ["outdated_test_log"]
    assert not (tmp_path / "out.csv.tmp").exists()


def test_cli_refuses_to_overwrite(tmp_path):
    source, target = tmp_path / "in.csv", tmp_path / "out.csv"
    source.write_text('"repository_name"|"annotated_code"|"outdated_test_log"\n')
    target.write_text("keep")
    with pytest.raises(SystemExit):
        sc.main([str(source), str(target)])
    assert target.read_text() == "keep"


def test_truncated_home_fragments_and_a_lone_key_header_go_too():
    log = "/gpfs/helios/home/kand.../x.py:1\n/gpfs/helios/home/k.../y\n-----BEGIN " + "PRIVATE KEY-----\n(no end)"
    out = scrub(log)
    assert "kand" not in out and "home/k" not in out and "<HOME>/..." in out
    assert "BEGIN" not in out and sc.leftovers(out, "outdated_test_log", RULES) == []

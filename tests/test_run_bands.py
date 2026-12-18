"""repository_search/run_bands.py: bands are searched in order, the band file lets a new run continue, an interrupted band is searched again."""
import pytest

from repository_search import run_bands


class FakeSearcher:
    def __init__(self, fail_at=None):
        self.calls, self.fail_at = [], fail_at

    def find_and_process_repositories(self, stars, size_start, size_end):
        if size_start == self.fail_at:
            raise KeyboardInterrupt
        self.calls.append((stars, size_start, size_end))


def test_bands_run_in_order_and_the_band_file_holds_the_next_start(tmp_path):
    s = FakeSearcher()
    assert run_bands.run(s, tmp_path, "t", 1000, 2000, 7000, 10) == 7000
    assert s.calls == [(10, 1000, 3000), (10, 3000, 5000), (10, 5000, 7000)]
    assert run_bands.first_band(tmp_path, "t", None) == 7000


def test_interrupted_band_is_repeated_by_the_next_run(tmp_path):
    s = FakeSearcher(fail_at=3000)
    with pytest.raises(KeyboardInterrupt):
        run_bands.run(s, tmp_path, "t", 1000, 2000, 7000, 10)
    assert s.calls == [(10, 1000, 3000)] and run_bands.first_band(tmp_path, "t", None) == 3000
    again = FakeSearcher()
    run_bands.run(again, tmp_path, "t", run_bands.first_band(tmp_path, "t", None), 2000, 7000, 10)
    assert again.calls[0] == (10, 3000, 5000)


def test_explicit_start_wins_and_default_is_zero(tmp_path):
    assert run_bands.first_band(tmp_path, "t", None) == 0
    run_bands.band_file(tmp_path, "t").write_text("5000")
    assert run_bands.first_band(tmp_path, "t", 1000) == 1000


def test_main_requires_token_and_version(monkeypatch, tmp_path):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        run_bands.main(["--version", "x"])


def test_main_wires_the_searcher(monkeypatch, tmp_path):
    made = {}

    class Searcher(FakeSearcher):
        def __init__(self, **kw):
            super().__init__()
            made.update(kw)
            self.repository_path = str(tmp_path / "repos")
    monkeypatch.setenv("GITHUB_TOKEN", "x" * 20)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_bands.search_module, "GitHubSearch", Searcher)
    run_bands.main(["--version", "t", "--workers", "3", "--size-start", "0", "--size-step", "10", "--size-max", "20", "--max-repos", "5"])
    assert made["workers"] == 3 and made["max_repositories"] == 5 and made["version"] == "t" and made["cwd"] == str(tmp_path)


def test_seed_replay_adds_unfinished_entries_with_their_commit_and_keeps_existing_ones(tmp_path):
    from repository_search import processed_log
    f = tmp_path / "processed.txt"
    processed_log.mark_done(f, "a/done", "c0")
    n = run_bands.seed_replay(f, ["a/x|c1", "# comment", "", "b/y|c2|ignored-marker", "a/done|c9", "nohead"])
    entries = processed_log.read_entries(f)
    assert n == 2
    assert entries["a/x"].in_progress and entries["a/x"].head == "c1" and entries["a/x"].marker == ""
    assert entries["b/y"].head == "c2" and entries["b/y"].in_progress
    assert not entries["a/done"].in_progress and entries["a/done"].head == "c0" and "nohead" not in entries


def test_replay_mode_does_not_search(monkeypatch, tmp_path):
    calls = []

    class Searcher(FakeSearcher):
        def __init__(self, **kw):
            super().__init__()
            self.repository_path = str(tmp_path / "repos")
            self.processed_file = tmp_path / "processed.txt"

        def find_and_process_repositories(self, **kw):
            calls.append(kw)

    (tmp_path / "start.txt").write_text("a/x|c1\n")
    monkeypatch.setenv("GITHUB_TOKEN", "x" * 20)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_bands.search_module, "GitHubSearch", Searcher)
    run_bands.main(["--version", "t", "--replay", str(tmp_path / "start.txt")])
    assert calls == [{"stars": 10, "search": False}]
    assert (tmp_path / "processed.txt").read_text().strip() == "a/x|c1|"
    assert not run_bands.band_file(tmp_path, "t").exists()

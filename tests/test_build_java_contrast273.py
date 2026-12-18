"""data_processing/build_java_contrast273.py: LGPL projects are left out, positions are kept, a missing licence is an error (no network: licences are given)."""
import pytest

from data_processing import build_java_contrast273 as b

META = {"population": {"solved_at_1": 2, "not_solved_at_1": 1},
        "cases": {"0": {"id": "a/x:1", "group": "solved_at_1", "repo": "a/x"}, "1": {"id": "b/y:2", "group": "not_solved_at_1", "repo": "b/y"},
                  "2": {"id": "a/x:3", "group": "solved_at_1", "repo": "a/x"}}}
ROWS = [{"ID": "a/x:1"}, {"ID": "b/y:2"}, {"ID": "a/x:3"}]


def test_lgpl_projects_are_dropped_and_the_old_position_is_kept():
    rows, meta = b.build(META, ROWS, {"a/x": "Apache-2.0", "b/y": "LGPL-2.1"})
    assert [r["ID"] for r in rows] == ["a/x:1", "a/x:3"]
    assert meta["cases"]["1"] == {"id": "a/x:3", "group": "solved_at_1", "repo": "a/x", "index300": 2, "license": "Apache-2.0"}
    assert meta["population"] == META["population"] and meta["excluded_licence"] == "LGPL"


def test_unknown_licence_is_an_error():
    with pytest.raises(RuntimeError):
        b.build(META, ROWS, {"a/x": "MIT", "b/y": None})


def test_licence_of_reads_spdx_id():
    class Response:
        status_code = 200
        def json(self): return {"license": {"spdx_id": "MIT"}}
    class Session:
        def get(self, *a, **k): return Response()
    assert b.licence_of("a/x", session=Session()) == "MIT"

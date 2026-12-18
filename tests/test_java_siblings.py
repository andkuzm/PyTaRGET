"""Removing repaired sibling tests from a Java workspace (local git repository, no network, no Maven)."""
from data_processing import agent_workspace_java as aj
from data_processing import java_siblings as js
from tests.test_agent_workspace_java import git

BEFORE = """package p;

public class FooTest {
    private static final String S = "{";

    @Test
    public void testA() {
        Foo.plus();
    }

    @Test(expected = X.class)
    public void testB() {
        Foo.old(); // }
    }

    @Test
    public void untouched() {
        Foo.same(new Object() { public String toString() { return "}"; } });
    }
}
"""
AFTER = BEFORE.replace("Foo.plus()", "Foo.add()").replace("Foo.old()", "Foo.fresh()")


def make(tmp_path):
    ws = tmp_path / "ws"
    d = ws / "src/test/java/p"
    d.mkdir(parents=True)
    git(ws, "init", "-q")
    (d / "FooTest.java").write_text(BEFORE)
    (d / "Helper.java").write_text("class Helper {}\n")
    (d / "UsesNew.java").write_text("class UsesNew {}\n")
    git(ws, "add", "-A"); git(ws, "commit", "-qm", "before")
    b = git(ws, "rev-parse", "HEAD").strip()
    (d / "FooTest.java").write_text(AFTER)
    (d / "Helper.java").write_text("class Helper { int fresh; }\n")
    (d / "OtherTest.java").write_text("class OtherTest { int x = 1; }\n")
    git(ws, "add", "-A"); git(ws, "commit", "-qm", "after")
    row = {"aPath": "src/test/java/p/FooTest.java", "bCommit": b,
           "aSource": {"startLine": 6, "code": "@Test\n    public void testA() {\n        Foo.add();\n    }"}}
    return ws, d, row


def test_java_methods_ignores_braces_in_literals_comments_and_annotations():
    assert [(n, t) for _, _, n, t in js.java_methods(BEFORE)] == [("testA", True), ("testB", True), ("untouched", True)]
    start, end = js.java_methods(BEFORE)[1][:2]
    assert BEFORE.split("\n")[start - 1].strip().startswith("@Test(expected") and BEFORE.split("\n")[end - 1].strip() == "}"


def test_remove_siblings_keeps_the_target_and_unchanged_methods(tmp_path):
    ws, d, row = make(tmp_path)
    state = js.remove_siblings(ws, row)
    text = (d / "FooTest.java").read_text()
    assert "Foo.add()" in text and "untouched" in text and "testB" not in text
    assert not (d / "Helper.java").exists() and not (d / "OtherTest.java").exists()
    assert "\n".join(text.split("\n")[state["lines"][0] - 1:state["lines"][1]]).strip() == row["aSource"]["code"]
    assert state["methods_removed"] == ["testB"] and js.leaked_lines(state) == 0


def test_resolve_errors_restores_what_the_target_needs_and_drops_other_users(tmp_path):
    ws, d, row = make(tmp_path)
    state = js.remove_siblings(ws, row)
    log = (f"[ERROR] {d}/FooTest.java:[8,9] cannot find symbol\n[ERROR]   symbol:   class Helper\n"
           f"[ERROR] {d}/UsesNew.java:[1,1] cannot find symbol\n  symbol: class OtherTest\n")
    assert js.resolve_errors(ws, state, js.compile_errors(log, ws))
    assert (d / "Helper.java").exists() and not (d / "UsesNew.java").exists() and not (d / "OtherTest.java").exists()
    assert state["restored"] == ["src/test/java/p/Helper.java"] and js.leaked_lines(state) == 1
    assert not js.resolve_errors(ws, state, js.compile_errors(log, ws))

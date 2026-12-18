"""
Remove the sibling tests (the OTHER tests repaired by the same commit) from a Java project at the repaired commit, so that an agent cannot copy their fix.

Removed: every other changed/added test file, and the changed or added @Test methods of the target's own file. A build with the REFERENCE method then decides what
else must happen (resolve_errors): a test file that no longer compiles without the removed code is removed too; a removed file that the target needs is restored
(if it was changed by the repair, that is a remaining leak and is counted). Changed non-test lines of the target's own file (helpers, fields, setup) stay.
"""
import re
from pathlib import Path

from data_processing import agent_workspace_java as aj

TEST_ANNOTATION = re.compile(r"@(?:[\w.]+\.)?(?:Test|ParameterizedTest|RepeatedTest|TestFactory|TestTemplate|Theory)\b")
NOT_METHODS = {"if", "for", "while", "switch", "catch", "synchronized", "try", "new", "return"}
LITERALS = re.compile(r'"""[\s\S]*?"""|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*[\s\S]*?\*/')
ERROR_LINE = re.compile(r"^\[ERROR\]\s+(/.+?\.java):\[(\d+),\d+\]\s*(.*)$")
SYMBOL_LINE = re.compile(r"^(?:\[ERROR\])?\s*symbol\s*:\s*\w+\s+(\w+)")


def _blank(text):
    return re.sub(r"[^\n]", " ", text)


def mask_java(text):
    """Same length and line breaks, with literals, comments and annotation arguments blanked (their braces must not count)."""
    masked = LITERALS.sub(lambda m: _blank(m.group()), text)
    out = list(masked)
    for m in re.finditer(r"@[\w.]+\s*\(", masked):
        depth, i = 1, m.end()
        while i < len(masked) and depth:
            depth += {"(": 1, ")": -1}.get(masked[i], 0)
            i += 1
        out[m.end():i - 1] = _blank(masked[m.end():i - 1])
    return "".join(out)


def java_methods(text):
    """[(first line, last line, name, is_test)], 1-based, annotations included; methods of anonymous classes inside a method are not listed."""
    masked = mask_java(text)
    found, end_of_last = [], 0
    for m in re.finditer(r"\b(\w+)\s*\([^(){};]*(?:\([^()]*\)[^(){};]*)*\)\s*(?:throws\s+[\w.<>,\s]+)?\{", masked):
        name = m.group(1)
        if m.start() < end_of_last or name in NOT_METHODS:
            continue
        before = masked[:m.start()]
        boundary = max(before.rfind(c) for c in ";{}")
        head = masked[boundary + 1:m.start()]
        if re.search(r"\bnew\s+(?:[\w.]+\.)?$", head) or "=" in re.sub(r"@[\w.]+\s*\([^)]*\)", "", head):
            continue
        depth, i = 1, m.end()
        while i < len(masked) and depth:
            depth += {"{": 1, "}": -1}.get(masked[i], 0)
            i += 1
        start = boundary + 1
        start += len(masked[start:]) - len(masked[start:].lstrip())
        is_test = bool(TEST_ANNOTATION.search(head)) or (name.startswith("test") and bool(re.search(r"\bpublic\s+void\s+$", head)))
        found.append((masked.count("\n", 0, start) + 1, masked.count("\n", 0, i) + 1, name, is_test))
        end_of_last = i
    return found


def changed_lines(dest, before_commit, path):
    """(new-side line numbers added/modified, positions after which lines were only deleted) of before_commit..HEAD for one file."""
    added, deleted_after = set(), set()
    for line in aj._run(["git", "diff", "-U0", before_commit, "HEAD", "--", path], cwd=dest).stdout.split("\n"):
        m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)
        if m:
            start, length = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
            if length:
                added.update(range(start, start + length))
            else:
                deleted_after.add(start)
    return added, deleted_after


def _code_lines(lines):
    """Number of lines that carry code (not blank, comment, import or a lone bracket)."""
    return sum(1 for l in lines if l.strip() and not re.match(r"^\s*(//|/\*|\*|import\s|[(){};]+\s*$)", l))


def remove_siblings(dest, row):
    """
    First removal in a clone at the repaired commit (history still there). Returns the state: target method lines (repaired text, in the new file), removed files,
    changed files {path: code lines the repair added}, methods removed from the target file, other changed code lines left in that file, changed test resources.
    """
    dest = Path(dest)
    target = row["aPath"]
    changed, resources = {}, 0
    for line in aj._run(["git", "diff", "--name-status", "--no-renames", row["bCommit"], "HEAD"], cwd=dest).stdout.splitlines():
        status, path = line.split("\t", 1)
        if status[0] == "D" or not aj.is_test_file(path):
            continue
        if not path.endswith(".java"):
            resources += 1
        elif path != target:
            added, _ = changed_lines(dest, row["bCommit"], path)
            lines = (dest / path).read_text(encoding="utf-8", errors="surrogateescape").split("\n")
            changed[path] = _code_lines([lines[n - 1] for n in sorted(added) if n <= len(lines)])
    for path in changed:
        (dest / path).unlink()

    text = (dest / target).read_text(encoding="utf-8", errors="surrogateescape")
    lines = text.split("\n")
    first, last = aj.method_range(row["aSource"])
    if "\n".join(lines[first - 1:last]).strip() != row["aSource"]["code"].strip():
        raise ValueError("the after method is not at its recorded lines (the repository state differs from the dataset)")
    added, deleted_after = changed_lines(dest, row["bCommit"], target)
    drop, names = set(), []
    for start, end, name, is_test in java_methods(text):
        if not is_test or not (end < first or start > last):
            continue
        if any(start <= n <= end for n in added) or any(start <= n < end for n in deleted_after):
            drop.update(range(start, end + 1))
            names.append(name)
    residual = _code_lines([lines[n - 1] for n in sorted(added - drop) if n <= len(lines) and not first <= n <= last])
    (dest / target).write_text("\n".join(l for n, l in enumerate(lines, 1) if n not in drop), encoding="utf-8", errors="surrogateescape")
    shift = sum(1 for n in drop if n < first)
    return {"lines": [first - shift, last - shift], "removed": sorted(changed), "changed": changed, "restored": [], "needed": [target],
            "methods_removed": names, "target_file_residual": residual, "changed_test_resources": resources}


def compile_errors(log, project):
    """{file path relative to the project: set of missing symbol names} from a Maven log."""
    errors, current = {}, None
    root = str(Path(project).resolve()) + "/"
    for line in log.split("\n"):
        m = ERROR_LINE.match(line)
        if m:
            path = str(Path(m.group(1)).resolve())
            current = path[len(root):] if path.startswith(root) else None
            if current:
                errors.setdefault(current, set()).update(re.findall(r"\b([A-Z]\w+)\b", m.group(3)))
            continue
        s = SYMBOL_LINE.match(line)
        if s and current:
            errors[current].add(s.group(1))
    return errors


def resolve_errors(dest, state, errors):
    """One step after a failed build: restore removed files that needed files reference, remove other test files that do not compile. False = nothing to do."""
    dest = Path(dest)
    stems = {}
    for path in state["removed"]:
        stems.setdefault(Path(path).stem, []).append(path)
    progress = False
    for path, symbols in errors.items():
        if not aj.is_test_file(path):
            continue
        if path in state["needed"]:
            for name in symbols:
                for gone in stems.get(name, []):
                    if gone in state["removed"]:
                        aj._run(["git", "checkout", "--quiet", "HEAD", "--", gone], cwd=dest)
                        state["removed"].remove(gone)
                        state["needed"].append(gone)
                        if gone in state["changed"]:
                            state["restored"].append(gone)
                        progress = True
        elif (dest / path).exists():
            (dest / path).unlink()
            state["removed"].append(path)
            progress = True
    return progress


def leaked_lines(state):
    """Changed (repaired) test code lines, outside the target method, still visible in the workspace."""
    return state["target_file_residual"] + sum(state["changed"][p] for p in state["restored"])

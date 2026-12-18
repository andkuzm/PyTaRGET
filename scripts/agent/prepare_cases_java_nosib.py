"""
Rebuild the Java agent cases of an earlier preparation with the sibling tests REMOVED (data_processing/java_siblings.py) and count how many still compile.
Per case: clone at the repaired commit, remove, build and run the test with the REFERENCE method (adjusting the removal up to --rounds times), then put the broken
method back, delete all build output, make the one-commit snapshot and run the broken test once. Writes manifest.json / warm.json in the layout of the agent runner,
nosib.json with the details. Needs the NETWORK and runs third-party build code: not on a login node. Resumable.
  PYTHONPATH=. ~/venv3.12/bin/python scripts/agent/prepare_cases_java_nosib.py --from ~/agent_java --root ~/agent_java_nosib
"""
import argparse
import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data_processing import agent_workspace_java as aj
from data_processing import java_siblings as js
from data_processing.java_plausibility import JavaPlausibility, SUCCESS, FAILURE, COMPILE_ERR, find_parent_pom

ap = argparse.ArgumentParser()
ap.add_argument("--from", dest="source", required=True)
ap.add_argument("--root", required=True)
ap.add_argument("--rounds", type=int, default=12)
ap.add_argument("--workers", type=int, default=4)
args = ap.parse_args()
source, root = Path(args.source).expanduser(), Path(args.root).expanduser()
rows = json.load(open(Path.home() / "eval_results_java_llm/contrast300/splits/test.json"))
old = json.loads((source / "manifest.json").read_text())
warm_old = json.loads((source / "warm.json").read_text())
ids = [i for i, e in old.items() if e["status"] == "ok" and warm_old.get(i) == "success"]
root.mkdir(parents=True, exist_ok=True)
load = lambda name: json.loads((root / name).read_text()) if (root / name).exists() else {}
manifest, warm, details = load("manifest.json"), load("warm.json"), load("nosib.json")
runner = JavaPlausibility(root / "jwork", timeout=600, m2=root / "m2", log_dir=None, mvn_opts="-Xmx1500m")
lock = threading.Lock()


def one(i):
    row, e, ws, log = rows[int(i)], old[i], root / "ws" / i, ""
    cls, method = aj.test_class_and_method(row)
    out, entry = {"repo": e["repo"]}, None
    try:
        shutil.rmtree(ws, ignore_errors=True)                       # only our own unfinished directory of an interrupted run
        aj.clone_repository(e["repo"], row["aCommit"], ws)
        state = js.remove_siblings(ws, row)
        for rounds in range(1, args.rounds + 1):
            status, log = runner.run_test(ws, Path(row["aPath"]), cls, method, forced_java=e["java"])
            if status == SUCCESS or not js.resolve_errors(ws, state, js.compile_errors(log, ws)):
                break
        out.update({"reference": status, "rounds": rounds, "removed_files": len(state["removed"]), "restored_changed_files": state["restored"],
                    "methods_removed": len(state["methods_removed"]), "target_file_residual": state["target_file_residual"],
                    "leaked_lines": js.leaked_lines(state), "changed_test_resources": state["changed_test_resources"]})
        if status == SUCCESS:
            aj.swap_method(ws, row, state["lines"], "before")
            lines = [state["lines"][0], state["lines"][0] + len(row["bSource"]["code"].split("\n")) - 1]
            aj._run(["git", "clean", "-fdxq"], cwd=ws)               # build output holds compiled copies of the removed repaired tests
            shutil.rmtree(ws / ".git")
            aj._run(["git", "init", "--quiet"], cwd=ws)
            aj._run(["git", "add", "-A", "-f"], cwd=ws)
            aj._run(["git", *aj.GIT_USER, "commit", "--quiet", "-m", "snapshot: failing test"], cwd=ws)
            broken, _ = runner.run_test(ws, Path(row["aPath"]), cls, method, forced_java=e["java"])
            aj._run(["git", "clean", "-fdxq"], cwd=ws)
            out["broken"] = broken
            pom = find_parent_pom(ws / row["aPath"], ws)
            module = str(pom.parent.relative_to(ws))
            command = f"mvn test -Dtest={cls}#{method}" if module == "." else f"mvn test -pl {module} --also-make -Dtest={cls}#{method}"
            entry = dict(e, ws=str(ws), command=command, verdict=broken, method_lines=lines, status="ok" if broken in (FAILURE, COMPILE_ERR) else f"not_prepared_{broken}")
        else:
            (root / "logs").mkdir(exist_ok=True)
            (root / "logs" / f"{i}.log").write_text(log)
            shutil.rmtree(ws, ignore_errors=True)
    except Exception as error:
        out.update({"reference": "error", "detail": repr(error)[:300]})
        shutil.rmtree(ws, ignore_errors=True)
    with lock:
        details[i] = out
        if entry:
            manifest[i], warm[i] = entry, SUCCESS
        for name, data in (("manifest.json", manifest), ("warm.json", warm), ("nosib.json", details)):
            (root / name).write_text(json.dumps(data))
        print(f"{len(details)}/{len(ids)} case {i} {e['repo']} reference={out['reference']} broken={out.get('broken')} leaked={out.get('leaked_lines')}", flush=True)


def by_repo(repo):                                                   # one repository after the other inside a thread (shared downloads)
    for i in ids:
        if old[i]["repo"] == repo and i not in details:
            one(i)


with ThreadPoolExecutor(args.workers) as pool:
    list(pool.map(by_repo, sorted({old[i]["repo"] for i in ids})))
print("finished", len(details), "of", len(ids))

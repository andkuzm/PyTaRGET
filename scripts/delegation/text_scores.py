"""EM, BLEU and CodeBLEU of the repaired test METHODS of a run against the reference (real) repair, next to the pass/fail scoring of score_task.py.
usage (Java environment with jCodeBLEU: ~/tarVenv/bin/python): PYTHONPATH=~/PyTaRGET text_scores.py <run workspace> <task dir>   -> JSON on stdout
Cases = test methods (class#name) that exist in the old tests and in the reference tests and whose text the real update changed. Candidate = the same method in the run's test root
(missing -> empty text, counts as a miss). EM = equal apart from whitespace; BLEU = corpus BLEU on whitespace tokens (fixed BLEU) ; CodeBLEU = jCodeBLEU (Java), both x100 as in
scripts/thesis_analysis/score_java_predictions.py. Also reported for the methods the run left byte-identical to the old test ('unchanged')."""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent.parent)]
from dtools import common  # noqa: E402


def method_texts(root):
    out = {}
    for f in sorted(Path(root).rglob("*.java")):
        text = f.read_text(errors="ignore"); lines = text.split("\n")
        for name, a, b in common.find_methods(text):
            out[f"{f.stem}#{name}"] = "\n".join(lines[a - 1:b])
    return out


def file_texts(root):
    return {str(f.relative_to(root)): f.read_text(errors="ignore") for f in sorted(Path(root).rglob("*.java"))}


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def scores(keys, cands, targets, old_texts):
    from data_processing.jCodeBLEU.bleu import corpus_bleu
    from data_processing.jCodeBLEU.code_bleu import calc_code_bleu
    safe = [c if c.strip() else "<empty>" for c in cands]
    return {"cases": len(keys), "em": round(100 * sum(norm(c) == norm(t) for c, t in zip(cands, targets)) / len(keys), 2),
            "missing": sum(not c.strip() for c in cands), "unchanged_from_old": sum(norm(c) == norm(o) for c, o in zip(cands, old_texts)),
            "bleu": round(100 * corpus_bleu([[t.split()] for t in targets], [c.split() for c in safe]), 2),
            "codebleu": round(100 * calc_code_bleu([targets], safe, lang="java"), 2)}


def main(ws, task):
    ws, task = Path(ws), Path(task)
    cfg = common.load_config(ws)
    old, ref = method_texts(task / "old_tests"), method_texts(task / "ref")
    root = ws / cfg["test_roots"][0]
    final = method_texts(root) if root.exists() else {}
    keys = sorted(k for k in old if k in ref and norm(old[k]) != norm(ref[k]))
    res = {"note": "methods: test methods in old and reference tests that the real update changed; files: test files that the real update changed and that existed before (missing file = empty text, a miss)"}
    res["methods"] = scores(keys, [final.get(k, "") for k in keys], [ref[k] for k in keys], [old[k] for k in keys]) if keys else {"cases": 0}
    rel = lambda d: d / cfg["test_roots"][0] if (d / cfg["test_roots"][0]).exists() else d
    oldf, reff = file_texts(rel(task / "old_tests")), file_texts(rel(task / "ref"))
    finf = file_texts(root) if root.exists() else {}
    fk = sorted(k for k in reff if k in oldf and norm(reff[k]) != norm(oldf[k]))   # files the real update ADDED are not expected from a repair
    res["files"] = scores(fk, [finf.get(k, "") for k in fk], [reff[k] for k in fk], [oldf[k] for k in fk]) if fk else {"cases": 0}
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))

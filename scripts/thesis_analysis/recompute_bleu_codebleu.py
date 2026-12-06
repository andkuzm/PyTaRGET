"""Recompute BLEU, CodeBLEU and EM of every saved prediction file with the FIXED BLEU (data_processing/{CodeBLEU,jCodeBLEU}/bleu.py, 2026-12-06) and append one JSON line per
folder to docs/results/bleu_codebleu_recomputed/<part>.jsonl (resumable: folders already in the file are skipped; delete the file to start over). Each record also holds the
values stored at the time of the original run (metrics.json) where there is one, so the effect of the fix is visible.
  parts:  ft  = fine-tuned models (Tester.compute_scores, best of beam)       run: PYTHONPATH=. ~/venv3.12/bin/python scripts/thesis_analysis/recompute_bleu_codebleu.py ft
          llm = Python LLM / agent folders (Tester_llm.compute_scores)         run: ... llm
  The Java part is scripts/thesis_analysis/java_codebleu.py (tarVenv; it writes java.jsonl when BLEU_JSONL is set).  Report: scripts/thesis_analysis/bleu_codebleu_report.py
Env: LIMIT=<n> scores only the first n cases (test runs; writes nothing unless OUT_DIR is set)."""
import glob, json, os, sys, types
from pathlib import Path
H = Path.home(); sys.path.insert(0, str(H / "PyTaRGET")); sys.dont_write_bytecode = True
from data_processing import prediction_files
from data_processing.test import Tester
from data_processing.llm_test import Tester_llm

part = sys.argv[1]
limit = int(os.environ.get("LIMIT", "0")) or None
out_dir = Path(os.environ.get("OUT_DIR") or (H / "PyTaRGET/docs/results/bleu_codebleu_recomputed")); out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / (f"{part}.jsonl" if not limit else f"{part}.limit{limit}.jsonl")
done = {json.loads(l)["folder"] for l in open(out)} if out.exists() else set()
if part == "ft":
    files = sorted(glob.glob(str(H / "eval_results*/*/0.8/test_predictions.json")) + glob.glob(str(H / "eval_results_perproject_trainfrac*/*/*/0.8/test_predictions.json")) + glob.glob(str(H / "eval_hparam_check/*/*/0.8/test_predictions.json")))
else:
    pats = ["eval_results_perproject_llm/*/*", "eval_inkling/python_full_*", "eval_inkling/sweep/*", "eval_inkling/token_limit/*", "eval_openrouter/contrast300_*", "eval_ablation/*", "eval_paid/*py*", "eval_smoke_llm/*", "eval_agent/*"]
    files = [str(Path(d) / "test_predictions.json") for pat in pats for d in sorted(glob.glob(str(H / pat))) if (Path(d) / "test_predictions.json").exists()]
for f in files:
    folder = str(Path(f).parent).replace(str(H) + "/", "")
    if folder in done: continue
    rec = {"folder": folder, "part": part}
    try:
        preds = [x for x in prediction_files.load(f) if part == "ft" or x.get("preds")][:limit]
        if not preds: continue
        r = Tester.compute_scores(None, preds) if part == "ft" else Tester_llm.compute_scores(types.SimpleNamespace(is_java=False), preds)
        rec |= {"cases": len(preds), "BLEU": r[0], "CodeBLEU": r[1], "EM": r[2], "EM_norm": r[3]}
        m = Path(f).parent / "metrics.json"
        if m.exists() and not limit:
            old = json.load(open(m)); rec["old"] = {k: old.get(k) for k in ("cases", "BLEU", "CodeBLEU", "EM")}
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    with open(out, "a") as fh: fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)

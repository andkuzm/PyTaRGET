"""EM, BLEU and CodeBLEU (Java, jCodeBLEU of the TaRGet pipeline, fixed BLEU) of a test_predictions.json of OUR run on TaRBench (eval_tarbench_cut), first k beams, next to the authors' PUBLISHED
CodeT5+ predictions on exactly the same test cases (matched by the case ID of splits/test.json). Same definition as Tester.compute_scores (EM@k = one of the first k equals the target; the scored
candidate is that match, else rank 1).  Run from ~/PyTaRGET in the Java environment:
  PYTHONPATH=. ~/tarVenv/bin/python scripts/thesis_analysis/score_java_predictions.py [experiment dir, default ~/eval_tarbench_cut/codet5p/0.8] [k ...]   (default k = 20)"""
import json, sys
from pathlib import Path
from data_processing.jCodeBLEU.bleu import corpus_bleu
from data_processing.jCodeBLEU.code_bleu import calc_code_bleu

exp = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "eval_tarbench_cut/codet5p/0.8"
ks = [int(a) for a in sys.argv[2:]] or [20]
rows = json.load(open(exp / "splits/test.json"))                    # index = the ID of our predictions; row["ID"] = TaRBench id
from data_processing import prediction_files
ours = prediction_files.load(exp / "test_predictions.json")
pub = {p["ID"]: p for p in json.load(open(Path.home() / "references/TaRGet_Results_download/TaRGet_Results/Best_on_TaRBench/test_predictions.json"))}
pairs = [(rows[p["ID"]]["ID"], p) for p in ours]
print(f"our cases {len(pairs)} of {len(rows)}; of them in the published predictions: {sum(i in pub for i, _ in pairs)}", flush=True)

def score(label, preds_by_case, k):
    targets, best, hits = [], [], 0
    for target, preds in preds_by_case:
        cand = preds[:k]
        match = next((c for c in cand if c == target), None)
        hits += match is not None
        best.append(match if match is not None else cand[0]); targets.append(target)
    best = [b if b.strip() else "<empty>" for b in best]
    bleu = 100 * corpus_bleu([[t.split()] for t in targets], [b.split() for b in best])
    cb = 100 * calc_code_bleu([targets], best, lang="java")
    print(f"{label:34s} k={k:<2d} cases {len(targets):5d}  EM {100 * hits / len(targets):5.2f}  BLEU {bleu:5.2f}  CodeBLEU {cb:5.2f}", flush=True)

for k in ks:
    score("ours (TaRBench cut to our size)", [(p["target"], p["preds"]) for _, p in pairs], k)
    score("published CodeT5+ (full 36k train)", [(pub[i]["target"], pub[i]["preds"]) for i, _ in pairs if i in pub], k)

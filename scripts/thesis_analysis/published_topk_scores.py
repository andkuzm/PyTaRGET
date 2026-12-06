"""EM, BLEU and CodeBLEU of the TaRGet authors' PUBLISHED CodeT5+ predictions on TaRBench (7103 test cases, 40 beams) when only the first k beams are used.
Same definition as data_processing/test.py (Tester.compute_scores): EM@k = one of the first k candidates equals the target; the candidate scored for BLEU / CodeBLEU is
the first exactly matching candidate among the first k, else the rank-1 candidate. A prefix of a 40-beam search is not the result of a k-beam search (see docs/thesis_references.md).
Run from ~/PyTaRGET in the Java environment (tree-sitter 0.20.1):  PYTHONPATH=. ~/tarVenv/bin/python scripts/thesis_analysis/published_topk_scores.py [k ...]   (default 1 5 10 20 40)"""
import json, sys
from pathlib import Path
from data_processing.jCodeBLEU.bleu import corpus_bleu
from data_processing.jCodeBLEU.code_bleu import calc_code_bleu

B = Path.home() / "references/TaRGet_Results_download/TaRGet_Results/Best_on_TaRBench"
pub = json.load(open(B / "test_predictions.json"))
ks = [int(a) for a in sys.argv[1:]] or [1, 5, 10, 20, 40]
print(f"cases {len(pub)}; beams per case: min {min(len(p['preds']) for p in pub)} max {max(len(p['preds']) for p in pub)}", flush=True)
for k in ks:
    targets, best, hits = [], [], 0
    for p in pub:
        cand = p["preds"][:k]
        match = next((c for c in cand if c == p["target"]), None)
        hits += match is not None
        best.append(match if match is not None else cand[0]); targets.append(p["target"])
    best = [b if b.strip() else "<empty>" for b in best]
    bleu = 100 * corpus_bleu([[t.split()] for t in targets], [b.split() for b in best])
    cb = 100 * calc_code_bleu([targets], best, lang="java")
    print(f"top-{k:<2d}  EM {100 * hits / len(pub):5.2f}  BLEU {bleu:5.2f}  CodeBLEU {cb:5.2f}", flush=True)

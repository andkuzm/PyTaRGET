"""Write docs/results/java_contrast273_bleu_codebleu.txt and ..._inkling.txt from docs/results/bleu_codebleu_recomputed/java.jsonl (java_codebleu.py with BLEU_JSONL set), recomputed with
the fixed BLEU of 2026-12-06. The earlier versions (pre-fix BLEU, up to 10 points too low) are in git history (commit before 943e65e). Run: python3 -I scripts/thesis_analysis/write_java_bleu_docs.py"""
import json
from pathlib import Path
R = Path.home() / "PyTaRGET/docs/results"
rows = [json.loads(l) for l in open(R / "bleu_codebleu_recomputed/java.jsonl")]
line = lambda r: (f"{r['folder']:22s} {r['variant']:6s} BLEU solved {r['BLEU']['solved_at_1']:5.1f} unsolved {r['BLEU']['not_solved_at_1']:5.1f} weighted {r['BLEU']['weighted']:5.1f} | "
                  f"CodeBLEU solved {r['CodeBLEU']['solved_at_1']:5.1f} unsolved {r['CodeBLEU']['not_solved_at_1']:5.1f} weighted {r['CodeBLEU']['weighted']:5.1f}")
fix = ("RECOMPUTED 2026-12-06 with the fixed BLEU (data_processing/jCodeBLEU/bleu.py had lost Fraction(..., _normalize=False) on Python 3.12 and scored 6-10 points too low; CodeBLEU 1.5-2.6 too low). "
       "Check: the same scorer gives BLEU 79.98 / CodeBLEU 79.36 on the authors' published predictions (paper 80.0 / 79.3), see published_topk_scores.txt. CodeBLEU still varies by about +-0.1 between runs.")
main = [r for r in rows if not r["folder"].startswith("inkling")]
head = ["Java contrast273: BLEU / CodeBLEU (jCodeBLEU, tarVenv), rank 1, per group and population-weighted - " + fix,
        "'as is' = whitespace tokens like the pipeline; 'retok' = both sides split into identifiers/symbols (spacing-independent). CodeT5+ = authors' published rank-1 predictions on the same cases.",
        "Script: scripts/thesis_analysis/java_codebleu.py (run: BLEU_JSONL=docs/results/bleu_codebleu_recomputed/java.jsonl PYTHONPATH=. ~/tarVenv/bin/python scripts/thesis_analysis/java_codebleu.py from ~/PyTaRGET), "
        "written by scripts/thesis_analysis/write_java_bleu_docs.py", ""]
(R / "java_contrast273_bleu_codebleu.txt").write_text("\n".join(head + [line(r) for r in main] + ["", "Exact match: docs/results/java_contrast273_em.txt (scripts/thesis_analysis/java_em.py, python3 -I)."]) + "\n")
(R / "java_contrast273_bleu_codebleu_inkling.txt").write_text("\n".join(["Java contrast273 with Inkling-2-Mini added (all models in one run) - " + fix, ""] + [line(r) for r in rows]) + "\n")
print(len(main), len(rows))

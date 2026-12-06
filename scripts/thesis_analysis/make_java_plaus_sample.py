"""Random sample of the TaRBench test cases for the Java plausibility run of OUR predictions (eval_tarbench_cut): writes <dir>/splits/test.json with the FULL rows of the authors' test.json
(hunk, paths, sources: the runner needs them) and <dir>/test_predictions.json with our predictions re-keyed to the position in that file, as data_processing/java_plausibility.py expects.
  python3 -I scripts/thesis_analysis/make_java_plaus_sample.py <N> [seed=7] [out dir, default ~/eval_tarbench_cut/codet5p/javaplaus_N<N>]"""
import json, random, sys
from pathlib import Path
H = Path.home(); sys.path.insert(0, str(H / "PyTaRGET")); sys.dont_write_bytecode = True
from data_processing import prediction_files
n = int(sys.argv[1]); seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
out = Path(sys.argv[3]) if len(sys.argv) > 3 else H / f"eval_tarbench_cut/codet5p/javaplaus_N{n}"
exp = H / "eval_tarbench_cut/codet5p/0.8"
pub = json.load(open(H / "references/TaRGet_Results_download/TaRGet_Results/Best_on_TaRBench/test.json"))
ours = prediction_files.load(exp / "test_predictions.json")
rows_ours = json.load(open(exp / "splits/test.json"))
assert len(pub) == len(rows_ours) and all(a["ID"] == b["ID"] for a, b in zip(pub, rows_ours)), "test order differs from the authors' test.json"
by_pos = {p["ID"]: p for p in ours}
chosen = sorted(random.Random(seed).sample(sorted(by_pos), n))
(out / "splits").mkdir(parents=True, exist_ok=True)
json.dump([pub[i] for i in chosen], open(out / "splits/test.json", "w"))
prediction_files.save([{"ID": k, "target": by_pos[i]["target"], "preds": by_pos[i]["preds"]} for k, i in enumerate(chosen)], out / "test_predictions.json")
json.dump({"seed": seed, "n": n, "source_positions": chosen, "ids": [pub[i]["ID"] for i in chosen]}, open(out / "sample.json", "w"))
print(out, n, "cases;", len({pub[i]["ID"].rsplit(":", 1)[0] for i in chosen}), "projects")

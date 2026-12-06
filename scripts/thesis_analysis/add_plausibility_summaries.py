"""Add the summaries of the plausibility_v3.json files of the v2 20% training-size runs to docs/results/plausibility_v3_summaries.json (key trainfrac_v2_20/<model>).
Run: python3 -I scripts/thesis_analysis/add_plausibility_summaries.py"""
import json
from pathlib import Path
H = Path.home(); target = H / "PyTaRGET/docs/results/plausibility_v3_summaries.json"
d = json.load(open(target))
for model in ("codet5p", "plbart", "codegen"):
    d[f"trainfrac_v2_20/{model}"] = json.load(open(H / f"eval_trainfrac_plaus_v2/{model}_f20/0.8/plausibility_v3.json"))["summary"]
json.dump(d, open(target, "w"), indent=1)
print(len(d), "entries")

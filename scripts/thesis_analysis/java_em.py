"""Exact match of the Java candidates (one per case) per model and group: whitespace-insensitive equality of the first answer with the reference (raw code);
over all 273 cases and over the 257 whose reference passes here. Weighted with the population sizes. Models: the five of the first runs, Inkling-2-Mini low and medium
(added 2026-12-06) and, as a reference, the authors' published CodeT5+ rank 1 on the same cases (same comparison). Writes docs/results/java_contrast273_em.txt.
Run: python3 -I scripts/thesis_analysis/java_em.py"""
import json, re
from pathlib import Path
H = Path.home(); R = H / "eval_results_java_llm"
raw = json.load(open(R / "contrast300/reference_raw.json")); m300 = json.load(open(R / "contrast300/subset_meta.json")); m273 = json.load(open(R / "contrast273/subset_meta.json"))["cases"]
union = json.load(open(H / "eval_java_plaus/union.json")); pop = m300["population"]; group = {int(i): v["group"] for i, v in m300["cases"].items()}
n = lambda s: re.sub(r"\s+", "", s)
SRC = {"qwen3coder": (R / "local/qwen3coder", 300), "gpt-oss-20b": (R / "local/gptoss20b", 300),
       "ernie-5.5-flash": (H / "eval_openrouter/java273_baidu_ernie-5.5-flash-preview_free", 273),
       "particle-1": (H / "eval_openrouter/java273_particle-ai_particle-1_free", 273),
       "nemotron-3-ultra": (H / "eval_openrouter/java273_nvidia_nemotron-3-ultra-550b-a55b_free", 273),
       "inkling low": (H / "eval_inkling/java273_low", 273), "inkling medium": (H / "eval_inkling/java273_medium", 273)}
PUB = H / "references/TaRGet_Results_download/TaRGet_Results/Best_on_TaRBench/test_predictions.json"
rows300 = json.load(open(R / "contrast300/splits/test.json"))
LINES = []
def say(text=""):
    print(text); LINES.append(text)
cases = {int(v["index300"]) for v in m273.values()}
pub = {x["ID"]: x for x in json.load(open(PUB))}
def hits(subset):
    out = {}
    for name, (p, sp) in SRC.items():
        d = json.load(open(p / "test_predictions.json")); hit = {}
        for k in d["ID"]:
            i = int(d["ID"][k]) if sp == 300 else int(m273[str(d["ID"][k])]["index300"])
            if i in subset: hit[i] = n(d["preds"][k][0]) == n(raw[str(i)])
        out[name] = hit
    out["CodeT5+ (published, ref.)"] = {i: n(pub[rows300[i]["ID"]]["preds"][0]) == n(raw[str(i)]) for i in subset if rows300[i]["ID"] in pub}
    return out
def run(subset, label):
    say(f"\n== EM (whitespace-insensitive) vs reference raw code, {label} ({len(subset)} cases)")
    for name, hit in hits(subset).items():
        g = {x: [sum(hit.get(i, False) for i in subset if group[i] == x), sum(1 for i in subset if group[i] == x)] for x in ("solved_at_1", "not_solved_at_1")}
        s, u = g["solved_at_1"][0] / g["solved_at_1"][1], g["not_solved_at_1"][0] / g["not_solved_at_1"][1]
        w = (pop["solved_at_1"] * s + pop["not_solved_at_1"] * u) / (pop["solved_at_1"] + pop["not_solved_at_1"])
        say(f"{name:26s} solved {g['solved_at_1'][0]}/{g['solved_at_1'][1]} {100*s:5.1f}%  unsolved {g['not_solved_at_1'][0]}/{g['not_solved_at_1'][1]} {100*u:5.1f}%  weighted {100*w:5.1f}%  all {sum(hit.values())}/{len(hit)} {100*sum(hit.values())/len(hit):.1f}%")
run(cases, "all 273")
run({i for i in cases if union.get(str(i), {}).get("status") == "evaluated"}, "reference passes here")
header = ("Java contrast subset (273 cases; 257 with a passing reference), rank 1, exact match - 2026-12-06. EM = the first answer equals the reference repair apart from whitespace (the models answer raw code, "
          "the reference is compared as raw code). 'solved' / 'unsolved' = solved / not solved at rank 1 by CodeT5+ (published), weighted with the population sizes 3468 / 3385 as in java_contrast273_results.txt. "
          "CodeT5+ (published, ref.) = the authors' rank-1 candidate on the same cases with the same comparison (their group definition makes its solved group 100% by construction for plausibility, not for EM). "
          "Script: scripts/thesis_analysis/java_em.py (python3 -I).")
(H / "PyTaRGET/docs/results/java_contrast273_em.txt").write_text(header + "\n" + "\n".join(LINES) + "\n")

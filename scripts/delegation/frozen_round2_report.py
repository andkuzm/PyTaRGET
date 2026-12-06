"""Writes docs/results/delegation_frozen_round2.md (+ a CSV copy of the run table) from ~/delegation_exp/{results_all.csv,batch_results.json,state.json} and
docs/results/delegation_frozen_round2_commits.json (full SHAs, dates and parent relation checked against GitHub on 2026-12-06).
usage: python3 -I scripts/delegation/frozen_round2_report.py"""
import csv
import json
import shutil
import statistics as st
from pathlib import Path

H = Path.home(); EXP = H / "delegation_exp"; DOCS = Path(__file__).resolve().parents[2] / "docs/results"
commits = json.loads((DOCS / "delegation_frozen_round2_commits.json").read_text())
rows = [r for r in csv.DictReader(open(EXP / "results_all.csv")) if r["task"].startswith("fresh_")]
res = json.loads((EXP / "batch_results.json").read_text())
CLEAN = ["fresh_exp4j", "fresh_cucrep", "fresh_graphhopper", "fresh_katharsis", "fresh_wikidata", "fresh_jmetal", "fresh_uadetector"]
FLAGGED = ["fresh_pac4j", "fresh_nfe"]
INVALID = {"fresh_neo4j": "the full test suite never reports a result (surefire exit 137 / NO TEST RESULT), also not for the task's own reference check",
           "fresh_graphwalker": "the task's own reference check executed only 7 tests (forked JVM killed under load); strict success is not meaningful"}
NAME = {"fresh_exp4j": "exp4j", "fresh_cucrep": "cucumber-reporting", "fresh_graphhopper": "graphhopper (core)", "fresh_katharsis": "katharsis-framework (katharsis-core)",
        "fresh_wikidata": "Wikidata-Toolkit (wdtk-datamodel)", "fresh_jmetal": "jMetal (jmetal-core)", "fresh_uadetector": "uadetector (uadetector-core)", "fresh_pac4j": "pac4j (pac4j-http)", "fresh_nfe": "nfe"}


def f(x):
    try: return float(x)
    except (TypeError, ValueError): return None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def fmt(x, d=1):
    return "n/a" if x is None else (f"{x:,.{d}f}" if d else f"{x:,.0f}")


for r in rows:
    b = res[r["run"]]
    r["solo"] = "__solo__" in r["run"]
    r["plausible"] = (b.get("failing") == 0) and not b.get("invalid")           # all tests of the old suite compile and pass (excluded environment failures not counted); 1 candidate = rank 1
    r["strict"] = bool(b.get("success")) and not b.get("invalid")


def sub(t, solo): return [r for r in rows if r["task"] == t and r["solo"] == solo]


def link(t):
    c = commits[t]; repo = c["repo"]
    return (f"[{repo}](https://github.com/{repo})", f"[{c['aCommit']['sha'][:10]}](https://github.com/{repo}/commit/{c['aCommit']['sha']})", f"[{c['bCommit']['sha'][:10]}](https://github.com/{repo}/commit/{c['bCommit']['sha']})")


def task_table(tasks):
    out = ["| task | repo | update commit (aCommit) | parent commit (bCommit) | runs solo / delegate | output tokens solo / delegate | input tokens solo / delegate | strict pass solo / delegate | plausible@1 solo / delegate |", "|---|---|---|---|---|---|---|---|---|"]
    for t in tasks:
        rp, ca, cb = link(t); s, d = sub(t, True), sub(t, False)
        cnt = lambda rs, k: f"{sum(r[k] for r in rs)}/{len(rs)}"
        out.append(f"| {NAME[t]} | {rp} | {ca} | {cb} | {len(s)} / {len(d)} | {fmt(mean([f(r['output_tokens']) for r in s]), 0)} / {fmt(mean([f(r['output_tokens']) for r in d]), 0)} | "
                   f"{fmt(mean([f(r['input_tokens_total']) for r in s]), 0)} / {fmt(mean([f(r['input_tokens_total']) for r in d]), 0)} | {cnt(s, 'strict')} / {cnt(d, 'strict')} | {cnt(s, 'plausible')} / {cnt(d, 'plausible')} |")
    return out


def quality_table(tasks, part):
    out = [f"| task | cases ({part}) | EM solo / delegate | BLEU solo / delegate | CodeBLEU solo / delegate |", "|---|---|---|---|---|"]
    for t in tasks:
        s, d = sub(t, True), sub(t, False); m = lambda rs, k: mean([f(r[f"text_{part}_{k}"]) for r in rs])
        cases = next((r[f"text_{part}_cases"] for r in s + d if r[f"text_{part}_cases"] != ""), "")
        out.append(f"| {NAME[t]} | {cases} | {fmt(m(s, 'em'))} / {fmt(m(d, 'em'))} | {fmt(m(s, 'bleu'))} / {fmt(m(d, 'bleu'))} | {fmt(m(s, 'codebleu'))} / {fmt(m(d, 'codebleu'))} |")
    return out


def run_table(tasks):
    out = ["| run | arm | strict | plausible@1 | test methods passed by name / test methods in the final suite | calls | output tok | input tok (total = uncached + cache-creation + cache-read) | file EM / BLEU / CodeBLEU | method EM / BLEU / CodeBLEU |", "|---|---|---|---|---|---|---|---|---|---|"]
    for t in tasks:
        for r in sorted([x for x in rows if x["task"] == t], key=lambda x: (not x["solo"], x["run"])):
            out.append(f"| {r['run'].replace('__deleg-S6-auto-repair__', '__delegate__')} | {'solo' if r['solo'] else 'delegate'} | {'yes' if r['strict'] else 'NO'} | {'yes' if r['plausible'] else 'NO'} | {r['tests_pass']} / {r['tests_total']} | {r['calls']} | {int(f(r['output_tokens'])):,} | "
                       f"{int(f(r['input_tokens_total'])):,} ({int(f(r['input_uncached'])):,} + {int(f(r['input_cache_creation'])):,} + {int(f(r['input_cache_read'])):,}) | {r['text_files_em']} / {r['text_files_bleu']} / {r['text_files_codebleu']} | {r['text_methods_em']} / {r['text_methods_bleu']} / {r['text_methods_codebleu']} |")
    return out


def pooled(tasks):
    s = [r for t in tasks for r in sub(t, True)]; d = [r for t in tasks for r in sub(t, False)]
    ps = lambda t, rs, k: sum(f(r[k]) for r in rs if r["task"] == t) / max(1, len([r for r in rs if r["task"] == t]))
    out = ["| measure (sum over tasks of the per-task mean) | solo | delegate | change |", "|---|---|---|---|"]
    for lab, k in (("output tokens", "output_tokens"), ("input tokens (total)", "input_tokens_total"), ("calls", "calls")):
        a = sum(ps(t, s, k) for t in tasks); b = sum(ps(t, d, k) for t in tasks)
        out.append(f"| {lab} | {a:,.0f} | {b:,.0f} | {100 * (b - a) / a:+.1f}% |")
    out.append(f"| strict pass (runs) | {sum(r['strict'] for r in s)}/{len(s)} | {sum(r['strict'] for r in d)}/{len(d)} | |")
    out.append(f"| plausible@1 (runs) | {sum(r['plausible'] for r in s)}/{len(s)} | {sum(r['plausible'] for r in d)}/{len(d)} | |")
    return out


LOWER, NOTLOWER = {}, {}
for k in ("output_tokens", "input_tokens_total", "calls"):
    LOWER[k] = [t for t in CLEAN if mean([f(r[k]) for r in sub(t, False)]) < mean([f(r[k]) for r in sub(t, True)])]
    NOTLOWER[k] = [NAME[t].split(" ")[0] for t in CLEAN if t not in LOWER[k]]
md = ["# Delegation experiment, second round with the frozen tool (new projects, TaRBench commit pairs)", "",
      "Generated by `scripts/delegation/frozen_round2_report.py` from `~/delegation_exp` (run table: `delegation_frozen_round2_runs.csv`; commit check: `delegation_frozen_round2_commits.json`). Date of the runs: 2026-12-06.", "",
      "## What was run", "",
      "- **Task** = one real commit pair of a Java/Maven project from TaRBench: the project at the update commit (aCommit) with the OLD tests of its parent commit (bCommit), which no longer compile or pass; the agent must bring the tests up to date. Every pair was checked against GitHub: the parent commit is the actual parent of the update commit, and the real repair (reference tests) passes in the sandbox.",
      "- **Solo arm**: a fresh Claude Sonnet 5.5 sub-agent repairs the tests itself (`tools/run_tests` only).",
      "- **Delegate arm** (frozen pipeline, strategy S6, context auto, verify repair): the same strong sub-agent calls `tools/repair`, which hands the failing test files to the local agentic delegate Inkling-2-Mini (vLLM + mini-SWE-agent in a no-network sandbox, Slurm job 4333561, reasoning effort low), rolls back and reviews; the strong agent reads nothing after ACCEPT unless the tool escalates.",
      "- **Tool version**: the delegation tools (`scripts/delegation/dtools`) are unchanged since commit c953c81 (freeze of 2026-11-28; the post-freeze fix acc6df4 is included). Changed since then and not part of the tool: the scorer (completeness check with up to 3 reruns, text scores) and the task builder (missing-artifact pattern).",
      "- Token counts are the **strong sub-agent's** only (summed over all its model calls, from its saved transcript); the delegate model's tokens are not included (local GPU, no cost). Input tokens = uncached + cache-creation + cache-read.",
      "", "## Definitions", "",
      "- **Strict score** (`score_task.py`): the module compiles, all tests of the old suite exist and pass (tests failing from the environment on the old code are excluded), no class has fewer tests or fewer assertions than the reference tests require, nothing under src/main or in a pom changed, and the test run is complete (at least 90% of the reference run's tests executed).",
      "- **plausible@1**: the single answer (the run's final test files) compiles and all tests of the old suite pass, without the quality checks of the strict score (no shrunk/weakened/source-modified test). One candidate per run, so @1 is the pass rate over runs.",
      "- **EM / BLEU / CodeBLEU** (`text_scores.py`): the run's final test code against the real repair (the reference tests of the real update commit). **File level** = test files that existed before and that the real update changed (the whole file text); **method level** = test methods that exist in the old and reference tests and that the real update changed. EM = equal apart from whitespace; BLEU = corpus BLEU on whitespace tokens with the fixed implementation; CodeBLEU = jCodeBLEU (Java). All x100. A repair that differs from the real one in wording is not wrong, so these measure similarity to the real update, not correctness.",
      "", "## Result: the 7 clean tasks (strict pass in both arms, complete test run)", ""]
md += task_table(CLEAN) + ["", "Pooled over these tasks:", ""] + pooled(CLEAN) + ["", "Pooled without graphhopper (its solo run alone is 13 M input tokens):", ""] + pooled([t for t in CLEAN if t != "fresh_graphhopper"]) + ["", "### Similarity to the real update, file level (primary)", ""] + quality_table(CLEAN, "files")
md += ["", "### Similarity to the real update, method level", ""] + quality_table(CLEAN, "methods")
md += ["", "## Two further tasks that were run but are not clean", "",
       "- **pac4j (pac4j-http)**: the real update moved five test classes to pac4j-core. The solo run deleted them (as the real update did) and passes; the delegate kept them in pac4j-http, where 9 of their tests fail with classpath errors (Guava, commons-codec in the sandbox), so its strict score and plausible@1 are NO. The delegate's check against the old code was unavailable.",
       "- **nfe**: both arms deleted two tests (`naoDevePermitirValorICMSComTamanhoInvalido`, `devePermitirValorICMSNulo` in `NFNotaInfoItemImpostoICMS40Test`) because the source change removed the `valorICMS` field. The real update's reference test file still contains both tests (7 test methods in old and reference), so the scorer flags the class as shrunk and strict is NO in both arms; plausible@1 is YES in both. 9 other tests fail from the environment (time-zone offset) on the old code too and are excluded.", ""]
md += task_table(FLAGGED) + ["", "### Similarity (file level)", ""] + quality_table(FLAGGED, "files") + ["", "## Tasks prepared but not usable", ""]
md += [f"- **{NAME.get(k, k.replace('fresh_', ''))}**: {v}. Its runs are kept in the CSV marked invalid and are not used above." for k, v in INVALID.items()]
md += ["- Failed preparation, never run: sniffy (60 of 69 old tests fail from the environment alone), fcrepo, cassandra-lucene-index, jooby, Achilles, spring-security-oauth (dependency download failed), byte-buddy (multi-module)."]
md += ["", "## All runs", ""] + run_table(CLEAN + FLAGGED)
md += ["", "## Caveats", "",
       "- 1-2 runs per arm and task (7 tasks, 24 clean runs); no significance claim. The runs of one task share the same commit pair and prompt.",
       "- The commit pairs come from TaRBench (2013-2022 commits of public projects), so the models may have seen the real repairs in training; the earlier frozen round (commons-lang, JSON-java, commons-compress) used commits from 2026. Treat this round as a check of the tool on more tasks, not as a clean estimate of unseen-project performance.",
       f"- Cost of the delegate arm against solo (mean per task): output tokens lower on {len(LOWER['output_tokens'])} of 7 tasks (higher on {', '.join(NOTLOWER['output_tokens'])}); total input tokens lower on {len(LOWER['input_tokens_total'])} of 7 (higher on {', '.join(NOTLOWER['input_tokens_total'])}); calls lower on {len(LOWER['calls'])} of 7 (higher or equal on {', '.join(NOTLOWER['calls'])}). The pooled saving is dominated by graphhopper (one very large solo run); see the second pooled table.",
       "- A lower cost came with lower similarity to the real repair on graphhopper (file CodeBLEU 78.3 vs 93.1, method EM 3.5 vs 65.2, one run pair); on the other tasks file CodeBLEU differs by at most 5 points (exp4j 90.4 vs 85.4), but exp4j's file EM falls from 25.0 to 0.0. Read the per-run table.",
       "- Several solo and delegate agents reported a flaky `tools/run_tests` (JVM killed under node load, exit 137, partial test counts). Round-2 runs of exp4j and cucumber-reporting were scored with partial counts at first; the scorer now reruns up to 3 times and requires a complete run, and those runs were rescored. graphwalker and neo4j could not be scored this way.",
       "- A strict pass does not show that the repaired tests are as good as the real ones (open issue in docs/thesis_plan.md); the text scores are only a similarity measure.",
       "- plausible@1 here (does the agent's final test code pass the old suite) is not the same measure as the plausible@1 of the model-prediction experiments (TaRGet-style: a model's candidate repairs are run in the test project); do not compare the numbers directly."]
(DOCS / "delegation_frozen_round2.md").write_text("\n".join(md) + "\n")
with open(DOCS / "delegation_frozen_round2_runs.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=[k for k in rows[0] if k not in ("solo", "plausible", "strict")] + ["plausible", "strict"], extrasaction="ignore"); w.writeheader(); w.writerows(rows)
print("written", len(md), "lines")

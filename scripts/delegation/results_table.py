"""One table of ALL scored delegation runs: task, repo, commit pair (aCommit = the project's update, bCommit = its parent, as in TaRBench), arm, repetition, outcome, and the strong sub-agent's token use
(output tokens, input tokens = uncached + cache-creation + cache-read, with the three parts), calls, plus the BLEU/CodeBLEU/EM numbers of ~/delegation_exp/text_scores.json where they exist.
Token parts come from the sub-agent transcripts (session tasks folders under /tmp/claude-*); they are cached in ~/delegation_exp/token_components.json so they survive the removal of /tmp. A run whose
transcript is gone and was never cached has empty input-token columns (batch_results.json only ever stored output tokens, 'work' and added context for it).
usage: results_table.py   -> ~/delegation_exp/results_all.csv and results_all.md"""
import csv
import glob
import json
import sys
from pathlib import Path

H = Path.home(); EXP = H / "delegation_exp"


def components(path):
    seen = {}
    for l in open(path, errors="replace"):
        try: d = json.loads(l)
        except ValueError: continue
        m = d.get("message") or {}
        if d.get("type") == "assistant" and m.get("usage"): seen[m.get("id") or d.get("uuid")] = m["usage"]
    u = list(seen.values())
    g = lambda k: sum(x.get(k, 0) or 0 for x in u)
    return {"calls": len(u), "input_uncached": g("input_tokens"), "input_cache_creation": g("cache_creation_input_tokens"), "input_cache_read": g("cache_read_input_tokens"), "output": g("output_tokens")}


def main():
    if not (EXP / "batch_results.json").exists() or not (EXP / "agent_map.json").exists():
        sys.exit("no registry of finished runs yet: register each run with its sub-agent id first (batch_report.py <run id> <agent id>), see the README, section 7")
    res = json.loads((EXP / "batch_results.json").read_text()); amap = json.loads((EXP / "agent_map.json").read_text())
    cache_f = EXP / "token_components.json"; cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    for run, agent in amap.items():
        if run in cache: continue
        hits = glob.glob(str(H / f".claude/projects/*/*/subagents/agent-{agent}.jsonl")) or glob.glob(f"/tmp/claude-*/*/*/tasks/{agent}.output")
        if hits: cache[run] = components(hits[0])
    cache_f.write_text(json.dumps(cache, indent=1))
    text = json.loads((EXP / "text_scores.json").read_text()) if (EXP / "text_scores.json").exists() else {}
    state = json.loads((EXP / "state.json").read_text())["runs"]
    rows = []
    for run, r in sorted(res.items()):
        task = run.split("__")[0]; meta = json.loads((EXP / "tasks" / task / "meta.json").read_text()) if (EXP / "tasks" / task / "meta.json").exists() else {}
        st = state.get(run, {}); c = cache.get(run, {}); t = text.get(run, {})
        tin = (c["input_uncached"] + c["input_cache_creation"] + c["input_cache_read"]) if c else ""
        row = {"run": run, "task": task, "repo": meta.get("repo", "synthetic"), "aCommit": meta.get("aCommit", ""), "bCommit": meta.get("bCommit", ""), "module": meta.get("module", ""),
               "arm": "solo" if "__solo__" in run else (st.get("strategy") or "delegate"), "delegate_model": r.get("delegate_model") or "", "rep": st.get("rep", run.rsplit("__r", 1)[-1]),
               "strict_success": r.get("success"), "tests_pass": r.get("pass"), "tests_total": r.get("total"), "weakened": len(r.get("weakened") or []), "calls": c.get("calls", r.get("calls", "")),
               "output_tokens": c.get("output", r.get("out", "")), "input_tokens_total": tin, "input_uncached": c.get("input_uncached", ""), "input_cache_creation": c.get("input_cache_creation", ""),
               "input_cache_read": c.get("input_cache_read", ""), "work_tokens": r.get("work", ""), "added_ctx": r.get("added_ctx", ""), "delegate_units": r.get("delegate_units", ""),
               "delegate_applied": r.get("delegate_applied", ""), "delegate_cost_usd": r.get("delegate_cost", ""), "delegate_unavailable": r.get("delegate_unavailable", "")}
        for part in ("methods", "files"):
            for k in ("cases", "em", "bleu", "codebleu"): row[f"text_{part}_{k}"] = (t.get(part) or {}).get(k, "")
        rows.append(row)
    with open(EXP / "results_all.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    cols = ["run", "repo", "aCommit", "bCommit", "strict_success", "tests_pass", "calls", "output_tokens", "input_tokens_total", "text_files_em", "text_files_bleu", "text_files_codebleu"]
    with open(EXP / "results_all.md", "w") as fh:
        fh.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows: fh.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")
    print(len(rows), "runs;", sum(1 for r in rows if r["input_tokens_total"] != ""), "with input tokens;", sum(1 for r in rows if r["aCommit"]), "with commits")


main()

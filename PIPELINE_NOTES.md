# Pipeline notes: changes and what they did (keep short, append new entries)

## Dataset v2_pr59 (mining -> filtering), numbers for the text
| Stage | Cases | Repos | Commit pairs | Max cases / pair |
|---|---:|---:|---:|---:|
| mined (`annotated_cases_v2_pr59.csv`, 10,086 repos searched) | 16,914 | 477 | 3,748 | 624 |
| `same_pair_error_change_cap` (cap 5), `..._filtered.csv` | 14,414 (-14.8%) | 477 | 3,748 | 182 |
| `environment_errors` | 14,363 (-0.3%) | 476 | 3,739 | 182 |
| `non_repairs`, `..._filtered_cap_clean.csv` (final) | 14,090 (-1.9%) | 476 | 3,691 | 182 |

Chain: `16914 -> 14414 -> 14363 -> 14090`. Reports with every number: `<csv>.report.json|md`.
Run: `python data_processing/filter_cases.py in.csv out.csv --cap 5 --steps same_pair_error_change_cap,environment_errors,non_repairs`
(streams the file, never modifies the input, refuses to overwrite). Details of each step: docstring of `data_processing/filter_cases.py`.
- Why the cap: one source change breaks many tests that are fixed by the same substitution (RxPY: 624 cases in one commit pair, 566 with the same error). Error text alone is not enough (58% of same-pair-same-error groups hide different edits), so the group key is (commit pair, final error line, token-substitution pattern).
- Environment errors are matched strictly (exception class anchored); `FileNotFoundError` is NOT dropped (135 cases stay, mostly tests of files they create themselves).
- Not filtered, known limitations: contamination (65% of cases are 2026 commits, 20% from agent/LLM-tooling repos), mirrored cases, local paths in logs, 31% of cases are tests repaired in more than one pair (split by test/repo if that matters).

### Why the mining funnel does not add up to the dataset (checked 2026-11-29)
The funnel log (`annotated_cases_v2_pr59_funnel.csv`, repeated header rows skipped) counts 11,043 cases; the mined CSV has 16,914. **Do not cite it as the funnel of the dataset.**
Per repository: 11,043 + 3,384 (27 repos with dataset rows but no funnel cases) + 3,198 (extra dataset rows in 25 repos) - 397 (extra funnel cases in 42 repos) - 314 (32 repos with funnel cases but no dataset rows) = 16,914. 383 of the 450 repos present in both agree exactly; no exact duplicate rows in the CSV.
Both causes below are **likely, not proven case by case**:
- Dataset higher (27 + 25 repos, 6,582 rows): `main_repository_miner.py` appends every case to the CSV as soon as it is found, but writes the funnel counters only after the whole
  search of the repository returns; an interrupted or failed attempt keeps its cases and loses its counters, and a resumed attempt counts only its own part. All 52 repos have an
  attempt that started without a final stage row (1 of the 383 equal ones, none of the 42). If so, ALL funnel counters (losses too) miss those attempts, not only the cases.
- Funnel higher (397 + 314): `repository_actions.py` counts a case before it is saved; `extract_and_annotate_code` returns "Error" (failed checkout, or no covered source) and
  `handle_case` then drops the case without a log line. No "could not be saved" line was found in the 7 mining logs still in `~/slurm`, and the silent path leaves no record per case.

## Search (repository_search) fixes
- GitHub ignores the size filter when two size qualifiers are combined (`size:>=A size:<B` returned the unfiltered 183,162 repos for every band): all bands returned the same top repos and the run idled ~12 h per run. Now `size:A..B-1`.
- Walking up from 0 KB found ~7,600 tiny repos (7,146 without tests, ~10 cases/h); starting at 1000 KB (`SIZE_START=1000`) gave ~160-250 cases/h and 45-55% no-test repos. Most case-producing repos are large (median ~8.5 MB).
- All GitHub calls have a timeout (10 s connect, 60 s read) and 5 retries (`http_get`).
- Earlier: per-file blocking, circuit breaker, REQUIRE_SOURCE_CHANGE (see ~/CLAUDE.md of the cluster account for the history).

## Evaluation robustness (data_processing)
- `atomic_io.py`: every saved file / checkpoint directory is written to a temp name and swapped in; SIGTERM becomes a clean interrupt.
- `train.py`: full state after every epoch in `checkpoint-last` (weights, optimizer, scheduler, RNG, stats); `train()` resumes and ends with the same weights as an uninterrupted run; a restart never overwrites `checkpoint-best` (a fresh run keeps the old one as `checkpoint-best.previous`).
- `test.py` (CodeT5+/PLBART/CodeGen) and `llm_test.py`: predictions saved atomically every N cases / every batch, runs continue with the missing cases; LLM sampling seeded per batch (default 1234) so a resumed run equals an uninterrupted one.
- Metrics print "over N/M cases" and warn when the run is incomplete; `login()` only with an explicit token.
- Tests: `tests/test_resume_training.py`, `test_resume_testing.py`, `test_atomic_io.py`, `test_prediction_files.py` run the real Encoder/Trainer/Testers on 28 real cases (`tests/data/tiny_cases.csv`) with tiny random models, including a real `kill -9`.

## Environment (Helios)
- CodeBLEU needs `tree-sitter==0.24.0` (installed in `~/venv3.12` on 2026-11-06 with `pip --python ~/venv3.12/bin/python install tree-sitter==0.24.0`); `tests/test_metrics_environment.py` tells a missing pin from a bug.
- No vLLM installed (venv3.12 has torch 2.9, transformers 4.50.3, no peft); GPU jobs need an explicit subtype: `--gres=gpu:a100-40g:1` (also a100-80g, h200-141g, b200-180g). Compute nodes reach huggingface.co and pypi.org.
- `Encoder` reads the whole CSV with pandas: encode the 6.6 GB file in a high-memory Slurm job, not in a 4 GB session.

## Split and evaluation runs (2026-11-06)
- Split (`Encoder.split`): by commit and in time, train (oldest commits, 80%) < validation (oldest ~25% of the held-out commits) < test; no commit is in two sets (checked on the final data: 11,248 train / 2,842 held-out cases, 0 broken commits in both; 40 held-out cases (1.4%) start from a commit that is the repaired commit of a train case; 94 repos in both, 25% of held-out cases from unseen repos). Before, validation was 25% of every held-out commit, so validation and test shared commits.
- `slurm/`: `submit_pipeline.sh [--gpu TYPE] MODEL...` submits encode -> train -> test per model (models in parallel, `afterok` chain); `smoke.sbatch` runs all three models on a 162-case sample with real models (1 epoch, 20 test cases) and prints time and peak RAM/GPU memory; `run_stage.py` is the entry point (exit status 75 = stopped by the time limit, start the same stage again). Defaults: CSV = final filtered file, OUT = `~/eval_results`, beam 20, 10 epochs, batch 8, lr 5e-5, early stop 3.
- Queue facts (2026-11-06, `sbatch --test-only`): partition `main` was estimated to start in December even for 2 CPUs, `amd` (same nodes) at once, so encode uses `amd`; GPU jobs need a subtype (`--gres=gpu:a100-80g:1`) and were estimated 22 h to 2 days away (b200/h200 first). Estimates change.
- Input window (decided 2026-11-06): CodeT5+ and PLBART 1024 tokens (`Eftt.MODEL_MAX_LENGTH`, `--max-length` overrides), CodeGen its own 2048. On a 162-case sample 41% of the cases fit in 512 (66/162) but 75% in 1024 (121/123 of 162); CodeGen keeps 87% (141/162). So models are tested on different subsets: compare them on the cases every model can encode. Expect roughly 10,600 usable cases at 1024 for the full data (extrapolated, the real encode gives the number).
- Decoder-only fix: the encoder filled all of CodeGen's window with input and left no room for the repair (13 of 141 cases survived, empty validation set); the input now gets two thirds of the window (`Encoder.max_input_tokens`).
- Smoke test submitted 2026-11-06 as job 3478688 on one H200 (`sbatch --gres=gpu:h200-141g:1 slurm/smoke.sbatch`); log `slurm/logs/smoke-3478688.out`, results `~/eval_smoke`. Read the per-stage "finished in ... peak RAM ... peak GPU memory" lines to set the time limits of the full runs.


## Plausibility run (2026-11-09)
- Fine-tuned results (test split, 20 beams): CodeT5+ BLEU 44.05 / CodeBLEU 50.40 / EM 11.95 (1556 cases), PLBART 44.81 / 51.21 / 4.93 after the decode fix (1604), CodeGen 46.82 / 51.94 / 8.43 (1886) (BLEU/CodeBLEU recomputed 2026-12-06 with the FIXED BLEU; the values first stored were 44.59 / 50.53, 46.57 / 51.64, 48.15 / 52.28; EM is unchanged; see docs/results/bleu_codebleu_recomputed.md). Training stops after epoch 1-2 (overfitting). PLBART's tokenizer put a space around `<NL>`/`<TAB>` when decoding; `Tester` now removes it (`restore_markers`, commit 14281e6). Odd indentation (not a multiple of 4) cannot be written by PLBART at all (its tokenization absorbs the odd space), caps its EM.
- `data_processing/plausibility_test.py` (commit 71dafdc and later): `python -m data_processing.plausibility_test --results ~/eval_results --models codet5p plbart codegen --workdir /tmp/... --workers 4 --k 5`. One child process per repository (own session/process group; everything it started carries `PLAUSIBILITY_TAG` and is killed with it), clone + venv in a scratch directory that is deleted afterwards, the three models' cases grouped by repository (clone, venv and control run shared), test splits streamed (3 GB files), results in `<model>/0.8/plausibility.json` (atomic, resumable). Tests run with a stripped environment (private HOME/TMPDIR, no tokens). A candidate that times out FAILS; a control that times out leaves the case out (`reference_fails`); a repository without a new result for 90 min is killed (`repo_timeout`).
- Verdict comes from pytest's junit file: a project with `addopts = -q` hides the `1 passed` line and every test looked like an error (this was ~40% of the cases in the first pilot, Thysrael/Horizon).
- Launch inside the session: `bash ~/slurm/run_direct_plausibility.sh <seconds> [args]` (hourly line in ~/slurm/status_plausibility.log, `python -I ~/slurm/plausibility_status.py [dir] [file]` prints a status line per model). Stop cleanly with SIGINT to the python (`kill -INT $(pgrep -f '[p]lausibility_test --results' | head -1)`); unfinished repositories simply run again next time.

### Plausibility results (run 2026-11-09 03:49 -> 07:21, top-5 candidates, ~1000-1400 cases/h)
All 112 repositories done; `~/eval_results/<model>/0.8/plausibility.json`. Per model (all test cases): CodeT5+ 1556 cases, 1410 evaluated, plausible@1 11.35 / @5 19.57; PLBART 1604, 1456, 1.24 / 7.35; CodeGen 1886, 1697, 6.54 / 16.62. Not evaluated: deleted-repair 14, reference fails 129-172 (about 40% collection errors from dependencies the allowlist does not cover, the rest tests that really fail at the repaired commit), setup failed 3. Candidate timeouts (counted as failures): 0 / 3 / 2.
On the 1321 cases that all three models have and that were evaluated for all: CodeT5+ 11.51 / 19.91, PLBART 1.21 / 7.65, CodeGen 6.13 / 16.65 (plausible@1 / @5, %). Caveat: the EM/BLEU/CodeBLEU of the testers are best-of-20-beams numbers (an exact match anywhere among the 20 beams counts), not top-1.

### Comparison with the TaRGet paper
Paper and repository are kept in `~/references/` (README there: citation, commit, how EM/PR are defined in their code, our corresponding numbers, and the list of differences). EM/BLEU/CodeBLEU are computed like theirs (best of beam). Their PR is best of up to 40 candidates (200 for PLBART) in Java/Maven; ours is the best of the top 5 of 20 in Python/pytest, so PR is not like for like; see the README for the full list.

### Extension run: plausibility for candidates 6-20 (hand-off, 2026-11-09)
- What: candidates 6-20 of the 20 beams for every case that was evaluated in the top-5 run (CodeT5+ 1410, PLBART 1456, CodeGen 1697 cases), results in `~/eval_results/<model>/0.8/plausibility_ranks6_20.json` (the top-5 files `plausibility.json` are untouched). The control run is skipped for these cases and a candidate whose text was judged in the top 5 keeps its verdict. Code: `--first-rank 5 --k 20 --extend plausibility.json` (commit 0079253), report: `PYTHONPATH=. venv3.12/bin/python -m data_processing.plausibility_report` (PR@1/5/10/20 and EM for our models and the paper's best model; cells for k=10/20 count only cases with verdicts up to k, the number is in brackets).
- State when the run was stopped cleanly (2026-11-09 11:04, no process or scratch left): only a few big repositories done (CodeT5+ 108, PLBART 29, CodeGen 242 cases of 1410/1456/1697), so the k=10/20 cells are tiny samples of the biggest repositories and mean nothing yet.
- Continue (finished cases are kept; start from `~/` inside a session with >= 4 CPUs, 16 GB): `bash ~/slurm/run_direct_plausibility.sh <seconds = session time left - 1800> --k 20 --first-rank 5 --extend plausibility.json --out-name plausibility_ranks6_20.json` via Bash run_in_background; expected about 4-8 h in total (first run of 5 candidates took 3.5 h with 1000-1400 cases/h). Recreate the health crons (30 min, 1 h, 2 h, 3 h, then every 3 h; compare case counts with the previous check, STALL on the first line). Stop cleanly with `kill -INT $(pgrep -f "[p]ython -u -m data_processing.plausibility_test --results" | head -1)`. When done: run the report and put the table into `~/references/README.md` and here.
- Not started: running the TaRGet repo with our parameters on TaRBench (Python 3.8 venv; `module` is not usable from the session shell, JDK 8/11/17 and Maven 3.6.3 in user space, A100 for their torch 1.12.1, batch 8 / input 1024, three models, PR on a fixed random sample of ~500 test cases). TaRBench and their published predictions/verdicts are already in `~/references/`.

### Extension run finished (2026-11-09 19:02): plausibility of candidates 6-20, all expected cases (1410 / 1456 / 1697)
Result files `~/eval_results/<model>/0.8/plausibility_ranks6_20.json`, numbers merged by `data_processing/plausibility_report.py` into `~/eval_results/plausibility_report.json`; the check below in `~/eval_results/plausibility_trivial_check.json`. Candidate timeouts (counted as failures): 2 / 0 / 5. PR@k in %, EM@k (indentation-normalized exact match of the reference among the top k) in brackets; our cases = evaluated cases; paper = its best model (CodeT5+, Java, 7,059 cases after dropping cases with >= 75% invalid verdicts, from its published verdicts):

| k | CodeT5+ (ours) | PLBART (ours) | CodeGen (ours) | paper CodeT5+ (Java) |
|---|---|---|---|---|
| 1 | 11.35 (5.74) | 1.24 (0.55) | 6.54 (2.30) | 50.29 (42.76) |
| 5 | 19.57 (9.72) | 7.35 (2.20) | 16.62 (5.77) | 63.78 (55.47) |
| 10 | 23.19 (11.06) | 11.26 (3.50) | 21.57 (7.13) | 67.45 (58.48) |
| 20 | 40.50 (12.20) | 32.83 (4.60) | 35.06 (8.31) | 71.20 (60.86) |

**Caveat for k = 20: the tail of the beam contains trivial "repairs".** PR@10 -> PR@20 jumps by 17 / 21 / 13 points while EM barely moves. Passing candidates per rank rise at the end of the beam (e.g. CodeT5+ ranks 16-20: 96, 138, 238, 141, 89 vs about 60-100 at ranks 6-15): many are only a comment, `pass` or a blank, which removes the failing statement so the test passes without testing anything (454 of 1983 passing CodeT5+ candidates, 914 of 1615 PLBART, 234 of 1697 CodeGen; none of them in the top 10). Weakened assertions (assertNotEqual, assertLessEqual, a bare call) also pass and are not detected by this check. PR@k without candidates that are only comments/pass/blank: PR@20 = 31.13 (CodeT5+), 17.45 (PLBART), 30.52 (CodeGen); PR@1/5/10 are unchanged. The paper's published verdicts show a similar late rise (PR@20 71.2 -> PR@40 80.0 while EM goes 60.9 -> 66.1), so the same question applies to its deep-beam numbers; I did not check their candidates. For the thesis: report PR@1/5/10 as they are, and PR@20 only together with this caveat (or the comment-free number).

### Is the paper's PR inflated by trivial candidates too? (checked 2026-11-09 on their published predictions and verdicts, CodeT5+, 7,059 cases)
Yes, at the end of the beam. Passing candidates per rank are flat at about 600-800 for ranks 6-37, then rise at the last ranks (ranks 38/39/40: 959 / 1198 / 1461), exactly where our own beams show the same effect. PR@k jumps 73.0 (k=30) -> 80.1 (k=40). Candidates that are only a blank or a comment (the dataset's own `// Deleted` marker included; these delete the failing statement so the test passes without checking it; stays valid when the reference is a deletion itself, 250 cases) account for 1,407 of 14,459 passing candidates at ranks >= 21 and for 1,223 of the passing candidates at ranks 38-40. Excluding them: PR@1/5/10/20/30/40 = 50.0 / 63.6 / 67.3 / 71.1 / 72.8 / 77.8 (raw 50.3 / 63.8 / 67.4 / 71.2 / 73.0 / 80.1). So up to k=30 trivial candidates are negligible (<= 0.3 pts), and 2.3 of the 7.1 points between k=30 and k=40 are trivial; the remaining rise at ranks 38-40 is non-trivial-looking but degenerate (a random sample of 12 cases whose first success is at rank >= 21 and which have no exact match anywhere: 3 `// Deleted`, 1 blank, 4 weakened statements such as dropping an argument matcher or replacing a computed value with `ZonedDateTime.now()`, 4 plausible alternative assertions). Consequence: compare our PR@k with theirs for k <= 20 (their 71.2 is robust: PR@20 trivial-free 71.1), and treat their headline 80.0 (k = 40) with the same caveat as our PR@20. Our own k = 20 is the case where the tail effect is much larger (PR@20 40.5 -> 31.1 without comment/pass/blank candidates for CodeT5+).

### Per-project split (the TaRGet paper's split), added 2026-11-09
`Encoder(split_mode="per_project")` / `Eftt(split_mode=...)` / `run_stage.py --split-mode per_project` (commit follows 0d9d435): inside every repository the older commits are train (about 80% of the repository's cases), the next ones validation (5%), the newest test; a commit goes to the set where the middle of its cases lies; a repository's first commit is always train, so every repository in valid/test is also in train. Default stays the global chronological split. On the final 14,090 cases (before the length filter): global split 11,248 / 677 / 2,165 (test: 111 repositories, 16.2% of test cases from repositories not in train, top-3 repositories 28.7% of test, test dates 2026-10-09..2026-11-02); per-project split 11,598 / 677 / 1,815 (82.3 / 4.8 / 12.9%; test: 243 repositories, 0% unseen, top-3 8.8%, test dates 2012..2026 because old repositories contribute old test cases). No model was trained on the per-project split yet; use a NEW out directory (the global results live in `~/eval_results`).

### Per-project split run queued (2026-11-09 evening, session job 3551094 was ended afterwards)
`OUT=~/eval_results_perproject SPLIT_MODE=per_project slurm/submit_pipeline.sh --gpu h200-141g codet5p plbart codegen` -> jobs encode/train/test codet5p 3579892/3579893/3579894, plbart 3579895/3579896/3579897, codegen 3579898/3579899/3579900 (afterok chains), then `plausibility` job 3579910 (`--dependency=afterok:3579894:3579897:3579900`, partition amd, 8 CPUs, 32 GB, 20 h; top 5 candidates, then candidates 6-20, results `plausibility.json` and `plausibility_ranks6_20.json` in each model directory). Same hyper-parameters as the global runs (beam 20, 10 epochs, batch 8, lr 5e-5, early stop 3, 1024/2048 token windows). Results land in `~/eval_results_perproject/<model>/0.8/` (the global results in `~/eval_results` are untouched). Logs: `PyTaRGET/slurm/logs/{encode,train,test}-<model>-<jobid>.out`, `plausibility-3579910.out`.
- Check: `squeue -u kandrei`; `sacct -j <ids> -X --format=JobID,JobName%20,State,Elapsed`; the metrics line `metrics: {...}` at the end of each test log; plausibility status `python -I ~/slurm/plausibility_status.py ~/eval_results_perproject plausibility.json` (and `plausibility_ranks6_20.json`); final table `cd ~/PyTaRGET && PYTHONPATH=. ../venv3.12/bin/python -m data_processing.plausibility_report --results ~/eval_results_perproject --out ~/eval_results_perproject/plausibility_report.json`, and the trivial-candidate check for k = 20 (script in the job tmp of 2026-11-09, logic: ignore candidates that are only comment/pass/blank).
- If the plausibility job hits its time limit it stops cleanly (SIGTERM 5 min before): submit it again without `--dependency` (results resume): `OUT=~/eval_results_perproject sbatch slurm/plausibility.sbatch`. If a train/test job hits its limit (exit status 75), submit the same stage again (`--from train`/`--from test` of `submit_pipeline.sh`, same OUT and SPLIT_MODE).

### Idea (user, 2026-11-09, not started): CodeT5+ on THEIR data (TaRBench) cut down and split like ours
Goal: separate the effect of the data/split from language and model. Needs the TaRGet-repo setup (Python 3.8 venv, torch 1.12.1 -> A100 only, batch 8 / input 1024 as agreed; PR additionally JDK 8/11/17 + Maven 3.6.3 in user space and clones of the Java projects). Open decisions: (1) how to cut TaRBench to our size (14,090 cases): random sample of cases, whole projects, or the newest commits; (2) our global chronological split by commit (train oldest 80%, validation oldest 25% of the rest) applied to that subset, optionally next to their per-project split; (3) which metrics: EM / BLEU / CodeBLEU of their `eval.py` (cheap) first, PR on a fixed random sample of the test cases afterwards (Maven runs are slow). TaRBench and their published predictions/verdicts are in `~/references/`.


## Corrected plausibility, modern models and the contrast subset (2026-11-10 .. 2026-11-16; code commit dff6219 and later)
Docs and data for this section: `docs/thesis_references.md` (paper comparison and the related-work research of 2026-11-16),
`docs/openrouter_free_models_contrast_eval.md`, `docs/results/` (summaries of every `plausibility_v3.json`, the contrast-subset metadata and
results), `docs/dataset_filter_reports/`, scripts in `scripts/thesis_analysis/`.

### What changed in the scoring (`data_processing/plausibility_test.py`)
- `patch_source`: a whole-method repair whose first line is stripped of its indentation (dataset format) no longer gets its body indented one level too
  deep (collection error for every class method). Margin on all lines first; only when the result is not valid Python, on the first line alone.
  Reference-as-prediction check (before the fix, 1058 cases from 243 repositories): 915 of 918 evaluated cases pass; the 3 errors were this bug.
- `--span-control`: every case is also run with the repaired span replaced by `pass`. "pass" = the test does not need the span (not discriminating, about
  35-40% of evaluated cases); a span inside a statement cannot be removed on its own and is recorded as `unparseable` (unknown).
- Checked score (`plausible@1_checked`, `plausible@k_checked`): a pass counts when the test needs the span, or the candidate still contains an
  assertion whenever the reference does. It does not detect a weakened assertion (`assert parsed` for a specific equality).
- `--run-reference` (audit option), verdict stability v2 vs v3 of the LLM runs: 3 distinct flaky tests (ppt-master rate-limit backoff, a round-robin
  task assignment test), about 0.1% of verdicts. Blind audits (6 sampled cases per hour, own expectation first): all sampled verdicts reproduced.

### Fine-tuned models, per-project split, corrected scoring (top 5 of 20 beams; `~/eval_results_perproject/<model>/0.8/plausibility_v3.json`)
| model | cases | evaluated | plain @1 / @5 | checked @1 / @5 |
|---|---|---|---|---|
| CodeT5+ | 1293 | 1100 | 15.45 / 26.55 | 15.36 / 26.36 |
| PLBART | 1342 | 1145 | 3.06 / 7.60 | 3.06 / 7.42 |
| CodeGen | 1585 | 1324 | 7.85 / 17.52 | 7.70 / 16.99 |

### Zero-shot LLMs (vLLM, prompt v1, 5 samples at temperature 0.7; Qwen3-Coder-30B-A3B-Instruct, gpt-oss-20b with low reasoning effort)
Matched set (1155 cases that all three fine-tuned models encode, 1024-token CodeT5+ context) and full per-project test set (1768 cases, up to 24k-token prompts):
| set | model | evaluated | plain @1 / @5 | checked @1 / @5 |
|---|---|---|---|---|
| matched | Qwen3-Coder | 981 | 17.02 / 19.27 | 16.62 / 18.86 |
| matched | gpt-oss-20b | 981 | 17.43 / 29.87 | 15.70 / 27.12 |
| full | Qwen3-Coder | 1464 | 20.01 / 22.95 | 18.37 / 20.90 |
| full | gpt-oss-20b | 1464 | 18.72 / 32.38 | 16.60 / 28.35 |
Five models on the 975 matched cases evaluated for all (plain @1 / @5 | checked @1 / @5): CodeT5+ 16.41 / 28.00 | 16.31 / 27.79; PLBART 3.18 / 7.90 | 3.18 / 7.79;
CodeGen 8.31 / 17.85 | 8.10 / 17.44; Qwen3-Coder 17.13 / 19.38 | 16.72 / 18.97; gpt-oss-20b 17.54 / 30.05 | 15.79 / 27.28.
Qwen's five samples are nearly identical (rank 5 barely above rank 1). gpt-oss needs `--reasoning-effort low` and answer parsing after `assistantfinal`.

### Contrast subset (300 cases: 150 solved by at least one of the five models above in its top 5 by the checked rule, 150 solved by none)
Weighted overall estimate = (438 x solved-group rate + 537 x unsolved-group rate) / 975 (population sizes of the 975 cases scored for all five). Rank 1, one candidate:
| model | solved group | unsolved group | weighted | empty answers left |
|---|---|---|---|---|
| nemotron-3-ultra (free) | 95/150 | 13/150 | 33.2% | 3 |
| particle-1 (free) | 91/150 | 15/150 | 32.8% | 2 |
| ernie-5.5-flash (free) | 77/150 | 11/150 | 27.1% | 45 |
| Qwen3-Coder | 59/150 | 0 | 17.7% | |
| gpt-oss-20b | 58/150 | 0 | 17.4% | |
| CodeT5+ | 57/150 | 0 | 17.1% | |
| CodeGen | 31/150 | 0 | 9.3% | |
| PLBART | 15/150 | 0 | 4.5% | |
Error of the weighted estimate about +-2 points. No credit was used (only `:free` models; the runner refuses other slugs). Contamination of recent models is possible.
First-pass numbers before the empty-answer retry (16384 tokens): ernie 24.7%, particle-1 32.5%, nemotron 31.3%.

### Open items
OpenRouter models with 5 candidates (rank-5 comparison) and a paid model (credit and approval first); fine-tuned models were not re-scored on the contrast subset
(they define the groups); results of the old global split in `~/eval_results` were not re-scored; read the originals of the related-work papers (see docs/thesis_references.md).


## Training-size experiment (paper RQ3.1) and hyper-parameter check (2026-11-16/17)
Details, decisions and the commands to finish the scoring: docs/thesis_plan.md ("Status update 2026-11-17"), curve data: docs/results/trainfrac_curve.json.
Subsets keep the newest commits of every project; total shares 27-28% (floor, every project keeps one commit), 40%, 60%, 80% of the training set; validation and test identical to the full per-project run.
| model | 28% | 40% | 60% | 80% | 100% | (exact match; test cases 1293 / 1342 / 1585) |
|---|---|---|---|---|---|---|
| CodeT5+ | 9.67 | 15.24 | 14.46 | 18.02 | 18.87 | plausible @1/@5 plain: 6.88/11.23, 12.59/18.57, 13.68/20.74, 16.12/26.27, 15.45/26.55 |
| PLBART | 5.07 | 6.71 | 8.72 | 7.75 | 7.82 | plausible @1/@5 plain: 1.48/7.22, 2.96/7.22, 3.13/8.36, 1.65/8.01, 3.06/7.60 |
| CodeGen | 8.77 | 11.29 | 11.17 | 11.80 | 12.81 | plausible @1/@5 plain: 2.26/15.62, 5.74/15.77, 7.92/16.75, 7.40/16.68, 7.85/17.52 |
Hyper-parameters (CodeT5+, full set): the paper's lr 1e-5 / 4 epochs / early stop 1 with batch 1 gives EM 17.79 (baseline 18.87), with batch 8 it collapses (EM 4.33); the epoch-5 checkpoint equals the epoch-2 one (EM 18.95). The baseline (lr 5e-5, batch 8, early stop 3) is kept.

### 20% point, version 2 (2026-12-06): a true 20%
The "20%" point above is really 27-28% because every project keeps its newest commit (floor). Version 2 drops the projects that have NO validation or test case first (most commits first; `select_recent_per_project(..., protected=...)`, `make_trainfrac_dirs --drop-train-only`), then trims the rest as before. For CodeT5+ this leaves 245 of 458 projects (1,723 cases, 342 commits, exactly 20.0%); the 40/60/80% subsets would also lose the 213 train-only projects (about 13.6% of the cases), so only the 20% point was rerun, as one job per model (`slurm/trainfrac20_v2.sbatch`, H200, jobs 4330240-4330242, output `~/eval_results_perproject_trainfrac_v2/20/<model>/0.8/`). Same test sets (1293 / 1342 / 1585 cases), fixed BLEU, seed 1234, one run each:
| model | train cases / projects | EM | BLEU | CodeBLEU | old 28% point (EM / BLEU / CodeBLEU) |
|---|---|---|---|---|---|
| CodeT5+ | 1,723 / 245 | 9.44 | 40.46 | 43.14 | 9.67 / 40.64 / 43.36 |
| PLBART | 1,768 / 249 | 3.13 | 41.28 | 46.74 | 5.07 / 42.02 / 47.47 |
| CodeGen | 2,050 / 259 | 9.78 | 35.49 | 41.93 | 8.77 / 47.57 / 52.54 |
Plausibility of the v2 20% runs (scored 2026-12-06, all 4,220 cases, top 5, span control; summaries in `docs/results/plausibility_v3_summaries.json` keys `trainfrac_v2_20/<model>`, curve in `docs/results/trainfrac_curve.json` key "20% (v2)"):
| model | evaluated | plain @1 / @5 | checked @1 / @5 | old 28% point, plain @1 / @5 |
|---|---|---|---|---|
| CodeT5+ | 1,097 | 8.93 / 11.76 | 8.39 / 11.12 | 6.88 / 11.23 |
| PLBART | 1,142 | 2.10 / 8.14 | 1.75 / 6.22 | 1.48 / 7.22 |
| CodeGen | 1,320 | 3.64 / 19.09 | 2.80 / 16.52 | 2.26 / 15.62 |
The true 20% runs are on par with the old 28% runs in plausibility (slightly higher), single runs, noise about +-1 point. The v2 point has fewer projects than the 40-100% points (458-471), so a curve through it mixes two selection rules: say so when quoting it. CodeGen's BLEU drop (-12 points) is unexplained (single run). PLBART's `metrics.json` held pre-fix BLEU/CodeBLEU (48.7 / 48.57); it now holds the fixed values and the old ones as `*_before_fix`.

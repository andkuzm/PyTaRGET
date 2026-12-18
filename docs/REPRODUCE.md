# Reproducing the experiments, step by step

This guide takes you from an empty machine to every result of the thesis. Each step names its output, so you can check it against `docs/results/`
and `PIPELINE_NOTES.md`. Steps 1-5 are the core (data → fine-tuned models → plausibility); 6-12 are the experiments built on them.

**Conventions**

- Commands run from the PyTaRGET directory (`cd ~/PyTaRGET`) with the main environment active, unless a step names another interpreter.
- Scripts expect their inputs and outputs under `$HOME` with the names below. If you keep another layout, symlink it.
- Every long step is **resumable**: start the same command again. Stages that a Slurm time limit stopped exit with status **75**: submit them again.
- `sbatch` lines are the Slurm form; each has a plain `python` equivalent (`slurm/run_stage.py`, the module commands) for a workstation. Partitions and GPU names (`gpu`, `amd`, `h200-141g`) are those of the Helios cluster:
  change `#SBATCH -p` and `--gres` to your own cluster. `slurm/env.sh` holds the defaults (`CSV`, `OUT`, `PY`).
- **Third-party code runs in steps 2, 5, 8, 11 and 12** (cloned repositories, their tests, model-written code). Use a disposable environment.
- Never put tokens in a file under the repository. The scripts read `GITHUB_TOKEN` from the environment, the OpenRouter key from `~/.config/openrouter/key` (mode 600), and a Hugging Face token from `~/.cache/huggingface/token`.

| path under `$HOME` | content |
|---|---|
| `annotated_cases_v2_pr59.csv` | mined cases (16,914) |
| `annotated_cases_v2_pr59_filtered_cap_clean.csv` | final filtered cases (14,090) |
| `eval_results/<model>/0.8/` | fine-tuning, **global** split (oldest commits of the whole dataset train) |
| `eval_results_perproject/<model>/0.8/` | fine-tuning, **per-project** split (the TaRGet paper's split); the main results |
| `eval_results_perproject_trainfrac/<20\|40\|60\|80>/` | training-size experiment |
| `eval_results_perproject_llm/{matched,full,contrast300}/` | test sets for prompted models |
| `eval_results_java_llm/{contrast300,contrast273}/` | Java contrast subsets |
| `eval_llm/`, `eval_openrouter/`, `eval_paid/`, `eval_inkling/` | predictions of prompted models |
| `eval_llm_plaus/`, `eval_openrouter_plaus/`, `eval_java_plaus/` | plausibility layouts and verdicts |
| `references/` | TaRBench and the TaRGet paper's published results (step 1) |
| `tools/java/java_homes.json` | JDK and Maven locations (step 1) |

---

## 1. Environments and downloads

**Main environment** (mining, fine-tuning, metrics, plausibility; Python ≥ 3.12):

```bash
git clone https://github.com/andkuzm/PyTaRGET.git ~/PyTaRGET && cd ~/PyTaRGET && git lfs pull
./setup_venv.sh && source venv/bin/activate        # requirements.txt + tree-sitter==0.24.0 (pip's conflict warning is expected)
python -m pytest -q --ignore=tests/test_find_repaired_cases_integration.py     # about 6 min
```

On the cluster the scripts use `~/venv3.12/bin/python` (set `PY=` in the environment to use another interpreter; `slurm/env.sh`). Models are downloaded from Hugging Face on first use
(`salesforce/codet5p-770m`, `uclanlp/plbart-base`, `salesforce/codegen-350M-multi`); the sbatch scripts set `HF_HUB_OFFLINE=1`, so run each stage once with network access or copy `~/.cache/huggingface`.

**Java metrics environment** (Java BLEU/CodeBLEU need tree-sitter 0.20.1, which conflicts with the main environment; checked to be sufficient):

```bash
python3 -m venv ~/tarVenv && ~/tarVenv/bin/pip install tree-sitter==0.20.1 numpy nltk setuptools     # setuptools provides distutils on Python 3.12
```

**vLLM environment** (local models):  `sbatch slurm/install_vllm.sbatch` → `~/venv_vllm`.
**Inkling environment** (vLLM nightly + the Inkling-2-Mini weights): `sbatch slurm/install_inkling.sbatch` → `~/venv_inkling`.
**Agent environment**: `python3 -m venv ~/venv_agent && ~/venv_agent/bin/pip install mini-swe-agent==2.4.6` (the version of the thesis runs).

**Java toolchain** (Java plausibility, agents, delegation): JDK 8, 11, 17 and 21 and Maven 3.9, anywhere, listed in `~/tools/java/java_homes.json`:

```json
{"8": "/path/to/jdk8", "11": "/path/to/jdk11", "17": "/path/to/jdk17", "21": "/path/to/jdk21", "maven": "/path/to/maven"}
```

**Downloads** (TaRBench and the authors' published predictions and verdicts; CC BY 4.0, figshare article 25008893,
<https://figshare.com/articles/dataset/_b_TaRBench_A_Comprehensive_Benchmark_for_Automated_Test_Case_Repair_b_/25008893>). Unpack so that these exist:

```
~/references/TaRBench_download/TaRBench/projects/<owner>/<repo>/dataset.json
~/references/TaRGet_Results_download/TaRGet_Results/Best_on_TaRBench/{train,valid,test}.json, test_predictions.json, test_verdicts.json
```

**Accounts and keys**: a GitHub token (`gh auth login`, then `export GITHUB_TOKEN=$(gh auth token)`); an OpenRouter key in `~/.config/openrouter/key` for steps 9-10 (free models cost nothing, paid ones are refused unless you pass `--allow-paid`).

---

## 2. Mine the dataset

```bash
cd ~                                   # outputs are written to the current directory
export GITHUB_TOKEN=$(gh auth token)  PYTARGET_VERSION=v2
PYTARGET_REQUIRE_SOURCE_CHANGE=1 PYTARGET_ENV_FAILURE_LIMIT=10 PYTARGET_FILE_FAILURE_LIMIT=3 PYTARGET_MAX_PAIRS=100 \
    python ~/PyTaRGET/repository_search/run_bands.py --workers 4 --size-start 1000 --size-step 2000 --size-max 100000
```

What it does: for repositories of 1,000-100,000 KB with at least 10 stars, in bands of 2,000 KB (GitHub returns at most 1,000 repositories per query), it walks the history of each repository,
checks out every commit pair whose commit touches a test file, runs the tests at both commits, and keeps pairs where a test fails before and passes after the source change.
The settings used for the thesis are the ones above (`REQUIRE_SOURCE_CHANGE`: only pairs whose commit changes non-test code; `ENV_FAILURE_LIMIT` / `FILE_FAILURE_LIMIT`: give up on a repository / test file after that many failures of the same environment reason;
`MAX_PAIRS`: at most 100 pairs per repository and run).
Starting at 1,000 KB skips repositories under 1 MB, which are almost all without tests (7,146 of 7,600 searched).

Outputs, named `<name>_<revision>` (revision `pr59`, the constant `PIPELINE_FIX_REVISION` in `GitHubSearch.py`):
`annotated_cases_v2_pr59.csv` (the dataset), `processed_repositories_v2_pr59.txt` (resume file), `annotated_cases_v2_pr59_funnel.csv` (where cases were lost), `repos_v2_pr59/` (clones), `band_v2_pr59.txt` (current band).

- **Stop and continue**: Ctrl-C or `kill -INT <pid>` (or `timeout -s INT 80000 python ...`); the same command continues. Run it as a Slurm job of 24 h with `#SBATCH --signal=B:USR1@120` and forward the signal as SIGINT.
- **Mining is not repeatable bit for bit**: the GitHub search results and the repositories change. A new run gives a different (similar) dataset; to reproduce the thesis numbers use the dataset files of the thesis.
- **Report**: `python data_processing/funnel_report.py annotated_cases_v2_pr59_funnel.csv` (table per tenth of the history; `--repos` per repository). The funnel file has repeated header rows from parallel workers; the report skips them.
  Its counts do not add up to the dataset (reasons in `PIPELINE_NOTES.md`): do not quote it as the dataset's funnel.
- Expect days, not hours: with 4 workers on 8 CPUs the thesis run produced about 150-250 cases per hour at sizes from 1,000 KB.

## 3. Filter

```bash
python data_processing/filter_cases.py ~/annotated_cases_v2_pr59.csv ~/annotated_cases_v2_pr59_filtered_cap_clean.csv \
    --cap 5 --steps same_pair_error_change_cap,environment_errors,non_repairs
```

The three steps, in the order of the command: `same_pair_error_change_cap` keeps at most 5 cases per group (same commit pair, same final error line of the log, same token substitution; one source change often breaks
dozens of tests that one edit repairs: 16,914 → 14,414); `environment_errors` drops cases whose failure comes from the machine (a missing third-party module, network errors, missing credentials or executables; → 14,363);
`non_repairs` drops "repairs" that disable the test (adds skip / xfail / pass), delete most of it (under 30% of the broken block) or rewrite it (more than 40 lines changed; → 14,090).
(Without `--steps` the default order is `environment_errors`, `non_repairs`, cap, which gives other intermediate numbers; the order above is the one of the thesis.)
`filter_cases.py` writes `<output>.report.json` and `.md` with every number; `--dry-run` computes only the report; the input is never modified and an existing output is not overwritten without `--force`.

Check: the chain printed in the report must read `16914 -> 14414 -> 14363 -> 14090` when run on the thesis dataset.

### 3b. Make a copy that can be shared

The mined file contains the machine's own paths (pytest prints them) and, because the cases include third-party code and logs, strings that look like secrets (example keys, placeholders). Scrub it before it leaves your machine:

```bash
python data_processing/scrub_cases.py ~/annotated_cases_v2_pr59.csv ~/release/annotated_cases_v2_pr59_public.csv      # about 10 minutes for 7.8 GB; writes <output>.scrub_report.json
python data_processing/zip_dataset.py ~/release/annotated_cases_v2_pr59_public.zip ~/release/annotated_cases_v2_pr59_public.csv ~/release/annotated_cases_v2_pr59_public.csv.scrub_report.json
sha256sum -c ~/release/annotated_cases_v2_pr59_public.zip.sha256
```

- In the **`outdated_test_log` column only**: `/gpfs/.../<user>/repos_<run>/slot<k>` → `<REPO>`, other home-directory paths → `<HOME>`, the user name → `<USER>`.
- In **every column**: GitHub, Anthropic, OpenRouter, OpenAI, Hugging Face, AWS, Slack and Google keys, and private-key blocks, are replaced by `...<REDACTED>` (patterns in `scrub_cases.py`, `rules()`).
  A few rows therefore differ from the file the thesis experiments read in their `annotated_code` (model input): the report lists them in `rows_with_changed_model_input`; they are example keys in third-party code.
- The scrubber **checks its own output**: every changed cell is matched against all rules again and the run fails if a rule still matches.
- Not removed: paths of the cluster's shared software (`/gpfs/space/software/...`), which name no person, and placeholders that are too short to be a real key (for example `sk-abc123`).
- **Filter first, scrub second.** Filtering the *scrubbed* 16,914-case file gives `16914 → 14409 → 14358 → 14085` (checked), five cases fewer than the thesis dataset: the scrub makes some final error lines equal that
  differed only in the worker's directory, so the cap merges a few more groups. To get exactly the 14,090 cases of the experiments, scrub the filtered file instead (`scrub_cases.py annotated_cases_v2_pr59_filtered_cap_clean.csv
  annotated_cases_v2_pr59_filtered_cap_clean_public.csv`); the rows are the same, with the same replacements. Share both files.
- The licence of the code in the cases is that of the source repositories (many are GPL or have no licence file); check it before publishing the data.

## 4. Fine-tune CodeT5+, PLBART and CodeGen

```bash
export CSV=$HOME/annotated_cases_v2_pr59_filtered_cap_clean.csv
# smoke test (162 cases, 1 epoch, 20 test cases; shows time and memory per stage):  sbatch --gres=gpu:h200-141g:1 slurm/smoke.sbatch

# global split  -> ~/eval_results            (default OUT)
slurm/submit_pipeline.sh --gpu h200-141g codet5p plbart codegen
# per-project split (the TaRGet paper's split) -> ~/eval_results_perproject; the main results
OUT=$HOME/eval_results_perproject SPLIT_MODE=per_project slurm/submit_pipeline.sh --gpu h200-141g codet5p plbart codegen
```

`submit_pipeline.sh` submits `encode` (CPU, 8 CPUs and 96 GB, tokenizes and splits) → `train` → `test` per model as chained jobs; `--dry-run` prints the `sbatch` lines, `--from train` or `--from test` starts later.
Without Slurm, the same three stages one after the other:

```bash
for stage in encode train test; do SPLIT_MODE=per_project OUT=$HOME/eval_results_perproject python slurm/run_stage.py $stage --model codet5p; done
```

Settings (defaults of `run_stage.py`; `--help` lists all): train share 0.8, beam 20, up to 10 epochs, batch 8, learning rate 5e-5, early stop after 3 epochs without improvement, input window 1,024 tokens for CodeT5+ and PLBART and
CodeGen's own 2,048. Interrupted training continues from `checkpoint-last` and ends with the weights of an uninterrupted run; `--restart` ignores saved state.

**Split.** By commit and in time: no commit is in two sets. `global`: the oldest commits of the whole dataset train (80%), validation is the oldest quarter of the held-out commits, the rest is test.
`per_project`: inside every repository the older commits train. Cases that do not fit the input window are dropped, so the models are tested on different subsets (test sizes: global 1,556 / 1,604 / 1,886, per-project 1,293 / 1,342 / 1,585 for CodeT5+ / PLBART / CodeGen; compare models on the cases all of them can encode, step 7).

**Output** of `<OUT>/<model>/0.8/`: `splits/{train,valid,test}.json`, `*.pkl` (encoded sets), `checkpoint-best/`, `test_predictions.json` (20 candidates per case), `metrics.json` (best-of-20 BLEU, CodeBLEU, EM).

**Metrics.** EM counts a case when any candidate equals the reference (indentation-normalised), BLEU and CodeBLEU use that candidate or else the top one, as in the TaRGet paper. The BLEU of the thesis is the fixed one
(`data_processing/{CodeBLEU,jCodeBLEU}/bleu.py`; an earlier version scored 6-10 points too low on Python 3.12). To recompute all stored predictions: `python scripts/thesis_analysis/recompute_bleu_codebleu.py ft` and then `llm`;
the result is in `docs/results/bleu_codebleu_recomputed.md` (made by `scripts/thesis_analysis/bleu_codebleu_report.py`).

## 5. Plausibility: do the repaired tests pass?

```bash
OUT=$HOME/eval_results_perproject sbatch --dependency=afterok:<test job ids> slurm/plausibility.sbatch        # Slurm, 8 CPUs, up to 20 h, resumable
# or directly:
python -m data_processing.plausibility_test --results ~/eval_results_perproject --models codet5p plbart codegen \
    --workdir /tmp/plausibility --workers 4 --k 5 --span-control --out-name plausibility_v3.json
```

For every test case it clones the project at the repaired commit, checks that the **unmodified repaired test passes** (the *control*; cases where it does not are reported as `reference_fails` and not counted),
then replaces the test by each of the top-`k` candidates and runs it with `pytest` (stripped environment, private `HOME`, a timeout is a failure). One child process per repository; resumable.
`--span-control` also runs the test with the repaired lines replaced by `pass`: a pass of a test that does not need the span proves nothing, so the **checked** score counts a pass only when the test needs the span or the candidate still asserts.
Results: `<OUT>/<model>/0.8/plausibility_v3.json` with `plausible@1` and `@5`, plain and checked. Candidates 6-20: add `--k 20 --first-rank 5 --extend plausibility_v3.json --out-name plausibility_ranks6_20.json`.
`python -m data_processing.plausibility_report` merges the files; expected values for the per-project run are in `PIPELINE_NOTES.md` ("checked @1 / @5": CodeT5+ 15.36 / 26.36, PLBART 3.06 / 7.42, CodeGen 7.70 / 16.99).

Single run on any prediction file (also used for prompted models):

```bash
python -m data_processing.plausibility_test <splits/test.json> <test_predictions.json> --workdir /tmp/plaus --k 5 --workers 4 --span-control --out result.json
```

## 6. Training-size experiment (the paper's RQ3.1)

```bash
python -m data_processing.make_trainfrac_dirs --src ~/eval_results_perproject --out ~/eval_results_perproject_trainfrac     # add --drop-train-only for the "20% (v2)" point
for pct in 20 40 60 80; do
  OUT=$HOME/eval_results_perproject_trainfrac/$pct SPLIT_MODE=per_project slurm/submit_pipeline.sh --from train --gpu h200-141g codet5p plbart codegen
done                                   # the 20% (v2) point: sbatch --export=ALL,MODEL=codet5p slurm/trainfrac20_v2.sbatch  (one job per model)
python -I scripts/thesis_analysis/trainfrac_status.py --link                       # state, and the layout ~/eval_trainfrac_plaus/<model>_f<N>/0.8
python -m data_processing.plausibility_test --results ~/eval_trainfrac_plaus --models codet5p_f20 codet5p_f40 codet5p_f60 codet5p_f80 \
    --workdir /tmp/plaus_trainfrac --workers 3 --k 5 --span-control --out-name plausibility_v3.json          # repeat for plbart_f*, codegen_f*
python scripts/thesis_analysis/build_trainfrac_curve.py                            # -> docs/results/trainfrac_curve.json
```

The training set keeps the **newest** commits of every project until about the fraction of the cases remains (`data_processing/train_fraction.py`; every project keeps its newest commit, so the smallest point of version 1 is really about 28%, version 2 drops the projects without validation or test cases first and gets 20.0%); validation and test are those of the full run.

## 7. Compare models on the same cases: matched set and contrast subset

```bash
python -m data_processing.build_matched_split --results ~/eval_results_perproject --out ~/eval_results_perproject_llm/matched    # cases all three models can encode (1,155)
```

The prompted models (steps 8-10) are run on this matched set (`matched`), on the whole per-project test set (`full`, prompts up to 24,000 tokens), and on a **contrast subset** of 300 cases: half that at least one of five models solved
(CodeT5+, PLBART, CodeGen, Qwen3-Coder, gpt-oss-20b; a candidate in the top 5 that passes the checked rule), half that none solved, at most 4 cases per project and group, seed 7.
Group scores are weighted with the group sizes of the whole set, so the subset estimates rates on all cases (`weighted` in the result files).

```bash
python -m data_processing.build_contrast_subset --out ~/eval_results_perproject_llm/contrast300 --size 300
```

This needs `plausibility_v3.json` of the five models: the three fine-tuned ones from step 5 and `~/eval_llm_plaus/matched_{qwen3coder,gptoss20b}/0.8/plausibility_v3.json` from step 8.

## 8. Prompted models, local (vLLM)

```bash
# Qwen3-Coder-30B-A3B and gpt-oss-20b, 5 candidates at temperature 0.7, on a test set (Slurm, one H200, resumable)
sbatch --export=ALL,SPLIT_DIR=$HOME/eval_results_perproject_llm/matched,OUT_ROOT=$HOME/eval_results_perproject_llm/matched,MAX_PROMPT=4096,MAX_LEN=8192 slurm/run_llm.sbatch
# the same without Slurm (venv_vllm):
~/venv_vllm/bin/python -m data_processing.vllm_run --model Qwen/Qwen3-Coder-30B-A3B-Instruct --split-dir <dir with splits/test.json> --out-dir ~/eval_llm/qwen3coder \
    --n 5 --prompt-version 1 --max-prompt-tokens 4096 --max-model-len 8192 --max-new-tokens 512
~/venv_vllm/bin/python -m data_processing.vllm_run --model openai/gpt-oss-20b --split-dir <dir> --out-dir ~/eval_llm/gptoss20b \
    --n 5 --prompt-version 1 --max-prompt-tokens 4096 --max-model-len 8192 --max-new-tokens 2048 --reasoning-effort low --reindent
sbatch slurm/inkling_full.sbatch        # Inkling-2-Mini (venv_inkling), effort low and medium: Java contrast273, then the full Python test set (EFFORT=low|medium)
```

Scoring needs a layout `~/eval_llm_plaus/<name>/0.8/` with `splits/test.json` and `test_predictions.json` (links are enough):

```bash
mkdir -p ~/eval_llm_plaus/matched_qwen3coder/0.8/splits
ln -s ~/eval_results_perproject_llm/matched/splits/test.json ~/eval_llm_plaus/matched_qwen3coder/0.8/splits/test.json
ln -s ~/eval_results_perproject_llm/matched/qwen3coder/test_predictions.json ~/eval_llm_plaus/matched_qwen3coder/0.8/test_predictions.json
python -m data_processing.plausibility_test --results ~/eval_llm_plaus --models matched_qwen3coder matched_gptoss20b --workdir /tmp/plaus_llm \
    --workers 4 --k 5 --span-control --out-name plausibility_v3.json
```

Options that were used in the thesis: `--prompt-version 1` (default), `--max-prompt-tokens`, `--reindent`, `--java` for TaRBench rows, `--context-variant B|C|BC --context-file` (step 11). Model-specific fixes
(gpt-oss's `assistantfinal` answers, effort `low`) are in `llm_test.py` and `vllm_run.py`; the effort was chosen on 150 **validation** cases, never on the test set (`slurm/reasoning_sweep.sbatch`, `docs/results/reasoning_sweep.md`).
Reports: `docs/results/python_llm_bleu_codebleu.txt`, `python_inkling_plausibility.txt`, `inkling_low_vs_medium.txt`.

## 9. Prompted models through OpenRouter

Free models (rate limit 20 requests per minute; keep `--requests-per-minute` at 15 or less), 300-case contrast subset, one candidate:

```bash
for m in particle-ai/particle-1:free nvidia/nemotron-3-ultra-550b-a55b:free baidu/ernie-5.5-flash-preview:free; do
  python -m data_processing.openrouter_run --model $m --split-dir ~/eval_results_perproject_llm/contrast300 \
      --out-dir ~/eval_openrouter/contrast300_${m//\//_} --n 1 --workers 3 --requests-per-minute 15
done
```

Paid models need explicit consent (`--allow-paid`), a price (to estimate the cost when the response reports none) and a spending cap (`--max-cost`):

```bash
python -m data_processing.openrouter_run --model qwen/qwen3-coder --allow-paid --price-in 0.30 --price-out 1.00 --max-cost 2.0 \
    --split-dir ~/eval_results_java_llm/contrast273 --java --out-dir ~/eval_paid/q3c_javaA --n 1 --workers 4 --max-new-tokens 8192
```

Models and prices (USD per 1M tokens in / out) of the thesis runs: `qwen/qwen3-coder-next` 0.12 / 0.80, `qwen/qwen3-coder` 0.30 / 1.00, `mistralai/devstral-2512` 0.40 / 2.00, `z-ai/glm-5.3` 0.07 / 1.40 (reasoning, effort low),
`moonshotai/kimi-k2.5` 0.50 / 2.50 (effort low). Prices change; check OpenRouter. Variant **A** is the baseline prompt, variant **B** adds the failure output (step 11), e.g. `--context-variant B --context-file ~/java_ctx/context.json`
with output directories `~/eval_paid/<short>_java{A,B}` and `<short>_py{A,B}` (`q3c`, `qn`, `dev`, `glm`, `kimi`), which `paid_models_report.py` reads. Total spend of the thesis runs: 7.87 USD.
Reports: `python scripts/thesis_analysis/paid_models_report.py`, `paid_cost_report.py` (`docs/results/paid_models_results.txt`, `paid_models_cost.txt`). Retry empty answers with `--retry-empty`.
Python predictions of OpenRouter runs are scored like step 8; `scripts/thesis_analysis/prep_or_plaus.py <name> <run dir>` prepares the layout with fences stripped.

## 10. Java: TaRBench, the authors' predictions, our Java runs

**Contrast subsets** (needs the downloads of step 1):

```bash
python -m data_processing.build_java_contrast_subset --bench ~/references/TaRGet_Results_download/TaRGet_Results/Best_on_TaRBench \
    --out ~/eval_results_java_llm/contrast300 --size 300           # 150 cases the authors' CodeT5+ solved at rank 1, 150 it did not; at most 6 per project, seed 7
GITHUB_TOKEN=$(gh auth token) python -m data_processing.build_java_contrast273 --src ~/eval_results_java_llm/contrast300 --out ~/eval_results_java_llm/contrast273   # without LGPL projects, for hosted models
```

**Check our Java plausibility runner against the authors' verdicts** (66 of 66 agreed; network, Maven, JDKs; not on a login node):

```bash
python -m data_processing.java_plausibility --bench ~/references/TaRGet_Results_download/TaRGet_Results/Best_on_TaRBench \
    --published --ids <file with case IDs> --max-rank 3 --out check.json --workdir /tmp/jplaus
python scripts/thesis_analysis/published_topk_scores.py 1 5 10 20 40   # EM/PR@k of the published predictions (Java environment: PYTHONPATH=. ~/tarVenv/bin/python); k=40 gives EM 66.1, PR 80.0
```

**Score our predictions** (vLLM with `--java`, or OpenRouter with `--java`, produce `test_predictions.json`):

```bash
# arguments: <out.json> <workdir> <workers> <name=prediction file[:positions in 273|300]>...   (a run on contrast300 is keyed 300, a run on contrast273 needs :273)
PYTHONPATH=. python -u scripts/thesis_analysis/java_score_union.py ~/eval_java_plaus/union.json /tmp/jwork 4 \
    qwen3coder=$HOME/eval_results_java_llm/local/qwen3coder/test_predictions.json particle1=$HOME/eval_openrouter/java273_particle-ai_particle-1_free/test_predictions.json:273
PYTHONPATH=. python -u scripts/thesis_analysis/java_span_control.py ~/eval_java_plaus/span.json /tmp/jwork 4 ~/eval_java_plaus/union.json     # span control, as in Python
python -I scripts/thesis_analysis/java_report.py                                                                       # prints plausibility per group and weighted (the table of docs/results/java_contrast273_results.txt)
```

`union.json` judges each distinct candidate once and runs the reference repair first (a case whose reference fails here is `reference_fails` and left out: 257 of the 273 cases remain).
Java EM: `python3 -I scripts/thesis_analysis/java_em.py`. Java BLEU and CodeBLEU (Java environment, restricted to the 257 cases with `ONLY_PASSING_REFERENCE=1`):

```bash
ONLY_PASSING_REFERENCE=1 BLEU_JSONL=/tmp/java257.jsonl PYTHONPATH=. ~/tarVenv/bin/python scripts/thesis_analysis/java_codebleu.py
```

**Fine-tuning on the authors' data at our training size** (Python vs Java at equal size):

```bash
python -m data_processing.build_tarbench_experiment --out ~/eval_tarbench_cut --model codet5p --train-cases 8613
sbatch --export=ALL,MODEL=codet5p slurm/tarbench_cut.sbatch           # train on the newest 8,613 cases, 20 candidates for their whole test set
PYTHONPATH=. ~/tarVenv/bin/python scripts/thesis_analysis/score_java_predictions.py ~/eval_tarbench_cut/codet5p/0.8 20     # Java BLEU / CodeBLEU / EM
python3 -I scripts/thesis_analysis/make_java_plaus_sample.py 600 && sbatch slurm/java_plausibility_tarbench_cut.sbatch        # plausibility on a random sample of 600 cases
```

## 11. Context ablation: which extra information helps?

Variants: **A** baseline prompt, **B** + the failure output of the broken test, **C** + definitions of the symbols in the broken lines, **BC** both.

```bash
# Python (300-case contrast subset): clones about 100 projects partially, a few minutes
python -m data_processing.context_ablation build --split-dir ~/eval_results_perproject_llm/contrast300 --out ~/eval_ablation/context.json --workdir /tmp/ablation
sbatch --export=ALL,CONTEXT_FILE=$HOME/eval_ablation/context.json slurm/run_ablation_qwen.sbatch        # A, B, C, BC with Qwen3-Coder, prompt budget 6,144 tokens in all runs
python scripts/thesis_analysis/prep_ablation_plaus.py <run dir name under ~/eval_ablation>...            # layouts for plausibility (step 5 command); then
python -I scripts/thesis_analysis/ablation_report.py                                                     # -> docs/results/ablation_qwen_results.txt
# Java (273 cases): needs Maven online for the failure output
sbatch -p amd slurm/build_java_context.sbatch                                                            # -> ~/java_ctx/context.json
sbatch --dependency=afterok:<context job> slurm/run_java_ablation_qwen.sbatch
python scripts/thesis_analysis/java_ablation_report.py                                                   # -> docs/results/java_ablation_results.txt
```

The failure output of the *old* test cannot contain the repaired code; definitions come from non-test source only; `build` reports how often the reference appears verbatim in the added context.
Details of the design: `docs/ablation_plan.md`.

## 12. Agents: a model with a shell, offline

mini-SWE-agent with Qwen3-Coder-30B-A3B or Inkling-2-Mini works in a **leak-safe workspace**: the project at the repaired commit with the broken test restored, history removed, no network (private network namespace), the agent's file system hidden from your home and tokens.
Cases come from the first 100 of a seed-7 shuffle of the contrast subsets.

```bash
# Python (sibling-safe: all other tests changed by the repair are put back to their broken version, so they cannot be copied)
sbatch -p amd slurm/prep_agent_python.sbatch                       # workspaces + one virtualenv per project (needs network)
sbatch slurm/run_agent_qwen.sbatch                                 # the agent job (GPU, offline); MAX_CASES=3 for a trial
PYTHONPATH=. python scripts/agent/score_layout.py ~/eval_results_perproject_llm/contrast300 ~/agent_work3 ~/eval_agent/qwen3coder_sibling_safe_80 ~/eval_agent_plaus/qwen3coder_sibling_safe_80
sbatch --export=ALL,NAME=<run name> slurm/score_agent_inkling.sbatch   # plausibility of the agent's final test function

# Java (Maven offline; other tests of the module stay repaired because the module must compile)
PYTHONPATH=. python scripts/agent/prepare_cases_java.py --root ~/agent_java --n 60       # workspaces + one online run of the broken test (fills the Maven cache)
PYTHONPATH=. python scripts/agent/warm_cases_java.py --root ~/agent_java                  # downloads what only a running test needs
sbatch slurm/run_agent_java_qwen.sbatch
PYTHONPATH=. python scripts/agent/java_agent_score.py --root ~/agent_java --agent-out ~/eval_agent/java_qwen3coder --out ~/eval_agent_plaus/java_qwen3coder.json --workdir /tmp/jwork
# variant without the repaired sibling tests (removes them and keeps only cases that still compile): see the docstring of scripts/agent/prepare_cases_java_nosib.py
```

Step limit 40 versus 80 calls: `docs/results/agent_step_limit_results.txt` (`scripts/thesis_analysis/agent_python_40_vs_80.py`, `java_agent_report.py`). Summary of agent against prompt-only models: `docs/results/agent_vs_no_agent_summary.txt`.
Design and the risks that were controlled: `docs/agent_plan.md`.

## 13. Delegation: can a strong model hand test repair to a cheaper one?

Task: a Java/Maven project at a commit with its main source updated and the **old** tests of the parent commit (they no longer compile or pass). A strong model (a Claude Code sub-agent, Sonnet) repairs the tests either alone (**solo**)
or through a one-call tool `tools/repair` that hands the failing test files to a cheaper, local model (Inkling-2-Mini in an offline sandbox), checks the result by running the tests and reviews it for weakened tests (**delegate**). Needs Claude Code; the delegate runs on a GPU.

```bash
sbatch slurm/agent_server.sbatch                                   # the local delegate (vLLM + mini-SWE-agent, no network); one such job at a time
# a task from a TaRBench commit pair (aCommit = the update, bCommit = its parent); runs builds only inside the sandbox
python scripts/delegation/new_task.py fresh_exp4j fasseg/exp4j 377eb0cb913ee9445f8b3773b5368ee078140c74 1640d4f52d6a2d6297b1f35a4899148df96d417c
python scripts/delegation/launcher.py new-run fresh_exp4j solo 1                                   # prints the run directory with prompt.md
python scripts/delegation/launcher.py new-run fresh_exp4j delegate 1 --strategy S6 --context auto --verify repair --delegate-model inkling-agent   # the frozen tool of round 2
#   give each prompt.md to a fresh Claude Code sub-agent (model: sonnet), nothing else in its prompt
python scripts/delegation/score_task.py <run workspace> <task dir>                                  # strict score: compiles, all old tests exist and pass, no weakened test, no source change
~/tarVenv/bin/python scripts/delegation/text_scores.py <run workspace> <task dir>                    # EM / BLEU / CodeBLEU against the real repair (Java environment, PYTHONPATH=.)
python scripts/delegation/results_table.py                                                          # one table of all runs with tokens in and out
python scripts/delegation/frozen_round2_report.py                                                   # docs/results/delegation_frozen_round2.md
```

The seven projects and commit pairs of the second round with the frozen tool are in `docs/results/delegation_frozen_round2_commits.json`; the sub-agents' token counts come from their saved transcripts. Tool descriptions,
prompts (fixed before the first run) and the design: `docs/delegation_tools.md`, `docs/delegation_prompts/`, `docs/delegation_experiment_plan.md`. A strict pass does not show that the repaired tests are as good as the real ones.

> **Known limits of this setup.** In multi-module projects `prepare_task.py` puts back only the changed tests of the module being repaired; changed tests of other modules stay repaired (found for pac4j and jMetal in round 2). Do not use
> such tasks for the comparison until the builder reverts every module.

---

## What is checked, and what is not

- **Tests**: `python -m pytest` (about 485 tests) covers the miner, the splits, training and prediction resumption (with a real `kill -9` on a tiny model), the plausibility runner, the filters and the Java workspaces. `tests/test_find_repaired_cases_integration.py` mines real repositories (about 12 minutes).
- **Not bit-for-bit reproducible**: mining (the world changes), sampling of hosted and local models (no seed on hosted models; vLLM runs are seeded per batch but depend on the build), anything that runs a project's tests (flaky tests: about 0.1% of verdicts changed between two scorings), CodeBLEU (±0.1 between runs).
- **Not scripted end to end**: the id lists of the 59 Java and 61 Python agent cases are derived from the agent manifests (`manifest.json` entries with status `ok` and, for Java, a successful warm-up); the layouts of step 8 are made by hand with `ln -s`. The scripts in `scripts/thesis_analysis/` read these directories, so keep the names of the table at the top.

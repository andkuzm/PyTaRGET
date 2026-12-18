# Reproducing the experiments, step by step

This guide takes you from an empty machine to every result of the thesis. Each step names its output, so you can check it against `docs/results/`
and `PIPELINE_NOTES.md`. Steps 1-5 are the core (data → fine-tuned models → plausibility); 6-12 are the experiments built on them.

**Conventions**

- Commands run from the PyTaRGET directory (`cd ~/PyTaRGET`) with the main environment active, unless a step names another interpreter.
- Scripts expect their inputs and outputs under `$HOME` with the names below. If you keep another layout, symlink it.
- Every long step is **resumable**: start the same command again. A stage that is interrupted (SIGTERM, Ctrl-C) saves its state and exits with status **75**: run the same command again.
- Adapt paths, parallelism and hardware to your machine: all commands are plain shell and Python. `slurm/run_stage.py` is the command-line entry for the fine-tuning stages (it lives in `slurm/` for historical reasons and needs no scheduler).
- **Third-party code runs in steps 2, 5, 8, 10, 11 and 12** (cloned repositories, their tests, model-written code). Use a disposable environment (a container or a throw-away VM).
- Never put tokens in a file under the repository. The scripts read `GITHUB_TOKEN` from the environment, the OpenRouter key from `~/.config/openrouter/key` (mode 600), and a Hugging Face token from `~/.cache/huggingface/token`.

| path under `$HOME` | content |
|---|---|
| `mined_cases.csv` | mined cases (16,914 in the thesis) |
| `filtered_cases.csv` | final filtered cases (14,090 in the thesis) |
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
git clone https://github.com/andkuzm/PyTaRGET.git ~/PyTaRGET && cd ~/PyTaRGET
./setup_venv.sh && source venv/bin/activate        # requirements.txt + tree-sitter==0.24.0 (pip's conflict warning is expected)
python -m pytest -q --ignore=tests/test_find_repaired_cases_integration.py     # about 6 min
```

Models are downloaded from Hugging Face on first use (`salesforce/codet5p-770m`, `uclanlp/plbart-base`, `salesforce/codegen-350M-multi`). The commands below use `python` for the main environment; activate it first (`source venv/bin/activate`).

**Java metrics environment** (Java BLEU/CodeBLEU need tree-sitter 0.20.1, which conflicts with the main environment; checked to be sufficient):

```bash
python3 -m venv ~/tarVenv && ~/tarVenv/bin/pip install tree-sitter==0.20.1 numpy nltk setuptools     # setuptools provides distutils on Python 3.12
```

**vLLM environment** (local models; needs a GPU): `python3 -m venv ~/venv_vllm && ~/venv_vllm/bin/pip install vllm`.
**Inkling environment** (a vLLM nightly that knows Inkling-2-Mini, then the weights; versions of the thesis runs):

```bash
python3 -m venv ~/venv_inkling && ~/venv_inkling/bin/pip install -q --upgrade pip uv
~/venv_inkling/bin/uv pip install --python ~/venv_inkling/bin/python -U "vllm==0.34.1rc1.dev167+ga53e0a051" --prerelease=allow \
    --extra-index-url https://wheels.vllm.ai/nightly/cu132 --extra-index-url https://download.pytorch.org/whl/cu132 --index-strategy unsafe-best-match
~/venv_inkling/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('thinkingmachines/Inkling-2-Mini')"
```

(The nightly wheel index only keeps recent builds; if that exact build is gone, take the nearest nightly that lists `inkling` among the model files of `vllm`.)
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

Outputs, named `<name>_<revision>` (the name you gave, and the revision, the constant `PIPELINE_FIX_REVISION` in `GitHubSearch.py`):
`annotated_cases_<name>_<revision>.csv` (the mined cases), `processed_repositories_<name>_<revision>.txt` (resume file), `annotated_cases_<name>_<revision>_funnel.csv` (where cases were lost), `repos_<name>_<revision>/` (clones), `band_<name>_<revision>.txt` (current band).
The commands below call the mined file `mined_cases.csv`: when the run is finished, `ln -s annotated_cases_<name>_<revision>.csv ~/mined_cases.csv` (do not rename it while the run can still be resumed).

- **Stop and continue**: Ctrl-C, `kill -INT <pid>` or `timeout -s INT <seconds> python ...` stops it cleanly (workers finish their commit pair and save their state); the same command continues. Run it under `tmux`, `screen` or `nohup`.
- **A new search gives a different dataset**: the GitHub search results and the repositories change over time. To mine the same repositories from the same commits, use the replay below.
- **Replay of the thesis run.** `data/mining_start_points.txt` has one line `owner/name|<commit>` for each of the 476 repositories of the dataset: the commit its history walk started from. The walk is deterministic,
  so processing exactly these repositories from these commits removes everything the search changes (which repositories come up, where their history ends today):

  ```bash
  cd ~; export GITHUB_TOKEN=$(gh auth token) PYTARGET_VERSION=replay      # same limits as above:
  PYTARGET_REQUIRE_SOURCE_CHANGE=1 PYTARGET_ENV_FAILURE_LIMIT=10 PYTARGET_FILE_FAILURE_LIMIT=3 PYTARGET_MAX_PAIRS=100 \
      python ~/PyTaRGET/repository_search/run_bands.py --workers 4 --replay ~/PyTaRGET/data/mining_start_points.txt
  python ~/PyTaRGET/data_processing/compare_cases.py ~/mined_cases.csv annotated_cases_replay_<revision>.csv        # shared cases, and the cases only one file has, per repository
  ```

  It is resumable like a normal run, and a repository that is already in the processed file is not started again. What a replay does **not** fix: dependencies are installed as they are today, tests can be flaky or depend on the date or the network,
  repositories can have been deleted or had their history rewritten (the miner then starts over from the current head and says so), and the thesis run used the code of its time (limits such as the per-file blocking were added while it ran).
  So expect a result very close to the dataset, not an identical one. Checked on one small repository (`orsinium-labs/eff`): from its recorded commit it produced the same 7 cases, with the same tests and commit pairs, in about 40 seconds.
  `microsoft/data-formulator` (cases in the dataset) has no recorded start commit and is not in the list.
- **Report**: `python data_processing/funnel_report.py annotated_cases_<name>_<revision>_funnel.csv` (table per tenth of the history; `--repos` per repository). The funnel file has repeated header rows from parallel workers; the report skips them.
  Its counts do not add up to the dataset (reasons in `PIPELINE_NOTES.md`): do not quote it as the dataset's funnel.
- Expect days, not hours: with 4 workers on 8 CPUs the thesis run produced about 150-250 cases per hour at sizes from 1,000 KB.

## 3. Filter

```bash
python data_processing/filter_cases.py ~/mined_cases.csv ~/filtered_cases.csv \
    --cap 5 --steps same_pair_error_change_cap,environment_errors,non_repairs
```

The three steps, in the order of the command: `same_pair_error_change_cap` keeps at most 5 cases per group (same commit pair, same final error line of the log, same token substitution; one source change often breaks
dozens of tests that one edit repairs: 16,914 → 14,414); `environment_errors` drops cases whose failure comes from the machine (a missing third-party module, network errors, missing credentials or executables; → 14,363);
`non_repairs` drops "repairs" that disable the test (adds skip / xfail / pass), delete most of it (under 30% of the broken block) or rewrite it (more than 40 lines changed; → 14,090).
(Without `--steps` the default order is `environment_errors`, `non_repairs`, cap, which gives other intermediate numbers; the order above is the one of the thesis.)
`filter_cases.py` writes `<output>.report.json` and `.md` with every number; `--dry-run` computes only the report; the input is never modified and an existing output is not overwritten without `--force`.

Check: the chain printed in the report must read `16914 -> 14414 -> 14363 -> 14090`.

**Starting from the released file.** The mined cases are published on [Zenodo](https://zenodo.org/records/25383546) as `annotated_cases_v2_pr59_public.zip` (scrubbed, see 3b); skip step 2, unzip it, link the CSV as `~/mined_cases.csv` and run the command above.
It gives exactly the chain above, and the same cases as the unscrubbed file (checked with `data_processing/compare_cases.py`: no case in one file but not the other).

### 3b. Make a copy that can be shared

The mined file contains the machine's own paths (pytest prints them) and, because the cases include third-party code and logs, strings that look like secrets (example keys, placeholders). Scrub it before it leaves your machine:

```bash
python data_processing/scrub_cases.py ~/mined_cases.csv ~/release/mined_cases_public.csv      # about 10 minutes for 7.8 GB; writes <output>.scrub_report.json
python data_processing/zip_dataset.py ~/release/mined_cases_public.zip ~/release/mined_cases_public.csv      # only the dataset goes into the zip; keep the scrub report next to the CSV
sha256sum -c ~/release/mined_cases_public.zip.sha256
```

- In the **`outdated_test_log` column only**: `/gpfs/.../<user>/repos_<run>/slot<k>` → `<REPO>`, other home-directory paths → `<HOME>`, the user name → `<USER>`.
- In **every column**: GitHub, Anthropic, OpenRouter, OpenAI, Hugging Face, AWS, Slack and Google keys, and private-key blocks, are replaced by `...<REDACTED>` (patterns in `scrub_cases.py`, `rules()`).
  A few rows therefore differ from the file the thesis experiments read in their `annotated_code` (model input): the report lists them in `rows_with_changed_model_input`; they are example keys in third-party code.
- The scrubber **checks its own output**: every changed cell is matched against all rules again and the run fails if a rule still matches.
- Not removed: paths of the mining machine's shared software directories (`/gpfs/.../software/...`), which name no person, and placeholders that are too short to be a real key (for example `sk-abc123`).
- **The scrub keeps what the filter needs.** The cap groups cases by the last error line of the log; paths of different workers differ only in the slot number (`slot0`...`slot3`), so the scrub writes `<REPO>/slot2` and not just `<REPO>`.
  With the slot number kept, filtering the scrubbed file gives the same 14,090 cases as filtering the original (checked). Rules that merge more than that would make the cap group more cases together and give a few cases fewer.

## 4. Fine-tune CodeT5+, PLBART and CodeGen

```bash
export CSV=$HOME/filtered_cases.csv
# smoke test first (a 162-case sample, 1 epoch, 20 test cases; prints time and memory per stage):
python slurm/run_stage.py smoke --model codet5p

# per-project split (the TaRGet paper's split) -> ~/eval_results_perproject; the main results
export OUT=$HOME/eval_results_perproject SPLIT_MODE=per_project
for model in codet5p plbart codegen; do
  for stage in encode train test; do python slurm/run_stage.py $stage --model $model; done
done

# global split -> ~/eval_results
OUT=$HOME/eval_results SPLIT_MODE=global python slurm/run_stage.py encode --model codet5p     # then train, test; the same for plbart and codegen
```

`encode` tokenizes and splits (it reads the whole CSV into memory: plan for roughly 64-96 GB of RAM for the 6.6 GB file; this is an estimate), `train` fine-tunes on one GPU (the thesis used 80-141 GB cards; lower `--batch-size` for less memory),
`test` generates the 20 candidates per case and scores them. The three models are independent: run them in parallel on different GPUs if you have them.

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
python -m data_processing.make_trainfrac_dirs --src ~/eval_results_perproject --out ~/eval_results_perproject_trainfrac      # builds 20, 40, 60, 80 (no re-tokenizing)
for pct in 20 40 60 80; do for model in codet5p plbart codegen; do for stage in train test; do
  OUT=$HOME/eval_results_perproject_trainfrac/$pct SPLIT_MODE=per_project python slurm/run_stage.py $stage --model $model
done; done; done
# the "20% (v2)" point: projects without validation or test cases are dropped first; one model at a time
python -m data_processing.make_trainfrac_dirs --src ~/eval_results_perproject --out ~/eval_results_perproject_trainfrac_v2 --models codet5p --fractions 0.2 --drop-train-only
for stage in train test; do OUT=$HOME/eval_results_perproject_trainfrac_v2/20 SPLIT_MODE=per_project python slurm/run_stage.py $stage --model codet5p; done
python -I scripts/thesis_analysis/trainfrac_status.py --link                       # state, and the layout ~/eval_trainfrac_plaus/<model>_f<N>/0.8
python -m data_processing.plausibility_test --results ~/eval_trainfrac_plaus --models codet5p_f20 codet5p_f40 codet5p_f60 codet5p_f80 \
    --workdir /tmp/plaus_trainfrac --workers 3 --k 5 --span-control --out-name plausibility_v3.json          # repeat for plbart_f*, codegen_f*
python scripts/thesis_analysis/build_trainfrac_curve.py                            # -> docs/results/trainfrac_curve.json
```

The training set keeps the **newest** commits of every project until about the fraction of the cases remains (`data_processing/train_fraction.py`; every project keeps its newest commit, so the smallest point of version 1 is really about 28%, version 2 drops the projects without validation or test cases first and gets 20.0%); validation and test are those of the full run.

## 7. Compare models on the same cases: matched set and contrast subset

```bash
python -m data_processing.build_matched_split --results ~/eval_results_perproject --out ~/eval_results_perproject_llm/matched    # cases all three models can encode (1,155)
# the whole per-project test set with a 32,768-token window, so (almost) no case is dropped for length ("full"):
OUT=$HOME/eval_results_perproject_fullctx SPLIT_MODE=per_project python slurm/run_stage.py encode --model codet5p --max-length 32768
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
# Qwen3-Coder-30B-A3B and gpt-oss-20b, 5 candidates at temperature 0.7, on a test set (one GPU with about 80 GB or more, resumable);
# <dir> = ~/eval_results_perproject_llm/matched, and the same for ~/eval_results_perproject_llm/full (prompts up to 24,000 tokens: --max-prompt-tokens 24000 --max-model-len 32768)
~/venv_vllm/bin/python -m data_processing.vllm_run --model Qwen/Qwen3-Coder-30B-A3B-Instruct --split-dir <dir with splits/test.json> --out-dir ~/eval_llm/qwen3coder \
    --n 5 --prompt-version 1 --max-prompt-tokens 4096 --max-model-len 8192 --max-new-tokens 512
~/venv_vllm/bin/python -m data_processing.vllm_run --model openai/gpt-oss-20b --split-dir <dir> --out-dir ~/eval_llm/gptoss20b \
    --n 5 --prompt-version 1 --max-prompt-tokens 4096 --max-model-len 8192 --max-new-tokens 2048 --reasoning-effort low --reindent

# Inkling-2-Mini (venv_inkling), effort low and medium: Java contrast273 (1 candidate), then the full Python test set (5 candidates)
for effort in low medium; do
  ~/venv_inkling/bin/python -m data_processing.vllm_run --model thinkingmachines/Inkling-2-Mini --prompt-version 1 --reasoning-effort $effort --max-new-tokens 12288 --max-model-len 40960 \
      --split-dir ~/eval_results_java_llm/contrast273 --out-dir ~/eval_inkling/java273_$effort --n 1 --max-prompt-tokens 4096 --java
  ~/venv_inkling/bin/python -m data_processing.vllm_run --model thinkingmachines/Inkling-2-Mini --prompt-version 1 --reasoning-effort $effort --max-new-tokens 12288 --max-model-len 40960 \
      --split-dir ~/eval_results_perproject_fullctx/codet5p/0.8 --out-dir ~/eval_inkling/python_full_$effort --n 5 --max-prompt-tokens 24000 --chunk 96
done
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
(gpt-oss's `assistantfinal` answers, effort `low`) are in `llm_test.py` and `vllm_run.py`; the effort was chosen on 150 **validation** cases, never on the test set (`docs/results/reasoning_sweep.md`; the sweep ran each effort with `vllm_run` on 150 validation cases and one candidate).
Reports: `docs/results/python_llm_bleu_codebleu.txt`, `python_inkling_plausibility.txt`, `inkling_low_vs_medium.txt`.

### 8b. Reasoning effort and output limit (on validation cases, never on the test set)

```bash
# 150 random validation cases (seed 1234) of the full-context per-project split: the sample of the sweeps
python data_processing/sample_split.py --src ~/eval_results_perproject_fullctx/codet5p/0.8/splits/valid.json --out ~/eval_inkling/val150 --n 150 --seed 1234

run() { name=$1; venv=$2; model=$3; shift 3      # one candidate per case, prompts up to 24,000 tokens; the echo lines are what the report reads
  echo "=== $name $(date)"; t0=$(date +%s)
  PYTHONPATH=. ~/$venv/bin/python -m data_processing.vllm_run --model $model --split-dir ~/eval_inkling/val150 --out-dir ~/eval_inkling/sweep/$name --n 1 --prompt-version 1 \
      --max-prompt-tokens 24000 --max-model-len 40960 --chunk 150 --dump-raw 2 "$@"
  echo "=== $name exit $? seconds $(( $(date +%s) - t0 ))"; }
{ for e in none low medium high; do run inkling_$e venv_inkling thinkingmachines/Inkling-2-Mini --reasoning-effort $e --max-new-tokens 12288; done
  run qwen3coder venv_vllm Qwen/Qwen3-Coder-30B-A3B-Instruct --max-new-tokens 512            # has no reasoning setting
  for e in low medium high; do run gptoss20b_$e venv_vllm openai/gpt-oss-20b --reasoning-effort $e --max-new-tokens 12288 --reindent; done
} 2>&1 | tee ~/eval_inkling/sweep.log
python scripts/thesis_analysis/reasoning_sweep_report.py ~/eval_inkling/sweep.log      # exact match, empty and cut-off answers, tokens and time per setting

# how many empty answers does a higher output limit recover? Inkling-2-Mini, effort medium and low, 2 candidates per case
for e in medium low; do for lim in 12288 24576 32768; do
  PYTHONPATH=. ~/venv_inkling/bin/python -m data_processing.vllm_run --model thinkingmachines/Inkling-2-Mini --split-dir ~/eval_inkling/val150 --out-dir ~/eval_inkling/token_limit/${e}_$lim \
      --n 2 --prompt-version 1 --reasoning-effort $e --max-prompt-tokens 24000 --max-new-tokens $lim --max-model-len 57344 --chunk 150 --save-meta
done; done
```

Results: `docs/results/reasoning_sweep.md`, `inkling_token_limit.txt`.

## 9. Prompted models through OpenRouter

Free models (rate limit 20 requests per minute; keep `--requests-per-minute` at 15 or less), 300-case contrast subset, one candidate:

```bash
# which models are free changes over time: list the current ones
curl -s https://openrouter.ai/api/v1/models | python3 -c "import json,sys; print('\n'.join(sorted(m['id'] for m in json.load(sys.stdin)['data'] if m['id'].endswith(':free'))))"
for m in nvidia/nemotron-3-ultra-550b-a55b:free; do        # add the free models you want to compare
  python -m data_processing.openrouter_run --model $m --split-dir ~/eval_results_perproject_llm/contrast300 \
      --out-dir ~/eval_openrouter/contrast300_${m//\//_} --n 1 --workers 3 --requests-per-minute 15
done
```

The thesis runs used `particle-ai/particle-1:free`, `nvidia/nemotron-3-ultra-550b-a55b:free` and `baidu/ernie-5.5-flash-preview:free`; when this guide was checked (2026-12-18) only the nemotron model was still free, and a request to a model
that stopped being free fails with a 404 that names the paid slug.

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

**Check our Java plausibility runner against the authors' verdicts** (66 of 66 agreed; needs network, Maven and the JDKs):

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
for stage in train test; do OUT=$HOME/eval_tarbench_cut python slurm/run_stage.py $stage --model codet5p; done      # train on the newest 8,613 cases, 20 candidates for their whole test set
PYTHONPATH=. ~/tarVenv/bin/python scripts/thesis_analysis/score_java_predictions.py ~/eval_tarbench_cut/codet5p/0.8 20     # Java BLEU / CodeBLEU / EM
python3 -I scripts/thesis_analysis/make_java_plaus_sample.py 600                                                          # a random sample of 600 test cases (seed 7)
D=~/eval_tarbench_cut/codet5p/javaplaus_N600
PYTHONPATH=. python -u -m data_processing.java_plausibility --split-dir $D --predictions $D/test_predictions.json --out $D/java_plausibility.json --workdir /tmp/jplaus_cut --workers 4 --max-rank 5
```

## 11. Context ablation: which extra information helps?

Variants: **A** baseline prompt, **B** + the failure output of the broken test, **C** + definitions of the symbols in the broken lines, **BC** both.

```bash
# Python (300-case contrast subset): clones about 100 projects partially, a few minutes
python -m data_processing.context_ablation build --split-dir ~/eval_results_perproject_llm/contrast300 --out ~/eval_ablation/context.json --workdir /tmp/ablation
for v in A B C BC; do                                                                                    # Qwen3-Coder, one candidate, the same prompt budget (6,144 tokens) in all four runs
  extra=""; [ $v != A ] && extra="--context-variant $v --context-file $HOME/eval_ablation/context.json"
  ~/venv_vllm/bin/python -m data_processing.vllm_run --model Qwen/Qwen3-Coder-30B-A3B-Instruct --split-dir ~/eval_results_perproject_llm/contrast300 --n 1 --prompt-version 1 \
      --max-prompt-tokens 6144 --max-model-len 8192 --max-new-tokens 512 --out-dir ~/eval_ablation/qwen3coder_$v $extra
done
python scripts/thesis_analysis/prep_ablation_plaus.py <run dir name under ~/eval_ablation>...            # layouts for plausibility (step 5 command); then
PYTHONPATH=. python scripts/thesis_analysis/ablation_report.py                                           # prints the table of docs/results/ablation_qwen_results.txt
# Java (273 cases): needs Maven online for the failure output
PYTHONPATH=. python -u -m data_processing.java_context build --split-dir ~/eval_results_java_llm/contrast273 --out ~/java_ctx/context.json \
    --workdir ~/java_ctx/work --m2 ~/java_ctx/m2 --workers 4                                              # -> ~/java_ctx/context.json
for v in B C BC; do
  ~/venv_vllm/bin/python -m data_processing.vllm_run --model Qwen/Qwen3-Coder-30B-A3B-Instruct --split-dir ~/eval_results_java_llm/contrast273 --n 1 --java --prompt-version 1 \
      --max-prompt-tokens 4096 --max-model-len 8192 --max-new-tokens 512 --out-dir ~/eval_ablation_java/qwen3coder_$v --context-variant $v --context-file ~/java_ctx/context.json
done
PYTHONPATH=. python scripts/thesis_analysis/java_ablation_report.py                                     # prints the table of docs/results/java_ablation_results.txt
```

The failure output of the *old* test cannot contain the repaired code; definitions come from non-test source only; `build` reports how often the reference appears verbatim in the added context.
Details of the design: `docs/ablation_plan.md`.

## 12. Agents: a model with a shell, offline

mini-SWE-agent with Qwen3-Coder-30B-A3B or Inkling-2-Mini works in a **leak-safe workspace**: the project at the repaired commit with the broken test restored, history removed, no network (the whole job runs in a private network namespace),
and the agent's file system hidden from your home directory and tokens. Cases come from the first 100 of a seed-7 shuffle of the contrast subsets. Needs a Linux kernel with user namespaces (`unshare -rn`) and a GPU.

```bash
# Python (sibling-safe: all other tests changed by the repair are put back to their broken version, so they cannot be copied)
PYTHONPATH=. python scripts/agent/prepare_cases.py --split-dir ~/eval_results_perproject_llm/contrast300 --root ~/agent_work3 --n 100 --sibling-safe   # workspaces + one virtualenv per project; needs network

# the agent run: vLLM and the agent both inside a private network namespace (no internet; they talk over the loopback)
export PYTHONPATH=$PWD HF_HUB_OFFLINE=1 PATH=$HOME/venv_vllm/bin:$PATH OUT=$HOME/eval_agent/qwen3coder_sibling_safe_80 SPLIT_DIR=$HOME/eval_results_perproject_llm/contrast300 ROOT=$HOME/agent_work3
mkdir -p $OUT; export SPLIT_DIR ROOT OUT
unshare -rn bash -c '
  ip link set lo up
  vllm serve Qwen/Qwen3-Coder-30B-A3B-Instruct --served-model-name qwen3-coder --port 8000 --max-model-len 65536 --gpu-memory-utilization 0.90 \
      --enable-auto-tool-choice --tool-call-parser qwen3_coder > "$OUT/vllm.log" 2>&1 &
  server=$!
  until python3 -c "import urllib.request;urllib.request.urlopen(\"http://localhost:8000/v1/models\",timeout=3)" 2>/dev/null; do sleep 10; done      # the model loads for several minutes
  ~/venv_vllm/bin/python scripts/agent/run_cases.py --split-dir "$SPLIT_DIR" --root "$ROOT" --out "$OUT" --workers 6 --step-limit 80     # --limit 3 for a trial
  kill $server'

# score: the agent's final test function replaces the broken one, then the usual plausibility run
PYTHONPATH=. python scripts/agent/score_layout.py ~/eval_results_perproject_llm/contrast300 ~/agent_work3 $OUT ~/eval_agent_plaus/qwen3coder_sibling_safe_80
python -m data_processing.plausibility_test --results ~/eval_agent_plaus --models qwen3coder_sibling_safe_80 --workdir /tmp/agentplaus --workers 4 --k 1 --span-control --out-name plausibility_v3.json
```

For Inkling-2-Mini serve `thinkingmachines/Inkling-2-Mini --served-model-name inkling` from `~/venv_inkling` with `--reasoning-parser inkling --tool-call-parser inkling --default-chat-template-kwargs '{"reasoning_effort": "low"}'` and run
`run_cases.py ... --model hosted_vllm/inkling --config mini_inkling.yaml`.

```bash
# Java (Maven offline; the other tests of the module stay repaired because the module must compile)
PYTHONPATH=. python scripts/agent/prepare_cases_java.py --root ~/agent_java --n 60       # workspaces + one online run of the broken test (fills the Maven cache)
PYTHONPATH=. python scripts/agent/warm_cases_java.py --root ~/agent_java                  # downloads what only a running test needs
python scripts/agent/reset_workspaces_java.py ~/agent_java                                # before every run: start from the snapshot
#   then the same unshare block as above with scripts/agent/run_cases_java.py --split-dir ~/eval_results_java_llm/contrast300 --root ~/agent_java --out ~/eval_agent/java_qwen3coder
PYTHONPATH=. python scripts/agent/java_agent_score.py --root ~/agent_java --agent-out ~/eval_agent/java_qwen3coder --out ~/eval_agent_plaus/java_qwen3coder.json --workdir /tmp/jwork
# variant without the repaired sibling tests (removes them and keeps the cases that still compile): see the docstring of scripts/agent/prepare_cases_java_nosib.py
```

Step limit 40 versus 80 calls: `docs/results/agent_step_limit_results.txt` (`scripts/thesis_analysis/agent_python_40_vs_80.py`, `java_agent_report.py`). Summary of agent against prompt-only models: `docs/results/agent_vs_no_agent_summary.txt`.
Design and the risks that were controlled: `docs/agent_plan.md`.

## 13. Delegation: can a strong model hand test repair to a cheaper one?

Task: a Java/Maven project at a commit with its main source updated and the **old** tests of the parent commit (they no longer compile or pass). A strong model (a Claude Code sub-agent, Sonnet) repairs the tests either alone (**solo**)
or through a one-call tool `tools/repair` that hands the failing test files to a cheaper, local model (Inkling-2-Mini in an offline sandbox), checks the result by running the tests and reviews it for weakened tests (**delegate**). Needs Claude Code; the delegate runs on a GPU.

```bash
# the local delegate: Inkling-2-Mini served by vLLM and driven by mini-SWE-agent, inside a private network namespace; the tools talk to it through files in a queue directory.
# Keep it running in a terminal; one delegate at a time.
export QUEUE=$HOME/delegation_exp/agent_queue M2=$HOME/delegation_exp/m2_delegate PYTHONPATH=$PWD HF_HUB_OFFLINE=1 PATH=$HOME/venv_inkling/bin:$PATH
mkdir -p $QUEUE && cp -r $HOME/delegation_exp/m2 $M2          # a private copy of the Maven cache: commands chosen by the model cannot alter the cache the scorer uses
unshare -rn bash -c '
  ip link set lo up
  vllm serve thinkingmachines/Inkling-2-Mini --served-model-name inkling --port 8000 --max-model-len 262144 --gpu-memory-utilization 0.90 \
      --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling --default-chat-template-kwargs "{\"reasoning_effort\": \"low\"}" > "$QUEUE/vllm.log" 2>&1 &
  until python3 -c "import urllib.request;urllib.request.urlopen(\"http://localhost:8000/v1/models\",timeout=3)" 2>/dev/null; do sleep 10; done
  ( while true; do date +%s > "$QUEUE/alive"; sleep 20; done ) &
  python scripts/agent/delegate_worker.py "$QUEUE" "$M2"'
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

Reports over many runs (they read the run registry that `batch_report.py` builds): `scripts/delegation/aggregate.py` (by project and arm), `call_breakdown.py` (where the strong model's calls go), `routing_breakdown.py`
(what is sent to the delegate), `token_report.py`, `solo_baseline.py`, `delegate_units.py`, `repeat_summary.py`. Earlier pilots used synthetic projects: `python scripts/delegation/prepare_task.py synth <task id> [<project>]`, checked with `verify_task.py <task id>`.

The seven projects and commit pairs of the second round with the frozen tool are in `docs/results/delegation_frozen_round2_commits.json`; the sub-agents' token counts come from their saved transcripts. Tool descriptions,
prompts (fixed before the first run) and the design: `docs/delegation_tools.md`, `docs/delegation_prompts/`, `docs/delegation_experiment_plan.md`.

---

## 14. Which script produces which result file

Every file in `docs/results/` is written or printed by one of these scripts, or (marked *assembled*) put together from the output of the commands of the step in the last column. Run that step first; `PYTHONPATH=.` and the interpreter are as in the step:

| result file(s) | script | step |
|---|---|---|
| `bleu_codebleu_recomputed.md`, `python_llm_bleu_codebleu.txt` | `scripts/thesis_analysis/recompute_bleu_codebleu.py ft|llm`, `bleu_codebleu_report.py`, `python_codebleu_llm.py` | 4, 8 |
| `paid_models_results.txt`, `paid_models_cost.txt`, `paid_models_summary.md` | `paid_models_report.py`, `paid_cost_report.py`, `paid_models_summary_md.py` | 9 |
| `contrast300_openrouter_results.txt` | assembled from the `plausibility_v3.json` of the OpenRouter runs (`plausibility_test`, step 9) | 9 |
| `ablation_qwen_results.txt`, `agent_vs_ablation_results.txt` | `ablation_report.py`, `agent_vs_ablation.py` | 11, 12 |
| `java_ablation_results.txt` | `java_ablation_report.py` | 11 |
| `java_contrast273_results.txt`, `java_contrast273_em.txt`, `java_contrast273_bleu_codebleu*.txt`, `java_contrast257_bleu_codebleu.txt`, `java_contrast273_inkling.txt` | `java_report.py`, `java_em.py`, `java_codebleu.py` (+ `write_java_bleu_docs.py`), `java_inkling_report.py` | 10 |
| `published_topk_scores.txt` | `published_topk_scores.py` | 10 |
| `tarbench_cut_codet5p.txt` | `score_java_predictions.py`, `java_plausibility` | 10 |
| `inkling_low_vs_medium.txt` | `inkling_effort_compare.py` | 8 |
| `python_inkling_plausibility.txt` | assembled from the `plausibility_v3.json` of the Inkling runs (`plausibility_test`, step 8) | 8 |
| `reasoning_sweep.md`, `inkling_token_limit.txt` | `reasoning_sweep_report.py` | 8b |
| `agent_sibling_safe_results.txt`, `agent_step_limit_results.txt`, `java_agent_results.txt`, `inkling_agent_*.md/txt`, `agent_vs_no_agent_summary.txt` | `agent_python_40_vs_80.py`, `java_agent_report.py`, `agent_weakening_check.py` (the summary is assembled from these tables) | 12 |
| `delegation_frozen_round2.md` | `scripts/delegation/frozen_round2_report.py` | 13 |
| `delegation_all_runs_aggregate.md`, `delegation_ledger_work.md`, `delegation_routing_breakdown.md`, `delegation_pilots_report.md`, `delegation_ideal_scenario.md`, `solo_baseline.md` and the other `delegation_*.md` | `aggregate.py`, `call_breakdown.py`, `routing_breakdown.py`, `token_report.py`, `delegate_units.py`, `solo_baseline.py` | 13 |
| `trainfrac_curve.json` | `build_trainfrac_curve.py` | 6 |

## Tests and notes

- **Tests**: `python -m pytest` (about 485 tests) covers the miner, the splits, training and prediction resumption (with a real `kill -9` on a tiny model), the plausibility runner, the filters and the Java workspaces. `tests/test_find_repaired_cases_integration.py` mines real repositories (about 12 minutes).
- **Variation between runs**: sampled outputs of prompted models (hosted models have no seed; vLLM runs are seeded per batch but depend on the build), tests of the mined projects (flaky tests changed about 0.1% of verdicts between two scorings) and CodeBLEU (about ±0.1) can differ slightly from run to run.
- **Id lists and layouts**: the case lists of the Java (59) and Python (61) agent comparisons are derived from the agent manifests (`manifest.json` entries with status `ok` and, for Java, a successful warm-up); the layouts of step 8 are made with `ln -s`.
  The scripts in `scripts/thesis_analysis/` read the directories named in the table at the top, so keep those names.

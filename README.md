# PyTaRGET

Automated repair of broken **Python** unit tests with language models, and a comparison with the Java benchmark of the
[TaRGet paper](https://arxiv.org/abs/2401.06765). A test breaks when the code it tests changes; the task is to repair the *test*.

The repository covers everything from raw data to the numbers in the thesis:

| stage | what it does | main entry points |
|---|---|---|
| **1. Mining** | finds broken → repaired Python tests in the history of GitHub projects | `repository_search/run_bands.py`, `repository_search/GitHubSearch.py` |
| **2. Filtering** | removes near-duplicate and non-repair cases (16,914 → 14,090) | `data_processing/filter_cases.py` |
| **3. Fine-tuning** | CodeT5+, PLBART, CodeGen on a commit-based split | `slurm/run_stage.py` |
| **4. Prompting** | local models (vLLM) and OpenRouter models, with and without extra context | `data_processing/vllm_run.py`, `data_processing/openrouter_run.py` |
| **5. Evaluation** | EM, BLEU, CodeBLEU and *plausible repair* (the repaired test is executed) | `data_processing/plausibility_test.py`, `data_processing/java_plausibility.py` |
| **6. Agents and delegation** | agentic repair in a sandbox; a strong model delegating test repair to a cheaper one | `scripts/agent/`, `scripts/delegation/` |

**Step-by-step instructions for every experiment are in [`docs/REPRODUCE.md`](docs/REPRODUCE.md).** This page is the short version.
Numbers and their provenance are in [`PIPELINE_NOTES.md`](PIPELINE_NOTES.md) and `docs/results/` (every result file names the script that produced it).

## Requirements

- Linux, Python **3.12 or newer**, `git`. A GPU for fine-tuning and local models (the thesis used cards with 80-141 GB; lower the batch size for less); mining and plausibility need only CPUs.
- Mining, plausibility and the agents **clone third-party repositories and run their code and model-written code**. Run them in a disposable environment
  (a container or a throw-away VM) and never with credentials in your environment.
- The scripts use `$HOME` as the root for data and results; `docs/REPRODUCE.md` lists the directory layout. Everything is resumable: each command can be started again after an interruption.

## Install

Run all commands from the **PyTaRGET directory** unless a step says otherwise.

```bash
git clone https://github.com/andkuzm/PyTaRGET.git ~/PyTaRGET && cd ~/PyTaRGET
git lfs pull                       # the repository stores large files with Git LFS (needs git-lfs)
./setup_venv.sh                    # creates ./venv (Python 3.12+), installs requirements.txt and tree-sitter==0.24.0
source venv/bin/activate           # pip warns about a tree-sitter conflict: expected
```

Further environments (Java metrics, vLLM, agents) and the Java toolchain are described in
[`docs/REPRODUCE.md`, section 1](docs/REPRODUCE.md#1-environments-and-downloads). Quick check of the installation (about 6 minutes, no GPU):

```bash
python -m pytest -q --ignore=tests/test_find_repaired_cases_integration.py
```

The ignored file runs the miner on real repositories (about 12 minutes, needs network).

## The pipeline in six commands

Set a few variables once. `$CSV` is the filtered dataset; `$OUT` receives all fine-tuning results.

```bash
export GITHUB_TOKEN=$(gh auth token)      # public read access is enough; never commit it
export CSV=$HOME/filtered_cases.csv
export OUT=$HOME/eval_results_perproject
```

**1. Mine** (hours to days; resumable; stop cleanly with Ctrl-C or `kill -INT`):

```bash
cd ~ && PYTARGET_VERSION=v2 PYTARGET_REQUIRE_SOURCE_CHANGE=1 PYTARGET_ENV_FAILURE_LIMIT=10 PYTARGET_FILE_FAILURE_LIMIT=3 PYTARGET_MAX_PAIRS=100 \
    python ~/PyTaRGET/repository_search/run_bands.py --workers 4 --size-start 1000
# -> annotated_cases_<name>_<revision>.csv (the mined cases; called mined_cases.csv below), processed_repositories_<name>_<revision>.txt and a _funnel.csv, in the current directory
```

**2. Filter** (streams the file, never changes the input):

```bash
python data_processing/filter_cases.py ~/mined_cases.csv $CSV --cap 5 --steps same_pair_error_change_cap,environment_errors,non_repairs
```

**3. Fine-tune and test one model** (encode → train → test; `slurm/run_stage.py` is a plain Python script, it only lives in that folder):

```bash
SPLIT_MODE=per_project python slurm/run_stage.py encode --model codet5p
SPLIT_MODE=per_project python slurm/run_stage.py train  --model codet5p
SPLIT_MODE=per_project python slurm/run_stage.py test   --model codet5p     # writes test_predictions.json and metrics.json (BLEU, CodeBLEU, EM)
```

**4. Check whether the repairs pass** (clones each project, swaps each candidate into the real test, runs `pytest`):

```bash
python -m data_processing.plausibility_test --results $OUT --models codet5p plbart codegen --workdir /tmp/plausibility \
    --workers 4 --k 5 --span-control --out-name plausibility_v3.json
```

**5. Prompt a model instead of fine-tuning** (local with vLLM, or through OpenRouter):

```bash
python -m data_processing.vllm_run --model Qwen/Qwen3-Coder-30B-A3B-Instruct --split-dir $OUT/codet5p/0.8 --out-dir $HOME/eval_llm/qwen3coder --n 5
python -m data_processing.openrouter_run --model particle-ai/particle-1:free --split-dir $OUT/codet5p/0.8 --out-dir $HOME/eval_or/particle1 --sample 300 --seed 7 --n 1
```

**6. Java (TaRBench) for comparison**: plausibility with Maven and the Java CodeBLEU, see `docs/REPRODUCE.md` section 10.

## The dataset

One row per repaired test, `|`-separated, with multiline fields (read it with the `csv` module, not `wc -l`):

| column | content |
|---|---|
| `repository_name`, `relative_path`, `test_name` | where the test lives |
| `broken_hash`, `repaired_hash` | the commit pair: the test is broken at `broken_hash` and repaired at `repaired_hash` |
| `annotated_code` | the test and the source diff with special tokens (below) |
| `outdated_test_log` | the pytest output of the broken test |
| `broken_date`, `repaired_date` | commit dates (used for the chronological split) |

Special tokens in `annotated_code`: `[<TESTCONTEXT>]…[</TESTCONTEXT>]` (the broken test), `[<BREAKAGE>]…[</BREAKAGE>]` (lines broken by the source change),
`[<REPAIRCONTEXT>]…[</REPAIRCONTEXT>]` with `[<HUNK>]…[</HUNK>]` (the source diff), `[<REPAIREDTEST>]…[</REPAIREDTEST>]` (the target).

Sizes of the dataset used in the thesis: **16,914** mined cases from 477 repositories, **14,090** after filtering. A new GitHub search returns other repositories
(the search results and the repositories change over time), so a fresh mining run gives a similar but different dataset. To mine the same repositories from the same commits,
`data/mining_start_points.txt` lists the 476 repositories of the dataset with the commit each was started from, and `python repository_search/run_bands.py --replay data/mining_start_points.txt` processes exactly those
(step 2 of `docs/REPRODUCE.md`; `data_processing/compare_cases.py` compares the result with the dataset). Dependencies are installed as they are today and tests can be flaky, so a replay is expected to be very close, not guaranteed identical
(a test replay of one small repository gave the same 7 cases). The numbers in `docs/results/` are reproduced from the dataset files.

If you need to share the dataset, a scrubbing script is available to scrub any sensitive information: it replaces the paths of the machine that mined it in the pytest logs and every string that looks like an access
token or a private key (the cases include third-party code that contains example keys), and writes a report of every replacement:

```bash
python data_processing/scrub_cases.py mined_cases.csv mined_cases_public.csv
python data_processing/zip_dataset.py mined_cases_public.zip mined_cases_public.csv mined_cases_public.csv.scrub_report.json   # + .sha256
```

The split is **by commit and in time**: no commit is in two sets. `--split-mode global` takes the oldest commits of the whole dataset for training;
`--split-mode per_project` (used for the comparison with TaRGet) takes the older commits of every project. Details: `docs/REPRODUCE.md` section 4.

## Using the code from Python

The command-line stages call the `Eftt` class (encode, fine-tune, test), which you can also use in a notebook or script.
Imports are resolved from the repository root, so start Python in the PyTaRGET directory (or put it on `sys.path`):

```python
from pathlib import Path
from data_processing.encode_tune_test import Eftt

experiment = Eftt(Path("annotated_cases.csv"), Path("results"), "codet5p", 0.8, 20, hftoken=None, batch_size=8, java=False)
experiment.encode(); experiment.train(); experiment.validate()      # codet5p | plbart | codegen
```

Instruction-tuned models (`qwen`, `qwen3`, `deepseek`, `gemma`) can be run with `Eftt.validate_llm()`; the vLLM and OpenRouter runners above are the maintained way for the thesis experiments.
For Java the string `"ref"` as train size selects the Java prompt and the Java metrics; the BLEU and CodeBLEU printed by `validate_llm()` are the Python versions, so do not report them for Java.

## Repository map

```
repository_search/   mining: GitHubSearch.py (search), run_bands.py (size bands), main_repository_miner.py, repository_actions.py (checkout, run tests, annotate)
data_processing/     encoding and splits (encode.py, encode_tune_test.py), training and testing (train.py, test.py, llm_test.py), metrics (CodeBLEU/, jCodeBLEU/),
                     plausibility (plausibility_test.py, java_plausibility.py), subsets (build_*_subset.py), context ablation, agent workspaces
slurm/               run_stage.py (the command-line entry for one fine-tuning stage) and batch scripts for Slurm clusters (optional)
scripts/agent/       agent runs in an offline sandbox (mini-SWE-agent)
scripts/delegation/  delegation experiment: tasks, tools, scoring
scripts/thesis_analysis/  report scripts that write docs/results/*
tests/               pytest suite (about 485 tests; tests/data/tiny_cases.csv is a 28-case fixture)
docs/                REPRODUCE.md, plans, results/
```

## Limitations

- **Contamination**: the models may have seen the public repositories, and 65% of the mined cases are 2026 commits; treat absolute numbers with care.
- **Cases cluster**: a few commits give many cases (the filter caps five cases per identical change); split by commit, never by case.
- **Not like for like with the paper**: Python/pytest against Java/Maven, a different input window (1024 tokens for CodeT5+ and PLBART) and training size.
  The differences are listed in `docs/thesis_references.md` and `PIPELINE_NOTES.md`.
- Plausibility runs untrusted code; tests that fail for environment reasons (missing system libraries, network) are counted separately, not as model errors.

## Reference

This work compares against: A. S. Yaraghi, D. Holden, N. Kahani, L. Briand, *Automated Test Case Repair Using Language Models*, IEEE Transactions on Software Engineering 51(4), 2025
([arXiv:2401.06765](https://arxiv.org/abs/2401.06765)); the Java benchmark TaRBench and the authors' published predictions are used in `docs/REPRODUCE.md`, step 10.

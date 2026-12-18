# PyTaRGET

Automated repair of broken **Python** unit tests with language models, and a comparison with the Java benchmark of the
[TaRGet paper](https://arxiv.org/abs/2401.06765). A test breaks when the code it tests changes; the task is to repair the *test*.

The repository covers everything from raw data to the numbers in the thesis:

| stage | what it does | main entry points |
|---|---|---|
| **1. Mining** | finds broken → repaired Python tests in the history of GitHub projects | `repository_search/run_bands.py`, `repository_search/GitHubSearch.py` |
| **2. Filtering** | removes near-duplicate and non-repair cases (16,914 → 14,090) | `data_processing/filter_cases.py` |
| **3. Fine-tuning** | CodeT5+, PLBART, CodeGen on a commit-based split | `slurm/run_stage.py` |
| **4. Prompting** | local models (vLLM) and OpenRouter models, with and without extra context | `data_processing/vllm_run.py`, `data_processing/openrouter_run.py`, `data_processing/context_ablation.py` |
| **5. Evaluation** | EM, BLEU, CodeBLEU and *plausible repair* (the repaired test is executed), Python and Java | `data_processing/plausibility_test.py`, `data_processing/java_plausibility.py` |
| **6. Agents** | a model with a shell repairs the test in an offline sandbox | `scripts/agent/` |
| **7. Delegation** | a strong model hands test repair to a cheaper local model and checks it by running the tests | `scripts/delegation/` |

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
./setup_venv.sh                    # creates ./venv (Python 3.12+), installs requirements.txt and tree-sitter==0.24.0
source venv/bin/activate           # pip warns about a tree-sitter conflict: expected
```

Further environments (Java metrics, vLLM, agents) and the Java toolchain are described in
[`docs/REPRODUCE.md`, section 1](docs/REPRODUCE.md#1-environments-and-downloads). Quick check of the installation (about 6 minutes, no GPU):

```bash
python -m pytest -q --ignore=tests/test_find_repaired_cases_integration.py
```

The ignored file runs the miner on real repositories (about 12 minutes, needs network).

## The pipeline

Set a few variables once. `$CSV` is the filtered dataset; `$OUT` receives the fine-tuning results.

```bash
export GITHUB_TOKEN=$(gh auth token)      # public read access is enough; never commit it
export CSV=$HOME/filtered_cases.csv
export OUT=$HOME/eval_results_perproject
```

### 1. Mine

Hours to days; resumable; stop cleanly with Ctrl-C or `kill -INT`. To mine the same repositories as the thesis, add `--replay data/mining_start_points.txt` (see "The dataset").

```bash
cd ~ && PYTARGET_VERSION=v2 PYTARGET_REQUIRE_SOURCE_CHANGE=1 PYTARGET_ENV_FAILURE_LIMIT=10 PYTARGET_FILE_FAILURE_LIMIT=3 PYTARGET_MAX_PAIRS=100 \
    python ~/PyTaRGET/repository_search/run_bands.py --workers 4 --size-start 1000
# -> annotated_cases_<name>_<revision>.csv (the mined cases; called mined_cases.csv below), processed_repositories_<name>_<revision>.txt and a _funnel.csv, in the current directory
```

### 2. Filter

Streams the file and never changes the input.

```bash
python data_processing/filter_cases.py ~/mined_cases.csv $CSV --cap 5 --steps same_pair_error_change_cap,environment_errors,non_repairs
```

### 3. Fine-tune and test (CodeT5+, PLBART, CodeGen)

Encode → train → test; `slurm/run_stage.py` is a plain Python script, it only lives in that folder. Each stage can be started again after an interruption.

```bash
export SPLIT_MODE=per_project             # the TaRGet paper's split; `global` takes the oldest commits of the whole dataset
for stage in encode train test; do python slurm/run_stage.py $stage --model codet5p; done    # also plbart, codegen
# -> $OUT/codet5p/0.8/{splits/, checkpoint-best/, test_predictions.json (20 candidates per case), metrics.json (BLEU, CodeBLEU, EM)}
```

### 4. Prompt a model

The prompt holds the broken test, the lines broken by the source change and the most relevant hunks of the source diff. Local models run with vLLM (a separate environment, see `docs/REPRODUCE.md` section 1), hosted models through OpenRouter.
`--split-dir` is a directory with `splits/test.json`; the output directory gets `test_predictions.json`.

```bash
# local: 5 candidates per case
python -m data_processing.vllm_run --model Qwen/Qwen3-Coder-30B-A3B-Instruct --split-dir $OUT/codet5p/0.8 --out-dir ~/eval_llm/qwen3coder --n 5
python -m data_processing.vllm_run --model openai/gpt-oss-20b --reasoning-effort low --reindent --max-new-tokens 2048 --split-dir $OUT/codet5p/0.8 --out-dir ~/eval_llm/gptoss20b --n 5

# OpenRouter, free models (about 15 requests per minute; which models are free changes: see docs/REPRODUCE.md, section 9)
python -m data_processing.openrouter_run --model nvidia/nemotron-3-ultra-550b-a55b:free --split-dir $OUT/codet5p/0.8 --out-dir ~/eval_or/nemotron --n 1 --workers 3 --requests-per-minute 15 --sample 300 --seed 7
# OpenRouter, paid models: explicit consent, the price (USD per 1M tokens) and a spending cap are required
python -m data_processing.openrouter_run --model qwen/qwen3-coder --allow-paid --price-in 0.30 --price-out 1.00 --max-cost 2.0 --split-dir $OUT/codet5p/0.8 --out-dir ~/eval_paid/q3c --n 1 --workers 4
```

Extra context in the prompt, tested one source at a time: **B** the pytest output of the broken test, **C** definitions of the symbols in the broken lines, **BC** both. Build the context once, then pass it to either runner:

```bash
python -m data_processing.context_ablation build --split-dir ~/eval_results_perproject_llm/contrast300 --out ~/context.json --workdir /tmp/ablation       # a contrast subset (below); clones the projects partially, a few minutes
python -m data_processing.vllm_run --model Qwen/Qwen3-Coder-30B-A3B-Instruct --split-dir ~/eval_results_perproject_llm/contrast300 --out-dir ~/eval_llm/qwen3coder_B --n 1 --context-variant B --context-file ~/context.json
```

To compare models on a few hundred cases that contain both easy and hard ones, `data_processing/build_contrast_subset.py` (Python) and `build_java_contrast_subset.py` (Java) draw a *contrast subset*: half the cases that at least one reference model solved, half that none solved. Scores on it are weighted by the real group sizes (`docs/REPRODUCE.md`, section 7).

### 5. Evaluate

Fine-tuning writes BLEU, CodeBLEU and EM to `metrics.json` (best of the 20 candidates, as in the TaRGet paper). Whether a repair *works* is measured by running it: the project is cloned at the repaired commit, the
unmodified repaired test must pass (the control), then each candidate is swapped into the test and run with `pytest`; `--span-control` also runs the test with the repaired lines replaced by `pass`, so a test that passes anyway is not counted as a repair.

```bash
# fine-tuned models: reads $OUT/<model>/0.8/
python -m data_processing.plausibility_test --results $OUT --models codet5p plbart codegen --workdir /tmp/plausibility --workers 4 --k 5 --span-control --out-name plausibility_v3.json
# any prediction file (prompted models, agents)
python -m data_processing.plausibility_test <dir>/splits/test.json <dir>/test_predictions.json --workdir /tmp/plaus --k 5 --workers 4 --span-control --out result.json
python -m data_processing.plausibility_report --results $OUT          # plausible@1 / @5 / @k per model
```

Java (TaRBench): `python -m data_processing.java_plausibility --split-dir <dir> --predictions <dir>/test_predictions.json --out result.json --workdir /tmp/jplaus` runs Maven; Java BLEU and CodeBLEU need their own environment
(`scripts/thesis_analysis/java_codebleu.py`, `docs/REPRODUCE.md` sections 1 and 10).

### 6. Agents

mini-SWE-agent (a bash-only agent) with a local model repairs one test per workspace. A workspace is the project at the repaired commit with the broken test restored and the history removed; the whole run happens in a private network
namespace, so the agent cannot fetch the answer. For Python, all other tests changed by the same repair are reverted too, so they cannot be copied.

```bash
PYTHONPATH=. python scripts/agent/prepare_cases.py --split-dir <contrast dir> --root ~/agent_work --n 100 --sibling-safe        # workspaces and one virtualenv per project (needs network)
# run scripts/agent/run_cases.py next to a vLLM server inside `unshare -rn` (the exact commands: docs/REPRODUCE.md, section 12), then
PYTHONPATH=. python scripts/agent/score_layout.py <contrast dir> ~/agent_work ~/eval_agent/<run> ~/eval_agent_plaus/<run>      # then plausibility_test as above
```

Java: `scripts/agent/prepare_cases_java.py`, `warm_cases_java.py`, `run_cases_java.py` and `java_agent_score.py` do the same with Maven offline.

### 7. Delegation

Can a strong coding model save its own usage by handing test repair to a cheaper, local model, with test execution as the check? A **task** is a Java/Maven project at a commit whose main source was updated, with the *old* tests of the
parent commit (they no longer compile or pass). Two arms repair it: **solo** (the strong model works alone with `tools/run_tests`) and **delegate** (the strong model calls `tools/repair`: it hands the failing test files to the local
model, rolls back what does not help, runs the tests and reviews the result for weakened tests, and reads nothing further after an ACCEPT). `scripts/delegation/score_task.py` scores both the same way: the module must compile, every old test must still exist and pass,
no test may have fewer assertions than in the real repair, and no source file or `pom.xml` may change.

```bash
# the delegate: Inkling-2-Mini with vLLM and mini-SWE-agent in a no-network namespace (commands: docs/REPRODUCE.md, section 13), then per task:
python scripts/delegation/new_task.py fresh_exp4j fasseg/exp4j 377eb0cb913ee9445f8b3773b5368ee078140c74 1640d4f52d6a2d6297b1f35a4899148df96d417c   # a TaRBench commit pair: update, parent
python scripts/delegation/launcher.py new-run fresh_exp4j solo 1                       # prepares a workspace and prompt.md for the solo arm
python scripts/delegation/launcher.py new-run fresh_exp4j delegate 1 --strategy S6 --context auto --verify repair --delegate-model inkling-agent
#   give each prompt.md to a fresh Claude Code sub-agent and note its token use
python scripts/delegation/score_task.py <run workspace> <task dir>                     # strict score of a finished run
PYTHONPATH=. ~/tarVenv/bin/python scripts/delegation/text_scores.py <run workspace> <task dir>      # EM / BLEU / CodeBLEU against the real repair (Java environment)
python scripts/delegation/launcher.py finish-run <run id> --tokens N --tool-uses N --duration-s S   # scores the run and records the strong model's usage; `launcher.py status` lists all runs
# token counts per run come from the sub-agent transcripts: register each run with its agent id, then build the table of all runs
AGENT_TASKS_DIR=<folder with the sub-agents' task transcripts> python scripts/delegation/batch_report.py <run id> <agent id>
python scripts/delegation/results_table.py                                             # all runs with tokens in and out, commits and scores
```

Design, tools and prompts: `docs/delegation_tools.md`, `docs/delegation_prompts/`, `docs/delegation_experiment_plan.md`; results of the runs: `docs/results/delegation_*.md`.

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

**Get the dataset.** The mined cases are released as `annotated_cases_v2_pr59_public.zip`: **16,914** cases from 477 repositories, with the machine's paths and secret-looking strings scrubbed (`sha256sum -c annotated_cases_v2_pr59_public.zip.sha256`).
The experiments use the **14,090** cases that remain after filtering, so filter the released file once:

```bash
unzip annotated_cases_v2_pr59_public.zip                          # -> annotated_cases_v2_pr59_public.csv (the zip holds only the dataset)
ln -s $PWD/annotated_cases_v2_pr59_public.csv ~/mined_cases.csv   # the name the commands in this README use
python data_processing/filter_cases.py ~/mined_cases.csv ~/filtered_cases.csv --cap 5 --steps same_pair_error_change_cap,environment_errors,non_repairs
# the report must end with: Chain: 16914 -> same_pair_error_change_cap: 14414 -> environment_errors: 14363 -> non_repairs: 14090
```

The three steps cap the cases that one source change produces in many tests (5 per identical change), drop failures caused by the machine (a missing module, the network) and drop "repairs" that only disable or delete the test.
Do not change the order of `--steps` or the cap: they give the 14,090 cases of the experiments (and `compare_cases.py` can check the result against another file).

Sizes of the dataset used in the thesis: **16,914** mined cases, **14,090** after filtering. A new GitHub search returns other repositories
(the search results and the repositories change over time), so a fresh mining run gives a similar but different dataset. To mine the same repositories from the same commits,
`data/mining_start_points.txt` lists the 476 repositories of the dataset with the commit each was started from, and `python repository_search/run_bands.py --replay data/mining_start_points.txt` processes exactly those
(step 2 of `docs/REPRODUCE.md`; `data_processing/compare_cases.py` compares the result with the dataset). Dependencies are installed as they are today and tests can be flaky, so a replay is expected to be very close, not guaranteed identical
(a test replay of one small repository gave the same 7 cases). The numbers in `docs/results/` are reproduced from the dataset files.

If you need to share the dataset, a scrubbing script is available to scrub any sensitive information: it replaces the paths of the machine that mined it in the pytest logs and every string that looks like an access
token or a private key (the cases include third-party code that contains example keys), and writes a report of every replacement:

```bash
python data_processing/scrub_cases.py mined_cases.csv mined_cases_public.csv
python data_processing/zip_dataset.py mined_cases_public.zip mined_cases_public.csv   # + .sha256; the scrub report stays next to the CSV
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

## Reference

This work compares against: A. S. Yaraghi, D. Holden, N. Kahani, L. Briand, *Automated Test Case Repair Using Language Models*, IEEE Transactions on Software Engineering 51(4), 2025
([arXiv:2401.06765](https://arxiv.org/abs/2401.06765)); the Java benchmark TaRBench and the authors' published predictions are used in `docs/REPRODUCE.md`, step 10.

"""
Experiment directory for fine-tuning on the AUTHORS' data (TaRBench, Java) cut down to the size of our Python training set, to compare Java and Python at an equal training size:

  python -m data_processing.build_tarbench_experiment --out ~/eval_tarbench_cut --model codet5p --train-cases 8613
  # then (ask the user before submitting):  OUT=~/eval_tarbench_cut slurm/submit_pipeline.sh --from train codet5p     (or slurm/tarbench_cut.sbatch)

Reads TaRGet_Results/Best_on_TaRBench/{train,valid,test}.json (published: the input/output text of the authors' IO2 format, one case per row) and writes, in the layout the train and
test stages expect (<out>/<model>/0.8/): tokenizer/, train.pkl, valid.pkl, test.pkl, splits/{train,valid,test}.json, tarbench_cut.json. The training set keeps the NEWEST commits of every
project (data_processing/train_fraction.py, the paper's way of downsizing, RQ3.1) until about `--train-cases` cases that fit the input window remain; validation and test are the
authors' complete files (cases that do not fit the window are dropped, as for our Python data, and counted). The splits files keep only ID, input, output and the commit columns
(the authors' dataset.json has the rest, looked up by ID for the plausibility runs). Scores of the test stage: BLEU/EM are valid, its CodeBLEU is the PYTHON one: recompute the
CodeBLEU for Java (scripts/thesis_analysis/score_java_predictions.py, tarVenv).
"""
import argparse
import json
import os
import pickle
import tempfile
from pathlib import Path

import pandas as pd

from data_processing.encode_tune_test import Eftt
from data_processing.train_fraction import describe, select_recent_per_project

KEEP = ["ID", "input", "output", "name", "bCommit", "aCommit", "aCommitTime"]
DEFAULT_SRC = Path.home() / "references/TaRGet_Results_download/TaRGet_Results/Best_on_TaRBench"


def load(path, limit=None):
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    return pd.DataFrame([{k: r.get(k) for k in KEEP} for r in rows[:limit]])


def fits(dataset, tokenizer, frame):
    """Boolean list: input and output of the row fit into the tokenizer's window (the rule of ATRDataset.has_valid_length)."""
    return [dataset.has_valid_length(dataset.get_input(row, tokenizer), dataset.get_output(row, tokenizer)) for _, row in frame.iterrows()]


def dump(obj, path):
    handle, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(handle, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def build(src, out, model="codet5p", train_cases=8613, train_size="0.8", limit=None, beam=20):
    experiment = Path(out) / model / train_size
    experiment.mkdir(parents=True, exist_ok=True)
    eftt = Eftt(Path("unused.csv"), Path(out), model, float(train_size), beam_size=beam, batch_size=8)      # creates and saves the tokenizer
    tokenizer, cls = eftt.tokenizer, eftt.dataset_class
    probe = object.__new__(cls)
    probe.initialize_tokens(tokenizer)
    probe.max_length = tokenizer.model_max_length
    train, valid, test = (load(Path(src) / f"{name}.json", limit) for name in ("train", "valid", "test"))
    fit = fits(probe, tokenizer, train)
    print(f"training rows that fit {tokenizer.model_max_length} tokens: {sum(fit)} of {len(train)}", flush=True)
    train = train[fit].reset_index(drop=True)
    meta = pd.DataFrame({"repository_name": train["ID"].str.rsplit(":", n=1).str[0], "broken_hash": train["bCommit"],
                         "broken_date": pd.to_datetime(train["aCommitTime"].astype(float), unit="s", utc=True)})
    kept = select_recent_per_project(meta, min(1.0, train_cases / len(train)))
    info = describe(meta, kept)
    train = train.iloc[kept].reset_index(drop=True)
    print(f"kept {info}", flush=True)
    datasets = {}
    for name, frame in (("train", train), ("valid", valid), ("test", test)):
        datasets[name] = cls(frame, tokenizer, name, experiment)
        print(f"{name}: {len(datasets[name])} of {len(frame)} cases fit the window", flush=True)
    for name, ds in datasets.items():
        dump(ds, experiment / f"{name}.pkl")
    report = info | {"train_cases_requested": train_cases, "valid_cases": len(datasets["valid"]), "test_cases": len(datasets["test"]),
                     "test_cases_total": len(test), "valid_cases_total": len(valid), "projects_in_test": int(test["ID"].str.rsplit(":", n=1).str[0].nunique())}
    (experiment / "tarbench_cut.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--out", default=os.path.expanduser("~/eval_tarbench_cut"))
    ap.add_argument("--model", default="codet5p", choices=["codet5p", "plbart", "codegen"])
    ap.add_argument("--train-cases", type=int, default=8613, help="training cases to keep (our Python CodeT5+ training set: 8613)")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: only the first N rows of every file")
    args = ap.parse_args()
    print(build(args.src, args.out, args.model, args.train_cases, limit=args.limit))


if __name__ == "__main__":
    main()

#!/usr/bin/bash
# Fine-tune on the AUTHORS' Java data (TaRBench) cut down to our Python training size, then generate 20 candidates for their complete test set.
# Steps: build the experiment directory (newest commits per project, 8613 training cases; data_processing/build_tarbench_experiment.py), train, test.
# Safe to start again (every step resumes); exit status 75 = stopped by the time limit: submit it again.
#   sbatch --export=ALL,MODEL=codet5p slurm/tarbench_cut.sbatch
#SBATCH -J tbcut
#SBATCH -p gpu
#SBATCH --gres=gpu:h200-141g:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 1-12:00:00
#SBATCH --signal=B:TERM@300
#SBATCH -o slurm/logs/%x-%j.out
#SBATCH --requeue
set -euo pipefail
source "${PYTAROGET_DIR:-$HOME/PyTaRGET}/slurm/env.sh"
MODEL="${MODEL:-codet5p}"
export OUT="$HOME/eval_tarbench_cut"
echo "tarbench_cut $MODEL on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
if [ ! -f "$OUT/$MODEL/0.8/test.pkl" ]; then
    cd "$ROOT"
    "$PY" -m data_processing.build_tarbench_experiment --out "$OUT" --model "$MODEL" --train-cases 8613
fi
run_stage train --model "$MODEL"
run_stage test --model "$MODEL"

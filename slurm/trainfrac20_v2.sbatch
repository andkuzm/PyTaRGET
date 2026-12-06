#!/usr/bin/bash
# Training-size experiment, 20% point, version 2 (projects that have no validation/test case are dropped first, see
# data_processing/train_fraction.py): build the 20% training subset of one model, fine-tune it, generate and score the test split.
# One job per model. Safe to start again (every stage resumes). Exit status 75 = stopped by the time limit: submit it again.
#   sbatch --export=ALL,MODEL=codet5p slurm/trainfrac20_v2.sbatch       (GPU type is set below; override with --gres)
#SBATCH -J tf20v2
#SBATCH -p gpu
#SBATCH --gres=gpu:h200-141g:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 2-00:00:00
#SBATCH --signal=B:TERM@300
#SBATCH -o slurm/logs/%x-%j.out
#SBATCH --requeue
set -euo pipefail
source "${PYTAROGET_DIR:-$HOME/PyTaRGET}/slurm/env.sh"
: "${MODEL:?set MODEL=codet5p|plbart|codegen}"
export SPLIT_MODE=per_project
BASE="$HOME/eval_results_perproject_trainfrac_v2"
export OUT="$BASE/20"
echo "tf20v2 $MODEL on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
if [ ! -f "$OUT/$MODEL/0.8/train.pkl" ]; then
    cd "$ROOT"
    "$PY" -m data_processing.make_trainfrac_dirs --src "$HOME/eval_results_perproject" --out "$BASE" --models "$MODEL" \
        --fractions 0.2 --drop-train-only
fi
run_stage train --model "$MODEL"
run_stage test --model "$MODEL"

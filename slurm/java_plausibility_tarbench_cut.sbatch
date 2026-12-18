#!/usr/bin/bash
# CPU: Java plausibility of the downsized CodeT5+ (TaRBench cut to our training size) on the 600-case random sample (seed 7), top 5 candidates, reference control first.
# RESUMABLE: results are read from <D>/java_plausibility.json and cases already in it are skipped; submit again to continue. To retry cases whose reference check failed in an earlier run,
# remove their entries from that file first (the first run is kept as java_plausibility_first_run.json).
#   sbatch slurm/java_plausibility_tarbench_cut.sbatch        (WORKERS=4 by default; override: sbatch --export=ALL,WORKERS=6 ...)
# WARNING: clones third-party repositories and runs their build and test code (model-generated candidates).
#SBATCH -J java-plaus-cut
#SBATCH -p amd
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH --signal=B:TERM@300
#SBATCH -o slurm/logs/%x-%j.out
set -uo pipefail
cd "$HOME/PyTaRGET"
D="$HOME/eval_tarbench_cut/codet5p/javaplaus_N600"
SCRATCH="/tmp/javaplaus_cut_${USER}_${SLURM_JOB_ID:-manual}"; mkdir -p "$SCRATCH"
echo "=== java plausibility (cut) $(date) on $(hostname), workers ${WORKERS:-4}"
env -u GH_TOKEN -u HF_TOKEN PYTHONPATH="$HOME/PyTaRGET" "$HOME/venv3.12/bin/python" -u -m data_processing.java_plausibility --split-dir "$D" --predictions "$D/test_predictions.json" \
    --out "$D/java_plausibility.json" --workdir "$SCRATCH" --workers "${WORKERS:-4}" --max-rank 5 &
pid=$!; trap 'kill -INT "$pid" 2>/dev/null' TERM; wait "$pid"; rc=$?; if kill -0 "$pid" 2>/dev/null; then wait "$pid"; rc=$?; fi
echo "=== exit $rc $(date)"
rm -rf "$SCRATCH"

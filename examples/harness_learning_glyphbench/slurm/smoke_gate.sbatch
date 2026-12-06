#!/bin/bash
#SBATCH --job-name=glyph-gate
#SBATCH --account=pi_sniekum_umass_edu
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
# Go/no-go between a smoke job and unattended training runs: reads the smoke job's log and chain
# state and exits non-zero unless the full runs are worth starting. Submit from
# examples/harness_learning_glyphbench/ and make the training jobs depend on it:
#   gate=$(sbatch --parsable --dependency=afterok:$SMOKE --kill-on-invalid-dep=yes slurm/smoke_gate.sbatch $SMOKE)
#   sbatch --dependency=afterok:$gate --kill-on-invalid-dep=yes --time=5-00:00:00 ... slurm/train.sbatch
# Checks:
#   1. speed: the smoke run's 2 updates (with startup) took at most MAX_TRAIN_MIN [140] minutes,
#      so that 80 updates with a 20% margin fit in the 5-day limit;
#   2. the proposer wrote at least MIN_VALID [4] revisions that execute, out of 64.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
SMOKE=${1:?smoke job id}
source slurm/unity_env.sh
LOG=logs/glyph-smoke-$SMOKE.out
hostname; date
sleep 30   # let the smoke job's last writes reach the shared filesystems
grep -q "^SMOKE DONE" "$LOG" || { echo "GATE FAIL: $LOG has no SMOKE DONE"; exit 1; }
MIN=$(grep -oP 'training took \K[0-9]+' "$LOG" | tail -1)
echo "smoke training took ${MIN:-?} min for 2 updates (limit ${MAX_TRAIN_MIN:-140})"
[ -n "$MIN" ] && [ "$MIN" -le "${MAX_TRAIN_MIN:-140}" ] || { echo "GATE FAIL: too slow for 80 updates in 5 days"; exit 1; }
VALID=$(/usr/bin/python3 - "$PRL_OUTPUT_DIR/smoke_$SMOKE/chain_state" <<'EOF'
import glob, json, sys

valid = total = 0
for path in glob.glob(sys.argv[1] + "/chain_*.json"):
    st = json.load(open(path))
    for rec in st["history"]:
        valid, total = valid + rec["n_valid"], total + rec["n_cands"]
    for pend in st["pending"].values():
        valid, total = valid + sum(c["score"] is not None for c in pend["cands"]), total + len(pend["cands"])
print(valid, total)
EOF
)
echo "revisions that execute: ${VALID% *} of ${VALID#* } (minimum ${MIN_VALID:-4})"
[ "${VALID% *}" -ge "${MIN_VALID:-4}" ] || { echo "GATE FAIL: the proposer writes almost no executable harness"; exit 1; }
echo "GATE PASS"

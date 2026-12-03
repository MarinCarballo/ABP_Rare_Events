#!/usr/bin/env bash
#SBATCH --job-name=abp_three_noises
#SBATCH --partition=nariman
#SBATCH --time=7-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=96G
#SBATCH --array=0-2
#SBATCH --error=/home/nst/amarin/Desktop/ABP_Rare_Events/ABPNoiseSweep/errors/abp_three_noises_%A_%a.err
#SBATCH --output=/home/nst/amarin/Desktop/ABP_Rare_Events/ABPNoiseSweep/errors/abp_three_noises_%A_%a.out

set -euo pipefail
PROJECT_DIR="${ABP_PROJECT_DIR:-/home/nst/amarin/Desktop/ABP_Rare_Events/ABPNoiseSweep}"
cd "$PROJECT_DIR"

# Task 0 is the matched reference; tasks 1 and 2 reduce Dt=Dr=D.
# If changing the number of entries, update #SBATCH --array accordingly.
D_VALUES=(0.025 0.010 0.005)
ARRAY_INDEX="${SLURM_ARRAY_TASK_ID:?Submit using sbatch --array, or select a task for --dry-run.}"
ARRAY_JOB_ID="${SLURM_ARRAY_JOB_ID:?Missing Slurm array job ID.}"
if [[ ! "$ARRAY_INDEX" =~ ^[0-9]+$ ]] || (( ${#ARRAY_INDEX} > 2 )); then
    echo "ERROR: invalid array index: $ARRAY_INDEX" >&2; exit 1
fi
ARRAY_INDEX=$((10#$ARRAY_INDEX))
if (( ARRAY_INDEX >= ${#D_VALUES[@]} )); then
    echo "ERROR: invalid array index: $ARRAY_INDEX" >&2; exit 1
fi
WORKER=run/submit_low_noise_single.sh
if [[ ! -f "$WORKER" ]]; then
    echo "ERROR: upload $WORKER alongside this submission file." >&2; exit 1
fi

# Select D explicitly so an old exported ABP_D_VALUES cannot override the grid.
export ABP_D_VALUES="${D_VALUES[$ARRAY_INDEX]}"
echo "Three-noise comparison: array=$ARRAY_JOB_ID | task=$ARRAY_INDEX | D=$ABP_D_VALUES"

# Reuse the validated single-case setup, including v/T and all workload defaults.
# Its non-array guard is satisfied only inside this child process; Slurm keeps
# managing the original array task and its %A_%a log files.
(
    export SLURM_JOB_ID="${SLURM_JOB_ID:-${ARRAY_JOB_ID}_${ARRAY_INDEX}}"
    unset SLURM_ARRAY_TASK_ID SLURM_ARRAY_JOB_ID
    exec bash "$WORKER" "$@"
)

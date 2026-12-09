#!/usr/bin/env bash
# D = 0.01 speed sweep at the Fokker-Planck speeds (v = ratio * 0.3325), with the slab (y, theta)
# and reactive-segment histograms (branch slab-reactive-histograms).
#
# Why 3e11 production moves: at D = 0.01 the stage-1 runs gave
#   3e10 moves -> 190-270 round trips, 12-26 of 128 chains with none, 6-22 chains carrying the cut
#   1e11 moves -> 764 round trips, every chain >= 1 (median 6), jackknife se(y*) = 0.003
# 3e11 gives ~2300 round trips (~18 per chain). Learning (250 iterations, ~1.3e11 moves) is
# unchanged. Check the run time of job 3491275 (D=0.01, v=0.39, 1e11) before submitting:
#   grep -iE "elapsed|production complete" errors/abp_low_noise_single_3491275.out
#
# Run on the login node:
#   cd /home/nst/amarin/Desktop/ABP_Rare_Events/ABPNoiseSweep
#   git fetch && git checkout slab-reactive-histograms
#   bash run/submit_D0p01_speed_sweep.sh --dry-run
#   bash run/submit_D0p01_speed_sweep.sh

set -euo pipefail
PROJECT_DIR="${ABP_PROJECT_DIR:-/home/nst/amarin/Desktop/ABP_Rare_Events/ABPNoiseSweep}"
cd "$PROJECT_DIR"
mkdir -p errors data

DRY_RUN=false
for argument in "$@"; do
    case "$argument" in
        --dry-run) DRY_RUN=true ;;
        *) echo "ERROR: unsupported argument: $argument" >&2; exit 1 ;;
    esac
done

D=0.010
T=50.0
DT=0.01
NPROD=300000000000         # 3e11 production moves
# Whole-path histograms keep x(t) > PATH_FILTER. The default (-1) cut the well cloud in half; -1.5 is
# the lower edge of the path x grid, and the cloud reaches only x ~ -1.3 (D <= 0.025).
PATH_FILTER=-1.5

# Columns: v  v/v_c label (FP speed grid, v = ratio * 0.3325)
CASES=(
    "0.2993 0.90"
    "0.3159 0.95"
    "0.3225 0.97"
    "0.3325 1.00"
    "0.3491 1.05"
    "0.3658 1.10"
    "0.3990 1.20"
    "0.4489 1.35"
    "0.4988 1.50"
)

LEDGER="data/D0p01_speed_sweep_jobs.csv"
[[ -f "$LEDGER" ]] || echo "submitted_at,job_id,D,v,v_over_vc_label,T,dt,production_moves,git_commit" > "$LEDGER"
COMMIT=$(git rev-parse --short HEAD)

for case in "${CASES[@]}"; do
    read -r V LABEL <<< "$case"
    name="abp_D${D//./p}_v${V//./p}"
    echo "------------------------------------------------------------"
    echo "D=$D v=$V (v/vc ~ $LABEL) T=$T dt=$DT production moves=$NPROD path filter x>$PATH_FILTER commit=$COMMIT"
    if [[ "$DRY_RUN" == true ]]; then
        ABP_D_VALUES="$D" ABP_V="$V" ABP_TRAJECTORY_T="$T" ABP_DT="$DT" ABP_N_PROD_OBS_TOTAL="$NPROD" \
            ABP_PATH_FILTER_X_MIN="$PATH_FILTER" bash run/submit_low_noise_single.sh --dry-run
    else
        job_id=$(ABP_D_VALUES="$D" ABP_V="$V" ABP_TRAJECTORY_T="$T" ABP_DT="$DT" ABP_N_PROD_OBS_TOTAL="$NPROD" \
            ABP_PATH_FILTER_X_MIN="$PATH_FILTER" sbatch --parsable --export=ALL --job-name="$name" run/submit_low_noise_single.sh)
        echo "submitted job $job_id"
        echo "$(date -Iseconds),$job_id,$D,$V,$LABEL,$T,$DT,$NPROD,$COMMIT" >> "$LEDGER"
    fi
done
echo "------------------------------------------------------------"
[[ "$DRY_RUN" == true ]] && echo "Dry run only: nothing submitted." || echo "Ledger: $LEDGER"

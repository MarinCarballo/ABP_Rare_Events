#!/usr/bin/env bash
# Stage 1 of the low-noise MUCA ladder (compare with Fokker-Planck at the same D, v):
#   learning (250 iterations, as before) + a SHORT production (3e10 moves) per case,
#   to measure the round-trip rate at each D and get first data.
#   One extra case tests the Euler time step (dt = 0.005 vs 0.01) at D = 0.025.
#
# Run this on the login node (it calls sbatch once per case; it is NOT itself an sbatch job):
#   cd /home/nst/amarin/Desktop/ABP_Rare_Events/ABPNoiseSweep
#   bash run/submit_low_noise_ladder.sh --dry-run    # check every case, submit nothing
#   bash run/submit_low_noise_ladder.sh              # submit
#
# Each case is one job on one 128-core node (run/submit_low_noise_single.sh), 7-day limit.
# Job ids and settings are appended to data/low_noise_ladder_jobs.csv.
#
# Stage 2 (later): production only, reusing the learned weights, with the length set from the
# measured round-trip rate, e.g.
#   ABP_D_VALUES=0.010 ABP_V=0.365 ABP_N_PROD_OBS_TOTAL=<moves> \
#     sbatch run/submit_low_noise_single.sh --production-only --muca-weights=<weights .jld2 from stage 1>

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

T=50.0
SHORT_PROD=30000000000     # 3e10 production moves (~3.7 h at D=0.025, dt=0.01)
FULL_PROD=100000000000     # 1e11, same as the running D=0.025 array

# Columns: D  v  dt  production_moves  purpose
CASES=(
    "0.0175 0.365 0.01  $SHORT_PROD ladder_v1.1"
    "0.0125 0.365 0.01  $SHORT_PROD ladder_v1.1"
    "0.010  0.365 0.01  $SHORT_PROD ladder_v1.1"
    "0.010  0.400 0.01  $SHORT_PROD ladder_v1.2"
    "0.025  0.365 0.005 $FULL_PROD  dt_test"
)

LEDGER="data/low_noise_ladder_jobs.csv"
[[ -f "$LEDGER" ]] || echo "submitted_at,job_id,D,v,T,dt,production_moves,purpose" > "$LEDGER"

for case in "${CASES[@]}"; do
    read -r D V DT NPROD PURPOSE <<< "$case"
    name="abp_D${D//./p}_v${V//./p}_dt${DT//./p}"
    echo "------------------------------------------------------------"
    echo "$PURPOSE: D=$D v=$V T=$T dt=$DT production moves=$NPROD"
    if [[ "$DRY_RUN" == true ]]; then
        ABP_D_VALUES="$D" ABP_V="$V" ABP_TRAJECTORY_T="$T" ABP_DT="$DT" ABP_N_PROD_OBS_TOTAL="$NPROD" \
            bash run/submit_low_noise_single.sh --dry-run
    else
        job_id=$(ABP_D_VALUES="$D" ABP_V="$V" ABP_TRAJECTORY_T="$T" ABP_DT="$DT" ABP_N_PROD_OBS_TOTAL="$NPROD" \
            sbatch --parsable --export=ALL --job-name="$name" run/submit_low_noise_single.sh)
        echo "submitted job $job_id"
        echo "$(date -Iseconds),$job_id,$D,$V,$T,$DT,$NPROD,$PURPOSE" >> "$LEDGER"
    fi
done
echo "------------------------------------------------------------"
[[ "$DRY_RUN" == true ]] && echo "Dry run only: nothing submitted." || echo "Ledger: $LEDGER"

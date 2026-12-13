#!/usr/bin/env bash
# Polished lambda = 2.5 set at D = 0.025, 0.015 and 0.01, at the Fokker-Planck speeds
# (v = ratio * 0.3325), with the slab (y, theta) and reactive-segment histograms
# (branch slab-reactive-histograms). Brute force, no mirror move.
#
# Diagnosis of the D = 0.01 sweep (jobs 3880890-898, 3e11 production, 250 iterations):
#   v/v_c 0.90-1.10: 19-22 round trips per chain, < 6% imbalance between the +y and -y
#                    channels, no chain locked to one side -> well sampled, not rerun.
#   v/v_c 1.20/1.35/1.50: 15 / 8 / 4 round trips per chain, imbalance 0.11 / 0.27 / 0.05,
#                    5% / 45% / 66% of chains with > 80% of the lateral weight on one side,
#                    final flatness 1.4-1.9 (round-trip convergence never reached).
# Hence: more MUCA iterations and more production at v/v_c >= 1.2, at every D.
#
#   D      v/v_c <= 1.10            v/v_c >= 1.20
#   0.025  1e11 moves, 250 iter     3e11 moves, 400 iter
#   0.015  3e11 moves, 250 iter     6e11 moves, 400 iter
#   0.01   (existing sweep)         8e11 moves, 500 iter   (2.7x production, 2x iterations)
#
# The 7-day limit. Job 3880898 (D = 0.01, v/v_c = 1.5): learning 250 iterations = 1.324e11 sweeps in
# 56151 s (4.2e-7 s/sweep; its final iteration had 1 round trip in total, so the weights were far
# from converged -> more iterations), production 3e11 moves in 132334 s (4.4e-7 s/move).
# Estimates: 500 iterations 31-39 h + 8e11 production 98 h = 129-137 h (5.4-5.7 days; 9e11 would be
# 141-149 h, too close to 168 h). D = 0.015 high v: 400 iterations 25-33 h + 6e11 74 h = 4.1-4.5 days.
#
# Run on the login node:
#   cd /home/nst/amarin/Desktop/ABP_Rare_Events/ABPNoiseSweep
#   git fetch && git checkout slab-reactive-histograms && git pull
#   bash run/submit_polished_sweep.sh --dry-run
#   bash run/submit_polished_sweep.sh                # everything (21 jobs)
#   bash run/submit_polished_sweep.sh --only=0.01    # one noise level only

set -euo pipefail
PROJECT_DIR="${ABP_PROJECT_DIR:-/home/nst/amarin/Desktop/ABP_Rare_Events/ABPNoiseSweep}"
cd "$PROJECT_DIR"
mkdir -p errors data

DRY_RUN=false
ONLY=""
for argument in "$@"; do
    case "$argument" in
        --dry-run) DRY_RUN=true ;;
        --only=*) ONLY="${argument#*=}" ;;
        *) echo "ERROR: unsupported argument: $argument" >&2; exit 1 ;;
    esac
done

T=50.0
DT=0.01
PATH_FILTER=-1.5           # whole well in the path histograms (as in the D = 0.01 sweep)

# Columns: D  v  v/v_c label  production moves  MUCA iterations
CASES=(
    "0.025 0.2993 0.90 100000000000 250"
    "0.025 0.3159 0.95 100000000000 250"
    "0.025 0.3225 0.97 100000000000 250"
    "0.025 0.3325 1.00 100000000000 250"
    "0.025 0.3491 1.05 100000000000 250"
    "0.025 0.3658 1.10 100000000000 250"
    "0.025 0.3990 1.20 300000000000 400"
    "0.025 0.4489 1.35 300000000000 400"
    "0.025 0.4988 1.50 300000000000 400"
    "0.015 0.2993 0.90 300000000000 250"
    "0.015 0.3159 0.95 300000000000 250"
    "0.015 0.3225 0.97 300000000000 250"
    "0.015 0.3325 1.00 300000000000 250"
    "0.015 0.3491 1.05 300000000000 250"
    "0.015 0.3658 1.10 300000000000 250"
    "0.015 0.3990 1.20 600000000000 400"
    "0.015 0.4489 1.35 600000000000 400"
    "0.015 0.4988 1.50 600000000000 400"
    "0.010 0.3990 1.20 800000000000 500"
    "0.010 0.4489 1.35 800000000000 500"
    "0.010 0.4988 1.50 800000000000 500"
)

LEDGER="data/polished_sweep_jobs.csv"
[[ -f "$LEDGER" ]] || echo "submitted_at,job_id,D,v,v_over_vc_label,T,dt,production_moves,muca_iterations,git_commit" > "$LEDGER"
COMMIT=$(git rev-parse --short HEAD)

n=0
for case in "${CASES[@]}"; do
    read -r D V LABEL NPROD NITER <<< "$case"
    if [[ -n "$ONLY" ]] && ! awk -v a="$D" -v b="$ONLY" 'BEGIN{exit !(a+0 == b+0)}'; then
        continue
    fi
    n=$((n + 1))
    name="abp_D${D//./p}_v${V//./p}"
    echo "------------------------------------------------------------"
    echo "D=$D v=$V (v/vc ~ $LABEL) T=$T dt=$DT production=$NPROD iterations=$NITER path filter x>$PATH_FILTER commit=$COMMIT"
    envs=(ABP_D_VALUES="$D" ABP_V="$V" ABP_TRAJECTORY_T="$T" ABP_DT="$DT" ABP_N_PROD_OBS_TOTAL="$NPROD"
          ABP_N_ITER="$NITER" ABP_PATH_FILTER_X_MIN="$PATH_FILTER")
    if [[ "$DRY_RUN" == true ]]; then
        env "${envs[@]}" bash run/submit_low_noise_single.sh --dry-run
    else
        job_id=$(env "${envs[@]}" sbatch --parsable --export=ALL --job-name="$name" run/submit_low_noise_single.sh)
        echo "submitted job $job_id"
        echo "$(date -Iseconds),$job_id,$D,$V,$LABEL,$T,$DT,$NPROD,$NITER,$COMMIT" >> "$LEDGER"
    fi
done
echo "------------------------------------------------------------"
echo "$n case(s)."
[[ "$DRY_RUN" == true ]] && echo "Dry run only: nothing submitted." || echo "Ledger: $LEDGER"

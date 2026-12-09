#!/usr/bin/env bash
#SBATCH --job-name=lambda8_dt_test
#SBATCH --partition=nariman
#SBATCH --time=7-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=96G
#SBATCH --error=/home/nst/amarin/Desktop/ABP_Rare_Events/ABPNoiseSweep/errors/abp_lambda8_dt_test_%j.err
#SBATCH --output=/home/nst/amarin/Desktop/ABP_Rare_Events/ABPNoiseSweep/errors/abp_lambda8_dt_test_%j.out

set -euo pipefail
export LC_NUMERIC=C
PROJECT_DIR="${ABP_PROJECT_DIR:-/home/nst/amarin/Desktop/ABP_Rare_Events/ABPNoiseSweep}"
cd "$PROJECT_DIR"

# Time-step test of the lambda = 8 array (job 3462142), task v = 0.365.
# Every setting below is copied from that run's stored metadata; only dt differs
# (0.01 -> 0.005, so 10000 Euler steps for T = 50).  Purpose: MUCA's slab lateral
# weight lags the converged Fokker-Planck result by ~0.025 in v at lambda = 8.
# A dt = 0.01 control with this same code: ABP_DT=0.01 sbatch run/submit_lambda8_dt_test.sh
#   mkdir -p errors
#   sbatch run/submit_lambda8_dt_test.sh
: "${ABP_D_VALUES:=0.025}"
: "${ABP_V:=0.365}"
: "${ABP_TRAJECTORY_T:=50.0}"

ABP_POTENTIAL_LAMBDA=8.0
: "${ABP_DT:=0.005}"
ABP_INTEGRATOR=euler
ABP_NOISE_PROPOSAL=random_walk
ABP_MOVE_WEIGHTS=0.0,0.05,0.55,0.40
ABP_SCALE_N_ITER_WITH_D=false
ABP_SAVE_MOVIE_PATHS=false
ABP_SAVE_MUCA_MOVIE_PATHS=false
DRY_RUN=false
PRODUCTION_ONLY_REQUESTED=false
for argument in "$@"; do
    case "$argument" in
        --dry-run) DRY_RUN=true ;;
        --seed=*) ABP_SEED="${argument#*=}" ;;
        --integrator=euler) : ;;
        --muca-weights=*)
            ABP_MUCA_WEIGHTS_FILE="${argument#*=}"
            [[ -n "$ABP_MUCA_WEIGHTS_FILE" ]] || { echo "ERROR: --muca-weights needs a file path." >&2; exit 1; } ;;
        --production-only) PRODUCTION_ONLY_REQUESTED=true ;;
        --no-muca-checkpoint) ABP_SAVE_MUCA_CHECKPOINT=false ;;
        --legacy-potential-lambda=*|--legacy-integrator=*) : ;;
        *) echo "ERROR: unsupported argument: $argument (this test uses lambda=8 and Euler)." >&2; exit 1 ;;
    esac
done

# Reject vectors and malformed values before constructing output paths.
NUMBER_PATTERN='^([0-9]+([.][0-9]*)?|[.][0-9]+)([eE][+-]?[0-9]+)?$'
for name in ABP_D_VALUES ABP_V ABP_TRAJECTORY_T; do
    [[ "${!name}" =~ $NUMBER_PATTERN ]] || { echo "ERROR: $name must contain exactly one nonnegative number." >&2; exit 1; }
    selected_number="${!name}"
    if [[ "$name" != ABP_V && ! "${selected_number%%[eE]*}" =~ [1-9] ]]; then
        echo "ERROR: $name must be strictly positive." >&2; exit 1
    fi
done
if [[ -n "${ABP_MUCA_WEIGHTS_ROOT:-}" && -z "${ABP_MUCA_WEIGHTS_FILE:-}" ]]; then
    echo "ERROR: select a matching D/T/v weights file with --muca-weights; automatic directory lookup is not used here." >&2
    exit 1
fi
if [[ -n "${ABP_MUCA_WEIGHTS_FILE:-}" ]]; then
    [[ -f "$ABP_MUCA_WEIGHTS_FILE" ]] || { echo "ERROR: weights source not found: $ABP_MUCA_WEIGHTS_FILE" >&2; exit 1; }
    : "${ABP_SEED:=43}"
    export ABP_MUCA_WEIGHTS_FILE
elif [[ "$PRODUCTION_ONLY_REQUESTED" == true ]]; then
    echo "ERROR: --production-only needs an exact D/T/v/model weights file." >&2; exit 1
else
    : "${ABP_SEED:=42}"
fi
: "${ABP_SAVE_MUCA_CHECKPOINT:=true}"

printf -v D_TAG '%.12g' "$ABP_D_VALUES"
printf -v T_TAG '%.12g' "$ABP_TRAJECTORY_T"
printf -v V_TAG '%.12g' "$ABP_V"
CASE_TAG="lambda8_D${D_TAG//./p}_T${T_TAG//./p}_v${V_TAG//./p}"
printf -v DT_TAG '%.12g' "$ABP_DT"
CASE_TAG="${CASE_TAG}_dt${DT_TAG//./p}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    echo "ERROR: this is a single-case submission; omit sbatch --array." >&2; exit 1
fi
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    JOB_TAG="$SLURM_JOB_ID"
elif [[ "$DRY_RUN" == true ]]; then
    JOB_TAG=preflight
else
    echo "ERROR: submit with sbatch, or use --dry-run for a configuration check." >&2; exit 1
fi
ABP_OUTPUT_DIR="$PROJECT_DIR/data/abp_lambda8_dt_test_${CASE_TAG}_job_${JOB_TAG}"
mkdir -p "$ABP_OUTPUT_DIR" "$PROJECT_DIR/errors"

: "${JULIA_CMD:=/home/nst/amarin/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia}"
JULIA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-128}"
command -v "$JULIA_CMD" >/dev/null 2>&1 || { echo "ERROR: Julia executable not found: $JULIA_CMD" >&2; exit 1; }
RUNNER=scripts/run_D_T_speed_landscape.jl
if [[ ! -f "$RUNNER" ]] || ! grep -q 'abp_runtime_options' "$RUNNER"; then
    echo "ERROR: deploy scripts/run_D_T_speed_landscape.jl and the updated src/ before submitting." >&2; exit 1
fi

# Same budget as the lambda = 8 array (metadata: 250 x 8e8 MUCA, 1e11 production, 128 chains).
# That run took 16.6 h MUCA + 12.7 h production at dt = 0.01; expect roughly twice at dt = 0.005.
: "${ABP_N_ITER:=250}"
: "${ABP_N_ITER_STEPS_PER_ITER:=800000000}"
: "${ABP_N_THERM_MUCA:=1000000}"
: "${ABP_BLOCK_DXI:=0.05}"
: "${ABP_LOCAL_DXI:=0.8}"
: "${ABP_N_PROD_OBS_TOTAL:=100000000000}"
: "${ABP_N_PROD_CHAINS:=$JULIA_NUM_THREADS}"
: "${ABP_N_THERM_PROD:=1000000}"
: "${ABP_PROD_STRIDE:=10000}"
: "${ABP_ROUNDTRIP_STRIDE:=10000}"
: "${ABP_PATH_OBSERVATION_STRIDE:=1000}"
: "${ABP_PATH_TIME_STRIDE:=1}"
: "${ABP_ACTIVE_WORK_OBSERVATION_STRIDE:=10000}"
: "${ABP_PATH_FILTER_X_MIN:=-1}"
: "${ABP_N_PATH_THETA_BINS:=180}"
: "${ABP_ROUNDTRIP_AVG_TARGET_FRACTION:=${ABP_ROUNDTRIP_TOTAL_TARGET_FRACTION:-0.5}}"
: "${ABP_ROUNDTRIP_CONVERGENCE_HITS:=5}"
: "${ABP_ROUNDTRIP_TARGET:=50}"
: "${ABP_SAVE_CSV:=true}"
: "${ABP_SAVED_PATH_TIME_THIN:=1}"
: "${ABP_MAX_SAVED_PATHS_PER_WINDOW:=120}"
if (( ABP_N_PROD_CHAINS < 1 || ABP_N_PROD_CHAINS > JULIA_NUM_THREADS )); then
    echo "ERROR: production chains must be between 1 and allocated Julia threads." >&2; exit 1
fi
if (( ABP_PATH_OBSERVATION_STRIDE < 1 || ABP_ACTIVE_WORK_OBSERVATION_STRIDE < 1 )) || \
   (( ABP_ACTIVE_WORK_OBSERVATION_STRIDE % ABP_PATH_OBSERVATION_STRIDE != 0 )); then
    echo "ERROR: active-work stride must be a positive multiple of the positive path stride." >&2; exit 1
fi

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JULIA_NUM_THREADS ABP_D_VALUES ABP_V ABP_TRAJECTORY_T ABP_POTENTIAL_LAMBDA ABP_DT
export ABP_INTEGRATOR ABP_NOISE_PROPOSAL ABP_MOVE_WEIGHTS ABP_SCALE_N_ITER_WITH_D
export ABP_SAVE_MOVIE_PATHS ABP_SAVE_MUCA_MOVIE_PATHS ABP_SEED ABP_SAVE_MUCA_CHECKPOINT ABP_OUTPUT_DIR
export ABP_N_ITER ABP_N_ITER_STEPS_PER_ITER ABP_N_THERM_MUCA ABP_BLOCK_DXI ABP_LOCAL_DXI
export ABP_N_PROD_OBS_TOTAL ABP_N_PROD_CHAINS ABP_N_THERM_PROD ABP_PROD_STRIDE ABP_ROUNDTRIP_STRIDE
export ABP_PATH_OBSERVATION_STRIDE ABP_PATH_TIME_STRIDE ABP_ACTIVE_WORK_OBSERVATION_STRIDE
export ABP_PATH_FILTER_X_MIN ABP_N_PATH_THETA_BINS ABP_SAVED_PATH_TIME_THIN ABP_MAX_SAVED_PATHS_PER_WINDOW
export ABP_ROUNDTRIP_AVG_TARGET_FRACTION ABP_ROUNDTRIP_CONVERGENCE_HITS ABP_ROUNDTRIP_TARGET ABP_SAVE_CSV
echo "lambda=8 dt test: D=Dt=Dr=$ABP_D_VALUES | v=$ABP_V | T=$ABP_TRAJECTORY_T | dt=$ABP_DT | lambda=$ABP_POTENTIAL_LAMBDA"
echo "MUCA iterations=$ABP_N_ITER | final iteration moves=$ABP_N_ITER_STEPS_PER_ITER | production moves=$ABP_N_PROD_OBS_TOTAL"
echo "Output: $ABP_OUTPUT_DIR"
"$JULIA_CMD" --startup-file=no --project=. --threads="$JULIA_NUM_THREADS" "$RUNNER" "$@"
if [[ "$DRY_RUN" == true ]]; then
    echo "Dry run completed; no simulation or result collection."
else
    echo "Completed $CASE_TAG"
    echo "Notebook RUN_ROOTS: [Path(\"$ABP_OUTPUT_DIR\")]"
fi

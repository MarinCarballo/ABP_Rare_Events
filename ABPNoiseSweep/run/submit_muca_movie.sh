#!/usr/bin/env bash
#SBATCH --job-name=abp_muca_movie
#SBATCH --partition=nariman
#SBATCH --exclude=nariman[09-12]
#SBATCH --time=7-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --output=abp_muca_movie_%j.out
#SBATCH --error=abp_muca_movie_%j.err

set -euo pipefail
cd "${ABP_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"

: "${JULIA_CMD:=/home/nst/amarin/.julia/juliaup/julia-1.12.6+0.x64.linux.gnu/bin/julia}"
: "${PYTHON_CMD:=python3}"
: "${FFMPEG_CMD:=ffmpeg}"
: "${ABP_MOVIE_FPS:=20}"
export ABP_OUTPUT_DIR="${ABP_MOVIE_OUTPUT_DIR:-$PWD/data/movie_runs/muca_movie_${SLURM_JOB_ID:-local_$$}}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

julia_args=(--startup-file=no --project=. "--threads=${SLURM_CPUS_PER_TASK:-1}" scripts/capture_muca_movie.jl)
if [[ "${1:-}" == --dry-run ]]; then
    exec "$JULIA_CMD" "${julia_args[@]}" "$@"
fi
if (( $# != 0 )); then
    echo "Usage: sbatch run/submit_muca_movie.sh [--dry-run]" >&2
    exit 1
fi

renderer=("$PYTHON_CMD" scripts/render_muca_movie.py --fps "$ABP_MOVIE_FPS" --ffmpeg "$FFMPEG_CMD")
"${renderer[@]}" --check
"$JULIA_CMD" "${julia_args[@]}"
"${renderer[@]}" "$ABP_OUTPUT_DIR/muca_movie_snapshots.jld2" "$ABP_OUTPUT_DIR/muca_evolution.mp4"

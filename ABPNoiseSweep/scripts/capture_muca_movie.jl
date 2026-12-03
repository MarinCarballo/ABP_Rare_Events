#!/usr/bin/env julia

using ABPNoiseSweep
using JLD2: jldopen

# Capture from the existing MUCA loop, without starting a production run.
all(==("--dry-run"), ARGS) || error("The only supported argument is --dry-run.")

cfg = ABPNoiseSweepConfig(
    D_values=[0.001], v=0.390, trajectory_T=50.0,
    dbias=0.05, n_iter=150, n_iter_steps_per_iter=100_000_000,
    n_therm_muca=100_000, scale_n_iter_with_D=false,
    movie_chain_id=1, muca_movie_stride=1, muca_movie_max_trajectories=6000,
    movie_path_time_thin=5, save_csv=false,
    output_dir="data/movie_runs/muca_movie_local",
)
ABPNoiseSweep.abp_apply_env_overrides!(cfg)
cfg.save_muca_movie_paths = true
# Capture both basins and the routes between them, regardless of other jobs' filters.
cfg.movie_endpoint_x_min = -Inf
cfg.movie_endpoint_x_max = Inf
abp_validate_config!(cfg)
length(cfg.D_values) == 1 || error("Set ABP_D_VALUES to one D value.")
D = only(cfg.D_values)
isfinite(D) && D > 0 || error("D must be finite and positive.")
isfinite(cfg.v) && cfg.v >= 0 || error("v must be finite and nonnegative.")
isfinite(cfg.trajectory_T) && isfinite(cfg.dt) || error("T and dt must be finite.")
cfg.muca_movie_max_trajectories >= 2 || error("Set the movie trajectory limit to at least two.")
cfg.movie_chain_id <= Threads.nthreads() || error("Movie chain exceeds the allocated Julia threads.")

println("MUCA movie: D=Dt=Dr=$D | v=$(cfg.v) | T=$(cfg.trajectory_T) | dt=$(cfg.dt)")
println("Potential lambda=$(cfg.potential_lambda) | integrator=$(cfg.integrator) | Julia threads=$(Threads.nthreads())")
println("MUCA iteration cap=$(abp_n_iter_for_D(cfg, D)) | final sampling moves=$(cfg.n_iter_steps_per_iter) across all chains")
println("Movie chain=$(cfg.movie_chain_id) | maximum frames=$(cfg.muca_movie_max_trajectories) | path time thinning=$(cfg.movie_path_time_thin)")
println("Output: $(cfg.output_dir)")
if "--dry-run" in ARGS
    println("Dry run complete. No simulation started.")
    exit(0)
end

mkpath(cfg.output_dir)
output = joinpath(cfg.output_dir, "muca_movie_snapshots.jld2")
isfile(output) && error("Movie snapshots already exist at $output. Render them or choose a new output directory.")
muca = ABPNoiseSweep.abp_run_muca_one_case(cfg, D)
group = "muca_movie_trajectories"
temp, handle = mktemp(cfg.output_dir)
close(handle)
try
    jldopen(temp, "w") do file
        file["metadata/D"] = D
        file["metadata/v"] = cfg.v
        file["metadata/trajectory_T"] = cfg.trajectory_T
        file["metadata/dt"] = cfg.dt
        file["metadata/potential_lambda"] = cfg.potential_lambda
        file["metadata/potential_k"] = 0.3
        file["metadata/potential_active"] = cfg.potential_active
        file["metadata/integrator"] = string(cfg.integrator)
        file["metadata/seed"] = cfg.seed
        file["metadata/movie_path_time_thin"] = cfg.movie_path_time_thin
        file["metadata/muca_movie_effective_stride"] = muca.movie_effective_stride
        ABPNoiseSweep.abp_write_movie_group!(file, group, muca.movie_paths)
    end
    mv(temp, output)
finally
    rm(temp; force=true)
end
println("Saved $(length(muca.movie_paths)) MUCA states to $output")

# Optional export for movies.ipynb. The headless renderer reads the JLD2 directly.
if cfg.save_csv
    jldopen(output, "r") do file
        for path in ABPNoiseSweep.abp_export_movie_csvs(file, cfg.output_dir, group, "muca_movie", "muca")
            println("Saved $path")
        end
    end
end

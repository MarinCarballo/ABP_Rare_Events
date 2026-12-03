#!/usr/bin/env julia

# One selected (D, T, v, lambda) case. Each case learns MUCA weights, publishes
# a small checkpoint, then starts production; matched weights can also be reused.
import Pkg
const PROJECT_ROOT = normpath(joinpath(@__DIR__, ".."))
if Base.active_project() != joinpath(PROJECT_ROOT, "Project.toml")
    Pkg.activate(PROJECT_ROOT)
end
using ABPNoiseSweep

haskey(ENV, "ABP_D_VALUES") || error("Set ABP_D_VALUES to exactly one selected D value.")
haskey(ENV, "ABP_V") || error("Set ABP_V to the selected propulsion speed.")
const HAS_RUNTIME_OPTIONS = isdefined(ABPNoiseSweep, :abp_runtime_options)
const RUN_OPTIONS = if HAS_RUNTIME_OPTIONS
    ABPNoiseSweep.abp_runtime_options(ARGS)
else
    requests_reuse = !isempty(strip(get(ENV, "ABP_MUCA_WEIGHTS_FILE", ""))) ||
        any(arg -> arg == "--production-only" || startswith(arg, "--muca-weights=") ||
            startswith(arg, "--legacy-potential-lambda=") || startswith(arg, "--legacy-integrator="), ARGS)
    requests_reuse && error("MUCA weight reuse requires the updated ABPNoiseSweep src/.")
    println("Using the installed package's MUCA and production driver.")
    (muca_weights_file=nothing,)
end
cfg = abp_config_from_args(ARGS)
if !HAS_RUNTIME_OPTIONS
    cfg.seed = parse(Int, get(ENV, "ABP_SEED", string(cfg.seed)))
    for arg in ARGS
        if startswith(arg, "--seed=")
            cfg.seed = parse(Int, split(arg, '='; limit=2)[2])
        end
    end
end
length(cfg.D_values) == 1 || error("This runner requires exactly one D value per array task.")
const D = only(cfg.D_values)
isfinite(D) && D > 0 || error("D must be finite and positive.")
isfinite(cfg.v) && cfg.v >= 0 || error("v must be finite and nonnegative.")
isfinite(cfg.trajectory_T) && cfg.trajectory_T > 0 || error("trajectory_T must be finite and positive.")
isfinite(cfg.dt) && cfg.dt > 0 || error("dt must be finite and positive.")

# Keep the same endpoint bias, starting point, potential, and histogram setup as
# the fixed-D speed study. D/T change the selected model, not its numerical rule.
cfg.bias_min = -1.8
cfg.bias_max = 1.5
cfg.dbias = 0.05
cfg.xT_min = -1.0
cfg.xT_max = 1.0
cfg.xT_extension_margin = 0.2
cfg.x0_vec = [-1.0, 0.0]
cfg.potential_active = true
cfg.scale_n_iter_with_D = false
cfg.D_scaling_reference = 0.025
cfg.production_parallel = true
cfg.save_plots = false
cfg.show_plots = false

# The screening profile is a budget cap, not a convergence claim. Explicit
# environment settings retain precedence; --smoke keeps its smaller CLI budget.
if !("--smoke" in ARGS)
    for (field, variable, value) in (
        (:n_iter, "ABP_N_ITER", 60),
        (:n_iter_steps_per_iter, "ABP_N_ITER_STEPS_PER_ITER", 200_000_000),
        (:n_therm_muca, "ABP_N_THERM_MUCA", 200_000),
        (:n_prod_obs_total, "ABP_N_PROD_OBS_TOTAL", 5_000_000_000),
        (:n_therm_prod, "ABP_N_THERM_PROD", 1_000_000),
        (:prod_stride, "ABP_PROD_STRIDE", 10_000),
        (:roundtrip_stride, "ABP_ROUNDTRIP_STRIDE", 10_000),
        (:path_observation_stride, "ABP_PATH_OBSERVATION_STRIDE", 1_000),
        (:path_time_stride, "ABP_PATH_TIME_STRIDE", 1),
        (:active_work_observation_stride, "ABP_ACTIVE_WORK_OBSERVATION_STRIDE", 10_000),
        (:saved_path_time_thin, "ABP_SAVED_PATH_TIME_THIN", 1),
        (:max_saved_paths_per_window, "ABP_MAX_SAVED_PATHS_PER_WINDOW", 120),
        (:roundtrip_convergence_hits, "ABP_ROUNDTRIP_CONVERGENCE_HITS", 5),
    )
        haskey(ENV, variable) || setproperty!(cfg, field, value)
    end
end

number_tag(value::Real) = replace(string(Float64(value)), "." => "p", "-" => "m")
if !haskey(ENV, "ABP_OUTPUT_DIR")
    cfg.output_dir = joinpath("data", "D_T_speed_landscape",
        "lambda_$(number_tag(cfg.potential_lambda))_D_$(number_tag(D))_T_$(number_tag(cfg.trajectory_T))_v_$(number_tag(cfg.v))")
end
1 <= cfg.n_prod_chains <= Threads.nthreads() || error("Production chains must not exceed allocated Julia threads.")
abp_validate_config!(cfg)
const N_TIME_STEPS = round(Int, cfg.trajectory_T / cfg.dt)
N_TIME_STEPS >= 1 && isapprox(N_TIME_STEPS * cfg.dt, cfg.trajectory_T; rtol=0, atol=1e-10) ||
    error("trajectory_T must be a positive integer multiple of dt for this study.")

sampling_moves = sum(max(1, round(Int,
    cfg.n_iter_steps_per_iter * iteration / (cfg.n_iter * Threads.nthreads()))) * Threads.nthreads()
    for iteration in 1:cfg.n_iter)
muca_thermal_moves = cfg.n_therm_muca * cfg.n_iter * Threads.nthreads()
production_chains = min(cfg.n_prod_chains, cfg.n_prod_obs_total)
production_thermal_moves = cfg.n_therm_prod * production_chains
println("============================================================")
println("D/T speed landscape; mode = ", RUN_OPTIONS.muca_weights_file === nothing ? "MUCA then production" : "production only")
println("D = Dt = Dr = ", D, " | T = ", cfg.trajectory_T, " | v = ", cfg.v)
println("Potential lambda = ", cfg.potential_lambda, " | k = 0.3")
println("dt = ", cfg.dt, " | integration steps = ", N_TIME_STEPS, " | stored grid points = ", N_TIME_STEPS + 1)
println("Integrator = ", cfg.integrator, " | noise proposal = ", cfg.noise_proposal, " | seed = ", cfg.seed)
println("Julia threads = ", Threads.nthreads(), " | production chains = ", production_chains)
println("D-dependent MUCA iteration scaling = ", cfg.scale_n_iter_with_D)
if RUN_OPTIONS.muca_weights_file === nothing
    println("Maximum MUCA sampling moves = ", sampling_moves)
    println("Maximum MUCA thermalization moves = ", muca_thermal_moves)
    println("Maximum MUCA moves including thermalization = ", sampling_moves + muca_thermal_moves)
else
    println("Frozen weights source = ", RUN_OPTIONS.muca_weights_file)
    println("MUCA budget values are unused; production restarts with configured fresh-chain warmup.")
end
println("Production moves = ", cfg.n_prod_obs_total, " | production thermalization moves = ", production_thermal_moves)
println("A longer T increases physical integration work per proposed path; this is not a measured runtime prediction.")
println("Output = ", cfg.output_dir)
println("============================================================")

if "--dry-run" in ARGS
    ABPNoiseSweep.abp_print_config(cfg)
    if RUN_OPTIONS.muca_weights_file !== nothing
        abp_load_muca_weights(cfg, D, RUN_OPTIONS.muca_weights_file;
            legacy_potential_lambda=RUN_OPTIONS.legacy_potential_lambda,
            legacy_integrator=RUN_OPTIONS.legacy_integrator)
        println("Production-only weights validated for this exact D/T/v/model; no simulation started.")
    end
    println("Dry run requested; no simulation or checkpoint write was started.")
    exit(0)
end

result_files, data_files = if HAS_RUNTIME_OPTIONS
    run_abp_noise_sweep(cfg; RUN_OPTIONS...)
else
    run_abp_noise_sweep(cfg)
end
println("SUCCESS: D=", D, ", T=", cfg.trajectory_T, ", v=", cfg.v, ", lambda=", cfg.potential_lambda)
println("Main result: ", only(result_files), " | CSV files written: ", length(data_files))

# JLD2 and CSV outputs for downstream plotting.

function abp_write_movie_group!(file, group::AbstractString, paths)
    file["$group/n_saved"] = length(paths)
    for (j, path) in enumerate(paths)
        base = "$group/$j"
        for name in propertynames(path)
            file["$base/$name"] = getproperty(path, name)
        end
        # Numeric component vectors are directly readable by h5py, independent
        # of the JLD2 encoding used for the original Vector{SVector}.
        file["$base/x"] = getindex.(path.xs, 1)
        file["$base/y"] = getindex.(path.xs, 2)
    end
    return nothing
end

# The components share the existing trajectory weights and crossing-y bins.
# Retain the cross moment: the variance of Wx + Wy includes 2*Cov(Wx, Wy).
const ABP_WORK_COMPONENT_MOMENTS = (
    ("sum_Wx", :active_work_x_sum),
    ("sum_Wy", :active_work_y_sum),
    ("sum_Wx2", :active_work_x_sum2),
    ("sum_Wy2", :active_work_y_sum2),
    ("sum_WxWy", :active_work_xy_sum),
)

function abp_write_work_component_moments!(file, base::AbstractString, acc, weighting::Symbol)
    for (key, field) in ABP_WORK_COMPONENT_MOMENTS
        file["$base/$key"] = getproperty(acc, Symbol(field, :_, weighting))
    end
    return nothing
end

function abp_save_case_jld2(cfg::ABPNoiseSweepConfig, D::Real, muca, prod)
    abp_ensure_dir(cfg.output_dir)
    tag = abp_run_tag(D)
    file_path = joinpath(cfg.output_dir, "abp_endpoint_conditioned_$(tag).jld2")

    acc = prod.acc
    endpoint_window_specs = prod.endpoint_window_specs
    window_keys = prod.window_keys
    path_endpoint_specs = prod.path_endpoint_specs
    path_window_keys = prod.path_window_keys

    jldopen(file_path, "w") do file
        # Metadata
        file["metadata/D"] = Float64(D)
        file["metadata/Dt"] = Float64(D)
        file["metadata/Dr"] = Float64(D)
        file["metadata/v"] = cfg.v
        file["metadata/move_weights"] = cfg.move_weights
        file["metadata/move_weights_order"] = cfg.noise_proposal === :pcn ?
            ["reflection_update", "theta0_update", "block_pcn", "local_pcn"] :
            ["reflection_update", "theta0_update", "block_random_walk_mh", "local_random_walk_mh"]
        file["metadata/noise_proposal"] = cfg.noise_proposal === :pcn ?
            "pcn_gaussian_prior_preserving_mh" : "additive_gaussian_random_walk_mh"
        file["metadata/noise_proposal_selection"] = string(cfg.noise_proposal)
        file["metadata/block_pcn_beta"] = cfg.block_pcn_beta
        file["metadata/local_pcn_beta"] = cfg.local_pcn_beta
        file["metadata/trajectory_T"] = cfg.trajectory_T
        file["metadata/dt"] = cfg.dt
        file["metadata/integrator"] = string(cfg.integrator)
        file["metadata/x0"] = cfg.x0_vec
        file["metadata/potential_active"] = cfg.potential_active
        file["metadata/potential_lambda"] = cfg.potential_lambda
        file["metadata/potential_k"] = 0.3
        file["metadata/path_observation_stride"] = cfg.path_observation_stride
        file["metadata/path_time_stride"] = cfg.path_time_stride
        file["metadata/n_path_theta_bins"] = cfg.n_path_theta_bins
        file["metadata/path_theta_definition"] =
            "theta(t) modulo 2pi, in [0, 2pi)"
        file["metadata/path_theta_endpoint_condition"] = "x(T) > 0.5"
        file["metadata/active_work_observation_stride"] =
            cfg.active_work_observation_stride
        file["metadata/path_x_filter_min"] = prod.path_x_min
        file["metadata/saved_path_time_thin"] = cfg.saved_path_time_thin
        file["metadata/save_movie_paths"] = cfg.save_movie_paths
        file["metadata/movie_chain_id"] = cfg.movie_chain_id
        file["metadata/movie_stride"] = cfg.movie_stride
        file["metadata/movie_path_time_thin"] = cfg.movie_path_time_thin
        file["metadata/movie_max_trajectories"] = cfg.movie_max_trajectories
        file["metadata/movie_endpoint_x_min"] = cfg.movie_endpoint_x_min
        file["metadata/movie_endpoint_x_max"] = cfg.movie_endpoint_x_max
        file["metadata/save_muca_movie_paths"] = cfg.save_muca_movie_paths
        file["metadata/muca_movie_stride"] = cfg.muca_movie_stride
        file["metadata/muca_movie_max_trajectories"] = cfg.muca_movie_max_trajectories
        file["metadata/muca_movie_effective_stride"] = muca.movie_effective_stride
        selected_prod_chain = min(cfg.movie_chain_id, length(prod.n_steps_chain))
        file["metadata/movie_effective_stride"] = abp_movie_effective_stride(
            cfg.movie_stride, prod.n_steps_chain[selected_prod_chain], cfg.movie_max_trajectories,
        )
        file["metadata/movie_snapshot_selection"] =
            "deterministic cadence across planned sampling steps, final state retained; no random draws"
        file["metadata/movie_mcmc_step_definition"] =
            "per-chain attempted moves; MUCA includes thermalization, production starts after thermalization"
        file["metadata/muca_movie_reweighting_note"] =
            "adaptive MUCA snapshots are diagnostics only; unbias_weight_shifted is NaN"
        file["metadata/active_work_definition"] =
            "W_a = v * integral e(theta) circle dr, midpoint Stratonovich rule, mobility=1"
        file["metadata/active_work_component_definition"] =
            "Wx = v sum cos((theta[k]+theta[k+1])/2) delta_x; Wy = v sum sin((theta[k]+theta[k+1])/2) delta_y; unwrapped theta, all physical steps from 0 to T, mobility=1"
        file["metadata/active_work_component_moments"] =
            "sum_Wx, sum_Wy, sum_Wx2, sum_Wy2, sum_WxWy use the same mass and crossing-y bins as total work; second/cross moments describe path spread, chain statistics support mean uncertainties"
        file["metadata/active_work_time_interval"] =
            "complete trajectory, 0 to (length(xs)-1)*dt; first crossing only labels the route"
        file["metadata/active_work_normalization"] = "W_a / (v^2 * trajectory_T)"
        file["metadata/active_work_endpoint_condition"] = "x(T) > 0.5"
        file["metadata/active_work_route_coordinate"] =
            "m = y(tau_c) at the first left-to-right crossing of x=0"
        file["metadata/active_work_crossing_x"] = prod.active_work_crossing_x

        file["metadata/bias_observable"] = "endpoint_x"
        file["metadata/bias_min"] = cfg.bias_min
        file["metadata/bias_max"] = cfg.bias_max
        file["metadata/dbias"] = cfg.dbias
        file["metadata/xT_min"] = cfg.xT_min
        file["metadata/xT_max"] = cfg.xT_max
        file["metadata/xT_min_extend"] = muca.xT_min_extend
        file["metadata/xT_max_extend"] = muca.xT_max_extend
        file["metadata/tail_temperature"] = muca.tail_temperature
        file["metadata/tail_slope"] = -1 / muca.tail_temperature
        file["metadata/D_scaling_reference"] = muca.D_scaling_reference
        file["metadata/scale_n_iter_with_D"] = cfg.scale_n_iter_with_D
        file["metadata/n_iter_factor"] = muca.n_iter_factor
        file["metadata/n_iter_effective"] = muca.n_iter_effective
        file["metadata/block_dxi"] = muca.block_dxi
        file["metadata/local_dxi"] = muca.local_dxi

        file["metadata/n_iter"] = cfg.n_iter
        file["metadata/n_iter_steps_per_iter"] = cfg.n_iter_steps_per_iter
        file["metadata/n_therm_muca"] = cfg.n_therm_muca
        file["metadata/flatness_threshold"] = cfg.flatness_threshold
        file["metadata/roundtrip_target"] = cfg.roundtrip_target
        file["metadata/roundtrip_avg_target_fraction"] = cfg.roundtrip_avg_target_fraction
        file["metadata/roundtrip_convergence_hits"] = cfg.roundtrip_convergence_hits
        file["metadata/n_muca_chains"] = muca.n_chains
        file["metadata/n_muca_total_sweeps_approx"] = muca.n_muca_total
        file["metadata/t_muca_seconds"] = muca.t_muca

        file["metadata/n_prod_obs_total"] = cfg.n_prod_obs_total
        file["metadata/n_prod_chains"] = prod.n_prod_chains
        file["metadata/n_prod_steps_by_chain"] = prod.n_steps_chain
        file["metadata/n_therm_prod_per_chain"] = cfg.n_therm_prod
        file["metadata/t_prod_seconds"] = prod.t_prod
        file["metadata/prod_stride"] = cfg.prod_stride
        file["metadata/roundtrip_stride"] = cfg.roundtrip_stride

        # MUCA data
        file["muca/bins_bias"] = muca.edges_bias
        file["muca/centers_bias"] = muca.centers_bias
        file["muca/iter_hist_values"] = hcat(muca.iter_hist_values...)
        file["muca/iter_logw_values"] = hcat(muca.iter_logw_values...)
        file["muca/last_hist_values"] = muca.iter_hist_values[end]
        file["muca/last_logw_values"] = muca.iter_logw_values[end]
        file["muca/iter_accept"] = muca.iter_accept
        file["muca/iter_flatness_maxmean"] = muca.iter_flatness_maxmean
        file["muca/iter_flatness_meanmin"] = muca.iter_flatness_meanmin
        file["muca/iter_roundtrips"] = muca.iter_roundtrips
        file["muca/iter_sampling_steps"] = muca.iter_sampling_steps
        file["muca/iter_total_mcmc_steps"] = muca.iter_total_mcmc_steps
        file["muca/iter_roundtrips_per_sampling_step"] = muca.iter_roundtrips_per_sampling_step
        file["muca/iter_steps_per_target_roundtrips"] = muca.iter_steps_per_target_roundtrips
        file["muca/iter_avg_roundtrips_per_chain"] = muca.iter_avg_roundtrips_per_chain
        file["muca/roundtrip_target"] = cfg.roundtrip_target
        file["muca/roundtrip_steps_estimate"] = muca.roundtrip_steps_summary.steps_estimate
        file["muca/roundtrip_steps_converged"] = muca.roundtrip_steps_summary.converged
        file["muca/roundtrip_steps_rel_half_range"] = muca.roundtrip_steps_summary.rel_half_range
        file["muca/roundtrip_steps_window_n"] = muca.roundtrip_steps_summary.window_n
        file["muca/roundtrip_steps_note"] = muca.roundtrip_steps_summary.note
        file["muca/roundtrip_stop_stop_iteration"] = muca.roundtrip_stop_summary.stop_iteration
        file["muca/roundtrip_stop_stopped_early"] = muca.roundtrip_stop_summary.stopped_early
        file["muca/roundtrip_stop_consecutive_hits"] = muca.roundtrip_stop_summary.consecutive_hits
        file["muca/roundtrip_stop_target_avg_roundtrips_per_chain"] = muca.roundtrip_stop_summary.target_avg_roundtrips_per_chain
        file["muca/roundtrip_stop_note"] = muca.roundtrip_stop_summary.note
        file["muca/logw_shift"] = prod.logw_shift

        # Histogram edges
        file["histograms/bins_x_T"] = prod.edges_x_T
        file["histograms/bins_y_T"] = prod.edges_y_T
        file["histograms/bins_y_mean"] = prod.edges_y_mean
        file["histograms/bins_y_int"] = prod.edges_y_int
        file["histograms/bins_path_x"] = prod.edges_path_x
        file["histograms/bins_path_y"] = prod.edges_path_y
        file["histograms/bins_path_theta"] = prod.edges_path_theta
        file["histograms/bins_active_work_crossing_y"] = prod.edges_y_T

        # Endpoint-x histograms
        file["histograms/biased/x_T"] = acc.counts_x_T_biased
        file["histograms/unbiased/x_T"] = acc.counts_x_T_unbiased

        # Whole-trajectory occupation histograms for all requested endpoint windows.
        file["path_endpoint_conditions/order"] = path_window_keys
        for (iw, spec) in enumerate(path_endpoint_specs)
            key = string(spec.key)
            base = "path_endpoint_conditions/$key"
            file["$base/label"] = spec.label
            file["$base/x_min"] = spec.lo
            file["$base/x_max"] = spec.hi
            file["$base/lower_strict"] = spec.lower_strict
            file["$base/path_x_min"] = prod.path_x_min

            file["$base/biased/path_y"] = acc.counts_path_y_biased[iw]
            file["$base/unbiased/path_y"] = acc.counts_path_y_unbiased[iw]
            file["$base/biased/path_x_y"] = acc.counts_path_xy_biased[iw]
            file["$base/unbiased/path_x_y"] = acc.counts_path_xy_unbiased[iw]

            if iw == prod.path_theta_window
                file["$base/biased/path_x_theta"] = acc.counts_path_xtheta_biased
                file["$base/unbiased/path_x_theta"] = acc.counts_path_xtheta_unbiased
                file["$base/diagnostics/out_path_x_theta_biased"] =
                    acc.n_path_xtheta_out_biased[1]
                file["$base/diagnostics/out_path_x_theta_unbiased"] =
                    acc.n_path_xtheta_out_unbiased[1]
                # Height-resolved orientation in x slabs: P(y, theta | slab, window).
                slab_specs = hasproperty(prod, :path_slab_specs) ? prod.path_slab_specs : ()
                if !isempty(slab_specs)
                    file["$base/slabs/order"] = [string(sp.key) for sp in slab_specs]
                    for (is, sp) in enumerate(slab_specs)
                        sbase = "$base/slabs/$(sp.key)"
                        file["$sbase/label"] = sp.label
                        file["$sbase/x_lo"] = sp.lo
                        file["$sbase/x_hi"] = sp.hi
                        file["$sbase/biased/path_y_theta"] = acc.counts_path_ytheta_biased[is]
                        file["$sbase/unbiased/path_y_theta"] = acc.counts_path_ytheta_unbiased[is]
                        file["$sbase/diagnostics/out_path_y_theta_biased"] =
                            acc.n_path_ytheta_out_biased[is]
                        file["$sbase/diagnostics/out_path_y_theta_unbiased"] =
                            acc.n_path_ytheta_out_unbiased[is]
                    end
                end
                # Reactive segment (last exit from A -> first entry x >= x_B).
                if hasproperty(prod, :reactive_spec)
                    rs = prod.reactive_spec
                    rbase = "$base/reactive"
                    file["$rbase/label"] = rs.label
                    file["$rbase/A_x_center"] = rs.xA_c
                    file["$rbase/A_y_center"] = rs.yA_c
                    file["$rbase/A_x_semiaxis"] = rs.ax
                    file["$rbase/A_y_semiaxis"] = rs.ay
                    file["$rbase/B_x_min"] = rs.xB
                    file["$rbase/biased/path_x_y"] = acc.counts_reactive_xy_biased
                    file["$rbase/unbiased/path_x_y"] = acc.counts_reactive_xy_unbiased
                    file["$rbase/biased/path_x_theta"] = acc.counts_reactive_xtheta_biased
                    file["$rbase/unbiased/path_x_theta"] = acc.counts_reactive_xtheta_unbiased
                    for (is, sp) in enumerate(slab_specs)
                        file["$rbase/slabs/$(sp.key)/biased/path_y_theta"] = acc.counts_reactive_ytheta_biased[is]
                        file["$rbase/slabs/$(sp.key)/unbiased/path_y_theta"] = acc.counts_reactive_ytheta_unbiased[is]
                    end
                    file["$rbase/diagnostics/n_segments_biased"] = acc.n_reactive_traj_biased[1]
                    file["$rbase/diagnostics/sum_w_segments"] = acc.sum_w_reactive_traj[1]
                    file["$rbase/diagnostics/duration_sum_biased"] = acc.reactive_time_sum_biased[1]
                    file["$rbase/diagnostics/duration_sum_unbiased"] = acc.reactive_time_sum_unbiased[1]
                    file["$rbase/diagnostics/n_no_B"] = acc.n_reactive_no_B[1]
                    file["$rbase/diagnostics/n_no_A"] = acc.n_reactive_no_A[1]
                    file["$rbase/diagnostics/out_path_x_y_biased"] = acc.n_reactive_xy_out_biased[1]
                    file["$rbase/diagnostics/out_path_x_y_unbiased"] = acc.n_reactive_xy_out_unbiased[1]
                end
            end

            file["$base/diagnostics/n_biased"] = acc.n_path_traj_biased[iw]
            file["$base/diagnostics/n_unbiased"] = acc.n_path_traj_unbiased[iw]
            file["$base/diagnostics/out_path_y_biased"] = acc.n_path_y_out_biased[iw]
            file["$base/diagnostics/out_path_y_unbiased"] = acc.n_path_y_out_unbiased[iw]
            file["$base/diagnostics/out_path_x_y_biased"] = acc.n_path_xy_out_biased[iw]
            file["$base/diagnostics/out_path_x_y_unbiased"] = acc.n_path_xy_out_unbiased[iw]
        end

        # Backward-compatible alias for the old x(T)>0.5 group.
        i_gt05 = findfirst(==("x_gt_0p5"), path_window_keys)
        if i_gt05 !== nothing
            file["endpoint_positive_condition/condition"] =
                "x(T) > 0.5, with path points filtered to x(t) > $(prod.path_x_min)"
            file["endpoint_positive_condition/biased/path_y"] = acc.counts_path_y_biased[i_gt05]
            file["endpoint_positive_condition/unbiased/path_y"] = acc.counts_path_y_unbiased[i_gt05]
            file["endpoint_positive_condition/biased/path_x_y"] = acc.counts_path_xy_biased[i_gt05]
            file["endpoint_positive_condition/unbiased/path_x_y"] = acc.counts_path_xy_unbiased[i_gt05]
            file["endpoint_positive_condition/biased/path_x_theta"] = acc.counts_path_xtheta_biased
            file["endpoint_positive_condition/unbiased/path_x_theta"] = acc.counts_path_xtheta_unbiased
            file["endpoint_positive_condition/diagnostics/n_biased"] = acc.n_path_traj_biased[i_gt05]
            file["endpoint_positive_condition/diagnostics/n_unbiased"] = acc.n_path_traj_unbiased[i_gt05]
            file["endpoint_positive_condition/diagnostics/out_path_y_biased"] = acc.n_path_y_out_biased[i_gt05]
            file["endpoint_positive_condition/diagnostics/out_path_y_unbiased"] = acc.n_path_y_out_unbiased[i_gt05]
            file["endpoint_positive_condition/diagnostics/out_path_x_y_biased"] = acc.n_path_xy_out_biased[i_gt05]
            file["endpoint_positive_condition/diagnostics/out_path_x_y_unbiased"] = acc.n_path_xy_out_unbiased[i_gt05]
            file["endpoint_positive_condition/diagnostics/out_path_x_theta_biased"] = acc.n_path_xtheta_out_biased[1]
            file["endpoint_positive_condition/diagnostics/out_path_x_theta_unbiased"] = acc.n_path_xtheta_out_unbiased[1]
        end

        # Active work versus the first left-to-right crossing ordinate.  Route
        # cuts are deliberately not fixed here; notebooks can sum arbitrary
        # crossing-y bins into flat, upper-SB, lower-SB, or combined-SB routes.
        file["active_work/endpoint_condition"] = "x(T) > 0.5"
        file["active_work/crossing_x"] = prod.active_work_crossing_x
        file["active_work/crossing_y_bins"] = prod.edges_y_T
        file["active_work/biased/mass"] = acc.active_work_mass_biased
        file["active_work/biased/sum_W"] = acc.active_work_sum_biased
        file["active_work/biased/sum_W2"] = acc.active_work_sum2_biased
        abp_write_work_component_moments!(file, "active_work/biased", acc, :biased)
        file["active_work/biased/sum_crossing_time"] = acc.crossing_time_sum_biased
        file["active_work/unbiased/mass"] = acc.active_work_mass_unbiased
        file["active_work/unbiased/mass2"] = acc.active_work_mass2_unbiased
        file["active_work/unbiased/sum_W"] = acc.active_work_sum_unbiased
        file["active_work/unbiased/sum_W2"] = acc.active_work_sum2_unbiased
        abp_write_work_component_moments!(file, "active_work/unbiased", acc, :unbiased)
        file["active_work/unbiased/sum_crossing_time"] = acc.crossing_time_sum_unbiased
        file["active_work/diagnostics/n_sampled"] = acc.n_active_work_observations[1]
        file["active_work/diagnostics/n_no_crossing"] = acc.n_active_work_no_crossing[1]
        file["active_work/diagnostics/n_crossing_y_out"] = acc.n_active_work_crossing_y_out[1]

        # Chain-resolved sufficient statistics.  These are the independent
        # units used by delete-one-chain jackknife error bands.  Only unbiased
        # histograms are retained because those are the physical PDFs.  The
        # full path x-y and x-theta histograms are saved only for x(T)>0.5,
        # the route-analysis condition, to avoid tripling the output size.
        file["chain_statistics/n_chains"] = length(prod.chain_accs)
        file["chain_statistics/path_x_y_window_key"] = "x_gt_0p5"
        file["chain_statistics/path_x_theta_window_key"] = "x_gt_0p5"
        for (chain_id, chain_acc) in enumerate(prod.chain_accs)
            base = "chain_statistics/chains/$chain_id"
            file["$base/n_steps"] = prod.n_steps_chain[chain_id]
            file["$base/unbiased/x_T"] = chain_acc.counts_x_T_unbiased
            file["$base/reweighting/sum_w_all"] = chain_acc.sum_w_all[1]
            file["$base/reweighting/sum_w2_all"] = chain_acc.sum_w2_all[1]

            for (iw, spec) in enumerate(endpoint_window_specs)
                key = string(spec.key)
                cbase = "$base/conditional_windows/$key"
                file["$cbase/unbiased/y_T"] = chain_acc.counts_y_T_unbiased[iw]
                file["$cbase/unbiased/y_mean"] = chain_acc.counts_y_mean_unbiased[iw]
                file["$cbase/unbiased/y_int"] = chain_acc.counts_y_int_unbiased[iw]
                file["$cbase/reweighting/sum_w"] = chain_acc.sum_w_by_window[iw]
                file["$cbase/reweighting/sum_w2"] = chain_acc.sum_w2_by_window[iw]
            end

            path_base = "$base/path_endpoint_conditions/x_gt_0p5"
            path_xy_chain =
                chain_acc.counts_path_xy_unbiased[prod.active_work_path_window]
            file["$path_base/unbiased/path_x_y_flat_julia_column_major"] =
                vec(path_xy_chain)
            file["$path_base/unbiased/path_x_y_shape"] = collect(size(path_xy_chain))
            path_xtheta_chain = chain_acc.counts_path_xtheta_unbiased
            file["$path_base/unbiased/path_x_theta_flat_julia_column_major"] =
                vec(path_xtheta_chain)
            file["$path_base/unbiased/path_x_theta_shape"] =
                collect(size(path_xtheta_chain))
            if hasproperty(prod, :path_slab_specs)
                for (is, sp) in enumerate(prod.path_slab_specs)
                    ytheta_chain = chain_acc.counts_path_ytheta_unbiased[is]
                    file["$path_base/unbiased/slab_$(sp.key)_path_y_theta_flat_julia_column_major"] =
                        vec(ytheta_chain)
                    file["$path_base/unbiased/slab_$(sp.key)_path_y_theta_shape"] =
                        collect(size(ytheta_chain))
                end
            end
            if hasproperty(prod, :reactive_spec)
                for (name, arr) in (("reactive_path_x_y", chain_acc.counts_reactive_xy_unbiased),
                                    ("reactive_path_x_theta", chain_acc.counts_reactive_xtheta_unbiased))
                    file["$path_base/unbiased/$(name)_flat_julia_column_major"] = vec(arr)
                    file["$path_base/unbiased/$(name)_shape"] = collect(size(arr))
                end
                for (is, sp) in enumerate(prod.path_slab_specs)
                    arr = chain_acc.counts_reactive_ytheta_unbiased[is]
                    file["$path_base/unbiased/reactive_slab_$(sp.key)_path_y_theta_flat_julia_column_major"] = vec(arr)
                    file["$path_base/unbiased/reactive_slab_$(sp.key)_path_y_theta_shape"] = collect(size(arr))
                end
                file["$path_base/reactive/sum_w_segments"] = chain_acc.sum_w_reactive_traj[1]
                file["$path_base/reactive/duration_sum_unbiased"] = chain_acc.reactive_time_sum_unbiased[1]
            end

            work_base = "$base/active_work"
            file["$work_base/unbiased/mass"] = chain_acc.active_work_mass_unbiased
            file["$work_base/unbiased/mass2"] = chain_acc.active_work_mass2_unbiased
            file["$work_base/unbiased/sum_W"] = chain_acc.active_work_sum_unbiased
            file["$work_base/unbiased/sum_W2"] = chain_acc.active_work_sum2_unbiased
            abp_write_work_component_moments!(file, "$work_base/unbiased", chain_acc, :unbiased)
            file["$work_base/unbiased/sum_crossing_time"] =
                chain_acc.crossing_time_sum_unbiased
            file["$work_base/diagnostics/n_sampled"] =
                chain_acc.n_active_work_observations[1]
            file["$work_base/diagnostics/n_no_crossing"] =
                chain_acc.n_active_work_no_crossing[1]
            file["$work_base/diagnostics/n_crossing_y_out"] =
                chain_acc.n_active_work_crossing_y_out[1]
        end

        # Reweighting diagnostics
        file["histograms/reweighting/logw_shift"] = prod.logw_shift
        file["histograms/reweighting/sum_w"] = acc.sum_w_all[1]
        file["histograms/reweighting/sum_w2"] = acc.sum_w2_all[1]
        file["histograms/reweighting/ess"] = acc.sum_w2_all[1] > 0.0 ? acc.sum_w_all[1]^2 / acc.sum_w2_all[1] : NaN
        file["histograms/reweighting/n_reweighted_samples"] = acc.n_rew_all[1]

        # Production roundtrips
        file["roundtrips/observable"] = "endpoint_x"
        file["roundtrips/bounds"] = [prod.production_rt_min, prod.production_rt_max]
        file["roundtrips/stride"] = cfg.roundtrip_stride
        file["roundtrips/chain_ids"] = acc.rt_chain_ids
        file["roundtrips/local_steps"] = acc.rt_steps
        file["roundtrips/steps"] = acc.rt_steps  # backward-compatible alias
        file["roundtrips/counts"] = acc.rt_counts
        file["roundtrips/bias_values"] = acc.rt_values
        file["roundtrips/final_count"] = acc.rt_final_count[1]

        # Raw movie path snapshots, if requested.
        abp_write_movie_group!(file, "movie_trajectories", acc.movie_paths)
        abp_write_movie_group!(file, "muca_movie_trajectories", muca.movie_paths)

        # Conditional endpoint windows
        file["conditional_windows/order"] = window_keys
        for (iw, spec) in enumerate(endpoint_window_specs)
            key = string(spec.key)
            file["conditional_windows/$key/label"] = spec.label
            file["conditional_windows/$key/x_min"] = spec.lo
            file["conditional_windows/$key/x_max"] = spec.hi
            file["conditional_windows/$key/lower_strict"] = spec.lower_strict

            file["conditional_windows/$key/biased/y_T"]       = acc.counts_y_T_biased[iw]
            file["conditional_windows/$key/biased/y_mean"]    = acc.counts_y_mean_biased[iw]
            file["conditional_windows/$key/biased/y_int"]     = acc.counts_y_int_biased[iw]
            file["conditional_windows/$key/biased/x_T_y_T"]   = acc.counts_xy_T_biased[iw]

            file["conditional_windows/$key/unbiased/y_T"]     = acc.counts_y_T_unbiased[iw]
            file["conditional_windows/$key/unbiased/y_mean"]  = acc.counts_y_mean_unbiased[iw]
            file["conditional_windows/$key/unbiased/y_int"]   = acc.counts_y_int_unbiased[iw]
            file["conditional_windows/$key/unbiased/x_T_y_T"] = acc.counts_xy_T_unbiased[iw]

            file["conditional_windows/$key/diagnostics/n_biased"]     = acc.n_biased_by_window[iw]
            file["conditional_windows/$key/diagnostics/n_reweighted"] = acc.n_rew_by_window[iw]
            file["conditional_windows/$key/diagnostics/sum_w"]        = acc.sum_w_by_window[iw]
            file["conditional_windows/$key/diagnostics/sum_w2"]       = acc.sum_w2_by_window[iw]
            file["conditional_windows/$key/diagnostics/ess"]          = acc.sum_w2_by_window[iw] > 0.0 ? acc.sum_w_by_window[iw]^2 / acc.sum_w2_by_window[iw] : NaN
            file["conditional_windows/$key/diagnostics/out_y_T"]      = acc.n_y_T_out[iw]
            file["conditional_windows/$key/diagnostics/out_y_mean"]   = acc.n_y_mean_out[iw]
            file["conditional_windows/$key/diagnostics/out_y_int"]    = acc.n_y_int_out[iw]
            file["conditional_windows/$key/diagnostics/out_x_T_y_T"]  = acc.n_xy_T_out[iw]

            file["saved_trajectories/$key/n_saved"] = length(acc.saved_paths[iw])
            for (j, path) in enumerate(acc.saved_paths[iw])
                file["saved_trajectories/$key/$j/xs"] = path.xs
                file["saved_trajectories/$key/$j/thetas"] = path.thetas
                file["saved_trajectories/$key/$j/thetas_unwrapped"] = path.thetas_unwrapped
                file["saved_trajectories/$key/$j/physical_times"] = path.physical_times
                file["saved_trajectories/$key/$j/x"] = getindex.(path.xs, 1)
                file["saved_trajectories/$key/$j/y"] = getindex.(path.xs, 2)
                file["saved_trajectories/$key/$j/chain_id"] = path.chain_id
                file["saved_trajectories/$key/$j/mcmc_step"] = path.mcmc_step
                file["saved_trajectories/$key/$j/theta0"] = path.theta0
                file["saved_trajectories/$key/$j/endpoint_x"] = path.endpoint_x
                file["saved_trajectories/$key/$j/endpoint_y"] = path.endpoint_y
                file["saved_trajectories/$key/$j/y_mean"] = path.y_mean
                file["saved_trajectories/$key/$j/y_int"] = path.y_int
                file["saved_trajectories/$key/$j/bias_value"] = path.bias_value
                file["saved_trajectories/$key/$j/unbias_weight_shifted"] = path.unbias_weight_shifted
            end
        end
    end

    println("Saved case file: ", file_path)
    return file_path
end

# -----------------------------
# CSV/data export helpers
# -----------------------------

function abp_csv_field(x)
    if x === nothing
        return ""
    elseif x isa AbstractString
        s = String(x)
        if occursin(",", s) || occursin("\"", s) || occursin("\n", s) || occursin("\r", s)
            return "\"" * replace(s, "\"" => "\"\"") * "\""
        else
            return s
        end
    elseif x isa Bool
        return x ? "true" : "false"
    else
        return string(x)
    end
end

function abp_write_csv(path::AbstractString, header::Vector{String}, rows)
    abp_ensure_dir(dirname(path))
    open(path, "w") do io
        println(io, join(abp_csv_field.(header), ","))
        for row in rows
            println(io, join(abp_csv_field.(collect(row)), ","))
        end
    end
    return path
end

function abp_write_key_value_csv(path::AbstractString, pairs)
    return abp_write_csv(path, ["key", "value"], ((first(pair), last(pair)) for pair in pairs))
end

abp_has_work_components(file, base::AbstractString) =
    all(moment -> haskey(file, "$base/$(first(moment))"), ABP_WORK_COMPONENT_MOMENTS)

function abp_read_work_component_moments(file, base::AbstractString, n_bins::Int)
    moments = (; (Symbol(key) => Float64.(vec(collect(file["$base/$key"])))
                  for (key, _) in ABP_WORK_COMPONENT_MOMENTS)...)
    all(a -> length(a) == n_bins, values(moments)) ||
        error("Active-work component arrays do not match crossing-y bins at $base.")
    return moments
end

"""Export new component moments separately; legacy files keep their total-work CSVs."""
function abp_export_work_component_csvs(file, case_dir::AbstractString)
    weightings = ("biased", "unbiased")
    all(weighting -> abp_has_work_components(file, "active_work/$weighting"), weightings) ||
        return String[]

    edges = Float64.(collect(file["active_work/crossing_y_bins"]))
    centers = abp_centers_from_edges(edges)
    n_bins = length(centers)
    scale = Float64(file["metadata/v"])^2 * Float64(file["metadata/trajectory_T"])
    normalization = isfinite(scale) && scale > 0.0 ? scale : NaN
    rows = NamedTuple[]
    for weighting in weightings
        base = "active_work/$weighting"
        moments = abp_read_work_component_moments(file, base, n_bins)
        masses = Float64.(vec(collect(file["$base/mass"])))
        length(masses) == n_bins || error("Active-work masses do not match crossing-y bins at $base.")
        for i in eachindex(centers)
            mass = masses[i]
            mean_x = mass > 0.0 ? moments.sum_Wx[i] / mass : NaN
            mean_y = mass > 0.0 ? moments.sum_Wy[i] / mass : NaN
            var_x = mass > 0.0 ? max(0.0, moments.sum_Wx2[i] / mass - mean_x^2) : NaN
            var_y = mass > 0.0 ? max(0.0, moments.sum_Wy2[i] / mass - mean_y^2) : NaN
            covariance = mass > 0.0 ? moments.sum_WxWy[i] / mass - mean_x * mean_y : NaN
            push!(rows, (
                weighting=weighting,
                crossing_y_left=edges[i], crossing_y_right=edges[i+1],
                crossing_y_center=centers[i], mass=mass,
                sum_Wx=moments.sum_Wx[i], sum_Wy=moments.sum_Wy[i],
                sum_Wx2=moments.sum_Wx2[i], sum_Wy2=moments.sum_Wy2[i],
                sum_WxWy=moments.sum_WxWy[i],
                mean_Wx=mean_x, mean_Wy=mean_y,
                std_Wx=sqrt(var_x), std_Wy=sqrt(var_y), covariance_Wx_Wy=covariance,
                mean_normalized_Wx=mean_x / normalization,
                mean_normalized_Wy=mean_y / normalization,
            ))
        end
    end
    outs = [abp_write_csv(
        joinpath(case_dir, "active_work_components_vs_crossing_y.csv"),
        ["weighting", "crossing_y_left", "crossing_y_right", "crossing_y_center", "mass",
         "sum_Wx", "sum_Wy", "sum_Wx2", "sum_Wy2", "sum_WxWy", "mean_Wx", "mean_Wy",
         "std_Wx", "std_Wy", "covariance_Wx_Wy", "mean_normalized_Wx", "mean_normalized_Wy"],
        rows,
    )]

    n_chains = haskey(file, "chain_statistics/n_chains") ? Int(file["chain_statistics/n_chains"]) : 0
    n_chains > 0 || return outs
    all(chain_id -> abp_has_work_components(file,
        "chain_statistics/chains/$chain_id/active_work/unbiased"), 1:n_chains) || return outs
    chain_rows = NamedTuple[]
    for chain_id in 1:n_chains
        base = "chain_statistics/chains/$chain_id/active_work/unbiased"
        moments = abp_read_work_component_moments(file, base, n_bins)
        masses = Float64.(vec(collect(file["$base/mass"])))
        squared_masses = Float64.(vec(collect(file["$base/mass2"])))
        length(masses) == length(squared_masses) == n_bins ||
            error("Chain active-work masses do not match crossing-y bins at $base.")
        for i in eachindex(centers)
            push!(chain_rows, (
                chain_id=chain_id,
                crossing_y_left=edges[i], crossing_y_right=edges[i+1],
                crossing_y_center=centers[i], mass=masses[i], mass2=squared_masses[i],
                sum_Wx=moments.sum_Wx[i], sum_Wy=moments.sum_Wy[i],
                sum_Wx2=moments.sum_Wx2[i], sum_Wy2=moments.sum_Wy2[i],
                sum_WxWy=moments.sum_WxWy[i],
            ))
        end
    end
    push!(outs, abp_write_csv(
        joinpath(case_dir, "chain_active_work_components_vs_crossing_y.csv"),
        ["chain_id", "crossing_y_left", "crossing_y_right", "crossing_y_center", "mass", "mass2",
         "sum_Wx", "sum_Wy", "sum_Wx2", "sum_Wy2", "sum_WxWy"], chain_rows,
    ))
    return outs
end

function abp_safe_pdf_from_mass(counts::AbstractVector, edges::AbstractVector)
    return abp_pdf_from_mass(Float64.(counts), Float64.(edges))
end

function abp_safe_pdf2_from_mass(counts::AbstractMatrix, x_edges::AbstractVector, y_edges::AbstractVector)
    return abp_pdf2_from_mass(Float64.(counts), Float64.(x_edges), Float64.(y_edges))
end

function abp_average_endpoint_positive_trajectory_rows(saved_paths; dt::Real, saved_path_time_thin::Int, path_x_min::Real=-0.6)
    biased_count = Int[]
    biased_sum_x = Float64[]
    biased_sum_y = Float64[]
    biased_sum_x2 = Float64[]
    biased_sum_y2 = Float64[]

    weighted_sum = Float64[]
    weighted_sum_x = Float64[]
    weighted_sum_y = Float64[]
    weighted_sum_x2 = Float64[]
    weighted_sum_y2 = Float64[]

    function ensure_len!(n::Int)
        while length(biased_count) < n
            push!(biased_count, 0)
            push!(biased_sum_x, 0.0)
            push!(biased_sum_y, 0.0)
            push!(biased_sum_x2, 0.0)
            push!(biased_sum_y2, 0.0)

            push!(weighted_sum, 0.0)
            push!(weighted_sum_x, 0.0)
            push!(weighted_sum_y, 0.0)
            push!(weighted_sum_x2, 0.0)
            push!(weighted_sum_y2, 0.0)
        end
        return nothing
    end

    for path in saved_paths
        xs = path.xs
        weight = Float64(path.unbias_weight_shifted)
        for (time_index, point) in enumerate(xs)
            x = Float64(point[1])
            y = Float64(point[2])
            x <= path_x_min && continue

            ensure_len!(time_index)
            biased_count[time_index] += 1
            biased_sum_x[time_index] += x
            biased_sum_y[time_index] += y
            biased_sum_x2[time_index] += x^2
            biased_sum_y2[time_index] += y^2

            weighted_sum[time_index] += weight
            weighted_sum_x[time_index] += weight * x
            weighted_sum_y[time_index] += weight * y
            weighted_sum_x2[time_index] += weight * x^2
            weighted_sum_y2[time_index] += weight * y^2
        end
    end

    rows = NamedTuple[]
    for time_index in eachindex(biased_count)
        bcount = biased_count[time_index]
        wsum = weighted_sum[time_index]
        bmean_x = bcount > 0 ? biased_sum_x[time_index] / bcount : NaN
        bmean_y = bcount > 0 ? biased_sum_y[time_index] / bcount : NaN
        bstd_x = bcount > 1 ? sqrt(max(0.0, biased_sum_x2[time_index] / bcount - bmean_x^2)) : NaN
        bstd_y = bcount > 1 ? sqrt(max(0.0, biased_sum_y2[time_index] / bcount - bmean_y^2)) : NaN

        wmean_x = wsum > 0.0 ? weighted_sum_x[time_index] / wsum : NaN
        wmean_y = wsum > 0.0 ? weighted_sum_y[time_index] / wsum : NaN
        wstd_x = wsum > 0.0 ? sqrt(max(0.0, weighted_sum_x2[time_index] / wsum - wmean_x^2)) : NaN
        wstd_y = wsum > 0.0 ? sqrt(max(0.0, weighted_sum_y2[time_index] / wsum - wmean_y^2)) : NaN

        push!(rows, (
            time_index = time_index,
            time = !isempty(saved_paths) && hasproperty(first(saved_paths), :physical_times) &&
                   first(saved_paths).physical_times !== nothing ?
                first(saved_paths).physical_times[time_index] :
                (time_index - 1) * saved_path_time_thin * Float64(dt),
            biased_count = bcount,
            biased_mean_x = bmean_x,
            biased_mean_y = bmean_y,
            biased_std_x = bstd_x,
            biased_std_y = bstd_y,
            unbiased_weight_sum = wsum,
            unbiased_mean_x = wmean_x,
            unbiased_mean_y = wmean_y,
            unbiased_std_x = wstd_x,
            unbiased_std_y = wstd_y,
        ))
    end

    return rows
end

function abp_export_movie_csvs(file, case_dir, group, prefix, default_phase)
    haskey(file, "$group/n_saved") || return String[]
    n_movie = Int(file["$group/n_saved"])
    n_movie > 0 || return String[]
    dt = Float64(file["metadata/dt"])
    thin = Int(file["metadata/movie_path_time_thin"])
    summary_path = joinpath(case_dir, "$(prefix)_trajectory_summary.csv")
    long_path = joinpath(case_dir, "$(prefix)_trajectories_long.csv")
    summary_header = ["movie_id", "chain_id", "mcmc_step", "n_points", "endpoint_x", "endpoint_y", "y_mean", "y_int", "bias_value", "unbias_weight_shifted", "phase", "iteration", "iteration_step", "sampling_step"]
    long_header = ["movie_id", "chain_id", "mcmc_step", "path_index", "physical_time", "x", "y", "theta", "cos_theta", "sin_theta", "endpoint_x", "endpoint_y", "y_mean", "y_int", "bias_value", "unbias_weight_shifted", "phase", "iteration", "iteration_step", "sampling_step"]
    open(summary_path, "w") do summary_io
        open(long_path, "w") do long_io
            println(summary_io, join(summary_header, ","))
            println(long_io, join(long_header, ","))
            for movie_id in 1:n_movie
                base = "$group/$movie_id"
                xs = file["$base/xs"]
                thetas = file["$base/thetas"]
                times = haskey(file, "$base/physical_times") ?
                    file["$base/physical_times"] : (0:length(xs)-1) .* (thin * dt)
                chain_id = Int(file["$base/chain_id"])
                mcmc_step = Int(file["$base/mcmc_step"])
                phase = haskey(file, "$base/phase") ? String(file["$base/phase"]) : default_phase
                iteration = haskey(file, "$base/iteration") ? Int(file["$base/iteration"]) : 0
                iteration_step = haskey(file, "$base/iteration_step") ? Int(file["$base/iteration_step"]) : mcmc_step
                sampling_step = haskey(file, "$base/sampling_step") ? Int(file["$base/sampling_step"]) : mcmc_step
                # These six scalar diagnostics are identical along each path.
                diagnostics = Tuple(Float64(file["$base/$name"]) for name in
                    ("endpoint_x", "endpoint_y", "y_mean", "y_int", "bias_value", "unbias_weight_shifted"))
                tail = (diagnostics..., phase, iteration, iteration_step, sampling_step)
                summary_row = (movie_id, chain_id, mcmc_step, length(xs), tail...)
                println(summary_io, join(abp_csv_field.(summary_row), ","))
                for k in eachindex(xs)
                    theta = Float64(thetas[k])
                    row = (movie_id, chain_id, mcmc_step, k, times[k],
                           xs[k][1], xs[k][2], theta, cos(theta), sin(theta), tail...)
                    println(long_io, join(abp_csv_field.(row), ","))
                end
            end
        end
    end
    return [summary_path, long_path]
end

function abp_export_case_data_csvs(file_path::AbstractString; output_dir::AbstractString=joinpath(dirname(file_path), "data"))
    abp_ensure_dir(output_dir)
    tag = replace(basename(file_path), ".jld2" => "")
    case_dir = abp_ensure_dir(joinpath(output_dir, tag))
    outs = String[]

    jldopen(file_path, "r") do file
        D = Float64(file["metadata/D"])
        x0 = Float64(file["metadata/x0"][1])

        centers_bias = collect(file["muca/centers_bias"])
        iter_hist = Array(file["muca/iter_hist_values"])
        iter_logw = Array(file["muca/iter_logw_values"])
        last_hist = collect(file["muca/last_hist_values"])
        last_logw = collect(file["muca/last_logw_values"])
        i0 = argmin(abs.(centers_bias .- x0))
        inv_weight_rel_x0 = exp.(-(last_logw .- last_logw[i0]))

        push!(outs, abp_write_csv(
            joinpath(case_dir, "muca_last_histogram_logweights.csv"),
            ["x_T_center", "last_hist_count", "last_logweight", "inverse_weight_relative_to_x0"],
            zip(centers_bias, last_hist, last_logw, inv_weight_rel_x0),
        ))

        n_iter = size(iter_hist, 2)
        if n_iter > 0
            push!(outs, abp_write_csv(
                joinpath(case_dir, "muca_iteration_diagnostics.csv"),
                ["iteration", "acceptance", "flatness_max_over_mean", "flatness_mean_over_min", "roundtrips", "sampling_steps", "total_mcmc_steps", "roundtrips_per_sampling_step", "steps_per_target_roundtrips"],
                ((i,
                  file["muca/iter_accept"][i],
                  file["muca/iter_flatness_maxmean"][i],
                  file["muca/iter_flatness_meanmin"][i],
                  file["muca/iter_roundtrips"][i],
                  file["muca/iter_sampling_steps"][i],
                  file["muca/iter_total_mcmc_steps"][i],
                  file["muca/iter_roundtrips_per_sampling_step"][i],
                  file["muca/iter_steps_per_target_roundtrips"][i]) for i in 1:n_iter),
            ))
        end

        # Per-chain and aggregate production roundtrip traces.
        if haskey(file, "roundtrips/chain_ids") && haskey(file, "roundtrips/local_steps")
            rt_chain_ids = Int.(collect(file["roundtrips/chain_ids"]))
            rt_steps = Int.(collect(file["roundtrips/local_steps"]))
            rt_counts = Int.(collect(file["roundtrips/counts"]))
            rt_values = Float64.(collect(file["roundtrips/bias_values"]))

            n_rt = length(rt_steps)
            if length(rt_chain_ids) == n_rt == length(rt_counts) == length(rt_values)
                order = sortperm(1:n_rt; by=i -> (rt_chain_ids[i], rt_steps[i]))
                push!(outs, abp_write_csv(
                    joinpath(case_dir, "production_roundtrip_trace.csv"),
                    ["chain_id", "local_step", "cumulative_roundtrips", "bias_value"],
                    ((rt_chain_ids[i], rt_steps[i], rt_counts[i], rt_values[i]) for i in order),
                ))

                counts_by_step = Dict{Int, Vector{Int}}()
                for i in 1:n_rt
                    push!(get!(counts_by_step, rt_steps[i], Int[]), rt_counts[i])
                end

                aggregate_rows = NamedTuple[]
                for step in sort(collect(keys(counts_by_step)))
                    cs = counts_by_step[step]
                    push!(aggregate_rows, (
                        local_step = step,
                        aggregate_roundtrips = sum(cs),
                        chains_reporting = length(cs),
                        mean_roundtrips_per_chain = sum(cs) / length(cs),
                    ))
                end

                push!(outs, abp_write_csv(
                    joinpath(case_dir, "production_roundtrip_aggregate.csv"),
                    ["local_step", "aggregate_roundtrips", "chains_reporting", "mean_roundtrips_per_chain"],
                    aggregate_rows,
                ))
            else
                @warn "Production roundtrip arrays have inconsistent lengths; trace CSVs were skipped."
            end
        end

        # Stream raw movie trajectories: memory scales with one snapshot, not
        # with every physical-time point in a potentially long movie.
        append!(outs, abp_export_movie_csvs(file, case_dir,
            "movie_trajectories", "movie", "production"))
        append!(outs, abp_export_movie_csvs(file, case_dir,
            "muca_movie_trajectories", "muca_movie", "muca"))

        x_edges = collect(file["histograms/bins_x_T"])
        x_centers = abp_centers_from_edges(x_edges)
        x_b = collect(file["histograms/biased/x_T"])
        x_u = collect(file["histograms/unbiased/x_T"])
        x_b_pdf = abp_safe_pdf_from_mass(x_b, x_edges)
        x_u_pdf = abp_safe_pdf_from_mass(x_u, x_edges)
        push!(outs, abp_write_csv(
            joinpath(case_dir, "hist_endpoint_x_T.csv"),
            ["x_T_center", "biased_count", "unbiased_count", "biased_pdf", "unbiased_pdf"],
            zip(x_centers, x_b, x_u, x_b_pdf, x_u_pdf),
        ))

        if haskey(file, "active_work/unbiased/mass")
            crossing_y_edges = collect(file["active_work/crossing_y_bins"])
            crossing_y_centers = abp_centers_from_edges(crossing_y_edges)
            b_mass = Float64.(collect(file["active_work/biased/mass"]))
            b_sum = Float64.(collect(file["active_work/biased/sum_W"]))
            b_sum2 = Float64.(collect(file["active_work/biased/sum_W2"]))
            b_tau = Float64.(collect(file["active_work/biased/sum_crossing_time"]))
            u_mass = Float64.(collect(file["active_work/unbiased/mass"]))
            u_mass2 = Float64.(collect(file["active_work/unbiased/mass2"]))
            u_sum = Float64.(collect(file["active_work/unbiased/sum_W"]))
            u_sum2 = Float64.(collect(file["active_work/unbiased/sum_W2"]))
            u_tau = Float64.(collect(file["active_work/unbiased/sum_crossing_time"]))
            normalization = Float64(file["metadata/v"])^2 *
                Float64(file["metadata/trajectory_T"])

            active_work_rows = NamedTuple[]
            for i in eachindex(crossing_y_centers)
                b_mean = b_mass[i] > 0.0 ? b_sum[i] / b_mass[i] : NaN
                b_var = b_mass[i] > 0.0 ?
                    max(0.0, b_sum2[i] / b_mass[i] - b_mean^2) : NaN
                u_mean = u_mass[i] > 0.0 ? u_sum[i] / u_mass[i] : NaN
                u_var = u_mass[i] > 0.0 ?
                    max(0.0, u_sum2[i] / u_mass[i] - u_mean^2) : NaN
                u_ess = u_mass2[i] > 0.0 ? u_mass[i]^2 / u_mass2[i] : NaN
                push!(active_work_rows, (
                    crossing_y_center = crossing_y_centers[i],
                    biased_mass = b_mass[i],
                    unbiased_mass = u_mass[i],
                    unbiased_ess = u_ess,
                    biased_mean_active_work = b_mean,
                    biased_std_active_work = sqrt(b_var),
                    unbiased_mean_active_work = u_mean,
                    unbiased_std_active_work = sqrt(u_var),
                    biased_mean_normalized_active_work = b_mean / normalization,
                    unbiased_mean_normalized_active_work = u_mean / normalization,
                    biased_mean_crossing_time = b_mass[i] > 0.0 ? b_tau[i] / b_mass[i] : NaN,
                    unbiased_mean_crossing_time = u_mass[i] > 0.0 ? u_tau[i] / u_mass[i] : NaN,
                ))
            end
            push!(outs, abp_write_csv(
                joinpath(case_dir, "active_work_vs_crossing_y.csv"),
                ["crossing_y_center", "biased_mass", "unbiased_mass", "unbiased_ess",
                 "biased_mean_active_work", "biased_std_active_work",
                 "unbiased_mean_active_work", "unbiased_std_active_work",
                 "biased_mean_normalized_active_work", "unbiased_mean_normalized_active_work",
                 "biased_mean_crossing_time", "unbiased_mean_crossing_time"],
                active_work_rows,
            ))

            if haskey(file, "chain_statistics/n_chains")
                n_chains = Int(file["chain_statistics/n_chains"])
                chain_work_rows = NamedTuple[]
                for chain_id in 1:n_chains
                    base = "chain_statistics/chains/$chain_id/active_work/unbiased"
                    c_mass = Float64.(collect(file["$base/mass"]))
                    c_mass2 = Float64.(collect(file["$base/mass2"]))
                    c_sum = Float64.(collect(file["$base/sum_W"]))
                    c_sum2 = Float64.(collect(file["$base/sum_W2"]))
                    c_tau = Float64.(collect(file["$base/sum_crossing_time"]))
                    for i in eachindex(crossing_y_centers)
                        push!(chain_work_rows, (
                            chain_id = chain_id,
                            crossing_y_center = crossing_y_centers[i],
                            mass = c_mass[i],
                            mass2 = c_mass2[i],
                            sum_active_work = c_sum[i],
                            sum_active_work2 = c_sum2[i],
                            sum_crossing_time = c_tau[i],
                        ))
                    end
                end
                push!(outs, abp_write_csv(
                    joinpath(case_dir, "chain_active_work_vs_crossing_y.csv"),
                    ["chain_id", "crossing_y_center", "mass", "mass2",
                     "sum_active_work", "sum_active_work2", "sum_crossing_time"],
                    chain_work_rows,
                ))
            end
        end

        append!(outs, abp_export_work_component_csvs(file, case_dir))

        path_y_edges = collect(file["histograms/bins_path_y"])
        path_y_centers = abp_centers_from_edges(path_y_edges)
        path_x_edges = collect(file["histograms/bins_path_x"])
        path_x_centers = abp_centers_from_edges(path_x_edges)
        path_theta_edges = haskey(file, "histograms/bins_path_theta") ?
            collect(file["histograms/bins_path_theta"]) : Float64[]
        path_theta_centers = isempty(path_theta_edges) ? Float64[] :
            abp_centers_from_edges(path_theta_edges)

        if haskey(file, "path_endpoint_conditions/order")
            path_keys_order = collect(file["path_endpoint_conditions/order"])
            for key_raw in path_keys_order
                key = string(key_raw)
                base = "path_endpoint_conditions/$key"

                path_y_b = collect(file["$base/biased/path_y"])
                path_y_u = collect(file["$base/unbiased/path_y"])
                path_y_b_pdf = abp_safe_pdf_from_mass(path_y_b, path_y_edges)
                path_y_u_pdf = abp_safe_pdf_from_mass(path_y_u, path_y_edges)
                push!(outs, abp_write_csv(
                    joinpath(case_dir, "endpoint_$(key)_filtered_path_y.csv"),
                    ["path_y_center", "biased_count", "unbiased_count", "biased_pdf", "unbiased_pdf"],
                    zip(path_y_centers, path_y_b, path_y_u, path_y_b_pdf, path_y_u_pdf),
                ))

                path_xy_b = Array(file["$base/biased/path_x_y"])
                path_xy_u = Array(file["$base/unbiased/path_x_y"])
                path_xy_b_pdf = abp_safe_pdf2_from_mass(path_xy_b, path_x_edges, path_y_edges)
                path_xy_u_pdf = abp_safe_pdf2_from_mass(path_xy_u, path_x_edges, path_y_edges)
                push!(outs, abp_write_csv(
                    joinpath(case_dir, "endpoint_$(key)_filtered_path_x_y_long.csv"),
                    ["path_x_center", "path_y_center", "biased_count", "unbiased_count", "biased_pdf", "unbiased_pdf"],
                    ((path_x_centers[ix], path_y_centers[iy],
                      path_xy_b[ix, iy], path_xy_u[ix, iy],
                      path_xy_b_pdf[ix, iy], path_xy_u_pdf[ix, iy])
                     for ix in eachindex(path_x_centers) for iy in eachindex(path_y_centers)),
                ))

                if haskey(file, "$base/unbiased/path_x_theta")
                    path_xtheta_b = Array(file["$base/biased/path_x_theta"])
                    path_xtheta_u = Array(file["$base/unbiased/path_x_theta"])
                    path_xtheta_b_pdf = abp_safe_pdf2_from_mass(
                        path_xtheta_b, path_x_edges, path_theta_edges,
                    )
                    path_xtheta_u_pdf = abp_safe_pdf2_from_mass(
                        path_xtheta_u, path_x_edges, path_theta_edges,
                    )
                    push!(outs, abp_write_csv(
                        joinpath(case_dir, "endpoint_$(key)_filtered_path_x_theta_long.csv"),
                        ["path_x_center", "path_theta_center", "biased_count", "unbiased_count", "biased_pdf", "unbiased_pdf"],
                        ((path_x_centers[ix], path_theta_centers[itheta],
                          path_xtheta_b[ix, itheta], path_xtheta_u[ix, itheta],
                          path_xtheta_b_pdf[ix, itheta], path_xtheta_u_pdf[ix, itheta])
                         for ix in eachindex(path_x_centers)
                         for itheta in eachindex(path_theta_centers)),
                    ))
                end

                if haskey(file, "$base/slabs/order")
                    for skey_raw in collect(file["$base/slabs/order"])
                        skey = string(skey_raw)
                        sbase = "$base/slabs/$skey"
                        yt_b = Array(file["$sbase/biased/path_y_theta"])
                        yt_u = Array(file["$sbase/unbiased/path_y_theta"])
                        yt_b_pdf = abp_safe_pdf2_from_mass(yt_b, path_y_edges, path_theta_edges)
                        yt_u_pdf = abp_safe_pdf2_from_mass(yt_u, path_y_edges, path_theta_edges)
                        x_lo = Float64(file["$sbase/x_lo"])
                        x_hi = Float64(file["$sbase/x_hi"])
                        push!(outs, abp_write_csv(
                            joinpath(case_dir, "endpoint_$(key)_slab_$(skey)_path_y_theta_long.csv"),
                            ["slab_x_lo", "slab_x_hi", "path_y_center", "path_theta_center",
                             "biased_count", "unbiased_count", "biased_pdf", "unbiased_pdf"],
                            ((x_lo, x_hi, path_y_centers[iy], path_theta_centers[itheta],
                              yt_b[iy, itheta], yt_u[iy, itheta],
                              yt_b_pdf[iy, itheta], yt_u_pdf[iy, itheta])
                             for iy in eachindex(path_y_centers)
                             for itheta in eachindex(path_theta_centers)),
                        ))
                    end
                end
            end
        else
            @warn "No generalized path_endpoint_conditions found; path-window CSVs were not exported."
        end

        if haskey(file, "saved_trajectories/x_gt_0p5/n_saved")
            n_saved = Int(file["saved_trajectories/x_gt_0p5/n_saved"])
            if n_saved > 0
                saved_paths = [(
                    xs = file["saved_trajectories/x_gt_0p5/$j/xs"],
                    physical_times = haskey(file, "saved_trajectories/x_gt_0p5/$j/physical_times") ?
                        file["saved_trajectories/x_gt_0p5/$j/physical_times"] : nothing,
                    thetas = haskey(file, "saved_trajectories/x_gt_0p5/$j/thetas") ?
                        file["saved_trajectories/x_gt_0p5/$j/thetas"] : Float64[],
                    theta0 = file["saved_trajectories/x_gt_0p5/$j/theta0"],
                    endpoint_x = file["saved_trajectories/x_gt_0p5/$j/endpoint_x"],
                    endpoint_y = file["saved_trajectories/x_gt_0p5/$j/endpoint_y"],
                    y_mean = file["saved_trajectories/x_gt_0p5/$j/y_mean"],
                    y_int = file["saved_trajectories/x_gt_0p5/$j/y_int"],
                    bias_value = file["saved_trajectories/x_gt_0p5/$j/bias_value"],
                    unbias_weight_shifted = file["saved_trajectories/x_gt_0p5/$j/unbias_weight_shifted"],
                ) for j in 1:n_saved]

                trajectory_rows = NamedTuple[]
                for (trajectory_id, path) in enumerate(saved_paths)
                    point_count = length(path.xs)
                    kept_point_count = count(point -> point[1] > Float64(file["metadata/path_x_filter_min"]), path.xs)
                    push!(trajectory_rows, (
                        trajectory_id = trajectory_id,
                        endpoint_x = path.endpoint_x,
                        endpoint_y = path.endpoint_y,
                        unbiased_weight = path.unbias_weight_shifted,
                        point_count = point_count,
                        kept_point_count = kept_point_count,
                        y_mean = path.y_mean,
                        y_int = path.y_int,
                        bias_value = path.bias_value,
                    ))
                end
                push!(outs, abp_write_csv(
                    joinpath(case_dir, "endpoint_x_gt_0p5_trajectory_summary.csv"),
                    ["trajectory_id", "endpoint_x", "endpoint_y", "unbiased_weight", "point_count", "kept_point_count", "y_mean", "y_int", "bias_value"],
                    trajectory_rows,
                ))

                avg_rows = abp_average_endpoint_positive_trajectory_rows(
                    saved_paths;
                    dt=file["metadata/dt"],
                    saved_path_time_thin=Int(file["metadata/saved_path_time_thin"]),
                    path_x_min=Float64(file["metadata/path_x_filter_min"]),
                )
                if !isempty(avg_rows)
                    push!(outs, abp_write_csv(
                        joinpath(case_dir, "endpoint_x_gt_0p5_average_trajectory.csv"),
                        ["time_index", "time", "biased_count", "biased_mean_x", "biased_mean_y", "biased_std_x", "biased_std_y", "unbiased_weight_sum", "unbiased_mean_x", "unbiased_mean_y", "unbiased_std_x", "unbiased_std_y"],
                        avg_rows,
                    ))
                end
            end
        end

        keys_order = collect(file["conditional_windows/order"])
        y_edges = collect(file["histograms/bins_y_T"])
        mean_edges = collect(file["histograms/bins_y_mean"])
        int_edges = collect(file["histograms/bins_y_int"])
        y_centers = abp_centers_from_edges(y_edges)
        mean_centers = abp_centers_from_edges(mean_edges)
        int_centers = abp_centers_from_edges(int_edges)

        summary_pairs = Pair{String, Any}[
            "source_file" => basename(file_path),
            "D" => D,
            "trajectory_T" => file["metadata/trajectory_T"],
            "dt" => file["metadata/dt"],
            "v" => file["metadata/v"],
            "potential_active" => file["metadata/potential_active"],
            "potential_lambda" => (haskey(file, "metadata/potential_lambda") ? file["metadata/potential_lambda"] : missing),
            "potential_k" => (haskey(file, "metadata/potential_k") ? file["metadata/potential_k"] : missing),
            "n_iter" => file["metadata/n_iter"],
            "n_muca_chains" => file["metadata/n_muca_chains"],
            "n_prod_obs_total" => file["metadata/n_prod_obs_total"],
            "n_prod_chains" => file["metadata/n_prod_chains"],
            "roundtrip_target" => file["metadata/roundtrip_target"],
            "roundtrip_avg_target_fraction" => file["metadata/roundtrip_avg_target_fraction"],
            "roundtrip_convergence_hits" => file["metadata/roundtrip_convergence_hits"],
            "D_scaling_reference" => file["metadata/D_scaling_reference"],
            "scale_n_iter_with_D" => file["metadata/scale_n_iter_with_D"],
            "n_iter_factor" => file["metadata/n_iter_factor"],
            "n_iter_effective" => file["metadata/n_iter_effective"],
            "block_dxi" => file["metadata/block_dxi"],
            "local_dxi" => file["metadata/local_dxi"],
            "roundtrip_steps_estimate" => file["muca/roundtrip_steps_estimate"],
            "roundtrip_steps_converged" => file["muca/roundtrip_steps_converged"],
            "roundtrip_steps_rel_half_range" => file["muca/roundtrip_steps_rel_half_range"],
            "reweighting_sum_w" => file["histograms/reweighting/sum_w"],
            "reweighting_sum_w2" => file["histograms/reweighting/sum_w2"],
            "reweighting_ess" => file["histograms/reweighting/ess"],
            "reweighting_n_samples" => file["histograms/reweighting/n_reweighted_samples"],
            "muca_stop_iteration" => file["muca/roundtrip_stop_stop_iteration"],
            "muca_stopped_early" => file["muca/roundtrip_stop_stopped_early"],
            "muca_stop_consecutive_hits" => file["muca/roundtrip_stop_consecutive_hits"],
            "muca_stop_target_avg_roundtrips_per_chain" => file["muca/roundtrip_stop_target_avg_roundtrips_per_chain"],
            "path_observation_stride" => file["metadata/path_observation_stride"],
            "path_time_stride" => file["metadata/path_time_stride"],
            "active_work_observation_stride" =>
                (haskey(file, "metadata/active_work_observation_stride") ?
                 file["metadata/active_work_observation_stride"] : missing),
            "path_x_filter_min" => file["metadata/path_x_filter_min"],
            "production_roundtrips_final_count" => file["roundtrips/final_count"],
        ]

        if haskey(file, "path_endpoint_conditions/order")
            for key_raw in collect(file["path_endpoint_conditions/order"])
                key = string(key_raw)
                base = "path_endpoint_conditions/$key"
                push!(summary_pairs, "path_window_$(key)_label" => file["$base/label"])
                push!(summary_pairs, "path_window_$(key)_n_biased" => file["$base/diagnostics/n_biased"])
                push!(summary_pairs, "path_window_$(key)_n_unbiased" => file["$base/diagnostics/n_unbiased"])
            end
        end

        for key in keys_order
            label = file["conditional_windows/$key/label"]
            push!(summary_pairs, "window_$(key)_label" => label)
            push!(summary_pairs, "window_$(key)_n_biased" => file["conditional_windows/$key/diagnostics/n_biased"])
            push!(summary_pairs, "window_$(key)_n_reweighted" => file["conditional_windows/$key/diagnostics/n_reweighted"])
            push!(summary_pairs, "window_$(key)_ess" => file["conditional_windows/$key/diagnostics/ess"])

            rows = Iterators.flatten((
                (("y_T", y_centers[i],
                  file["conditional_windows/$key/biased/y_T"][i],
                  file["conditional_windows/$key/unbiased/y_T"][i],
                  abp_safe_pdf_from_mass(collect(file["conditional_windows/$key/biased/y_T"]), y_edges)[i],
                  abp_safe_pdf_from_mass(collect(file["conditional_windows/$key/unbiased/y_T"]), y_edges)[i]) for i in eachindex(y_centers)),
                (("y_mean", mean_centers[i],
                  file["conditional_windows/$key/biased/y_mean"][i],
                  file["conditional_windows/$key/unbiased/y_mean"][i],
                  abp_safe_pdf_from_mass(collect(file["conditional_windows/$key/biased/y_mean"]), mean_edges)[i],
                  abp_safe_pdf_from_mass(collect(file["conditional_windows/$key/unbiased/y_mean"]), mean_edges)[i]) for i in eachindex(mean_centers)),
                (("y_int", int_centers[i],
                  file["conditional_windows/$key/biased/y_int"][i],
                  file["conditional_windows/$key/unbiased/y_int"][i],
                  abp_safe_pdf_from_mass(collect(file["conditional_windows/$key/biased/y_int"]), int_edges)[i],
                  abp_safe_pdf_from_mass(collect(file["conditional_windows/$key/unbiased/y_int"]), int_edges)[i]) for i in eachindex(int_centers)),
            ))
            push!(outs, abp_write_csv(
                joinpath(case_dir, "conditional_$(key)_one_dimensional_histograms.csv"),
                ["observable", "center", "biased_count", "unbiased_count", "biased_pdf", "unbiased_pdf"],
                rows,
            ))
        end

        push!(outs, abp_write_key_value_csv(joinpath(case_dir, "case_summary.csv"), summary_pairs))
    end

    println("Exported data CSV files for ", basename(file_path), " to ", case_dir)
    return outs
end

# -----------------------------
# Cross-noise roundtrip scaling diagnostic
# -----------------------------

function abp_read_roundtrip_scaling_rows(file_paths::Vector{String})
    rows = NamedTuple[]
    for file_path in file_paths
        jldopen(file_path, "r") do file
            D = Float64(file["metadata/D"])
            target = haskey(file, "muca/roundtrip_target") ? Int(file["muca/roundtrip_target"]) : Int(file["metadata/roundtrip_target"])
            steps = Float64(file["muca/roundtrip_steps_estimate"])
            converged = Bool(file["muca/roundtrip_steps_converged"])
            rel_half_range = Float64(file["muca/roundtrip_steps_rel_half_range"])
            final_rt = Int(collect(file["muca/iter_roundtrips"])[end])
            D_scaling_reference = haskey(file, "metadata/D_scaling_reference") ? Float64(file["metadata/D_scaling_reference"]) : NaN
            n_iter_factor = haskey(file, "metadata/n_iter_factor") ? Float64(file["metadata/n_iter_factor"]) : NaN
            n_iter_effective = haskey(file, "metadata/n_iter_effective") ? Int(file["metadata/n_iter_effective"]) : Int(file["metadata/n_iter"])
            block_dxi = haskey(file, "metadata/block_dxi") ? Float64(file["metadata/block_dxi"]) : NaN
            local_dxi = haskey(file, "metadata/local_dxi") ? Float64(file["metadata/local_dxi"]) : NaN
            push!(rows, (
                file_path = file_path,
                D = D,
                invD = 1.0 / D,
                roundtrip_target = target,
                steps_estimate = steps,
                converged = converged,
                rel_half_range = rel_half_range,
                final_iter_roundtrips = final_rt,
                D_scaling_reference = D_scaling_reference,
                n_iter_factor = n_iter_factor,
                n_iter_effective = n_iter_effective,
                block_dxi = block_dxi,
                local_dxi = local_dxi,
            ))
        end
    end
    return rows
end

function abp_power_law_fit(invD::AbstractVector{<:Real}, steps::AbstractVector{<:Real})
    mask = [isfinite(invD[i]) && isfinite(steps[i]) && invD[i] > 0 && steps[i] > 0 for i in eachindex(invD)]
    x = log.(Float64.(invD[mask]))
    y = log.(Float64.(steps[mask]))

    if length(x) < 2
        return (C = NaN, alpha = NaN, r2 = NaN, n = length(x), valid = false)
    end

    X = hcat(ones(length(x)), x)
    β = X \ y
    yhat = X * β
    ss_res = sum((y .- yhat) .^ 2)
    ss_tot = sum((y .- mean(y)) .^ 2)
    r2 = ss_tot > 0 ? 1 - ss_res / ss_tot : NaN

    return (C = exp(β[1]), alpha = β[2], r2 = r2, n = length(x), valid = true)
end

function abp_power_law_fit(invD::AbstractVector, steps::AbstractVector)
    return abp_power_law_fit(Float64.(invD), Float64.(steps))
end

function abp_write_roundtrip_scaling_csv(rows, fit, output_dir::AbstractString)
    rows_csv = joinpath(output_dir, "roundtrip_scaling_rows.csv")
    open(rows_csv, "w") do io
        println(io, "file,D,invD,roundtrip_target,steps_estimate,converged,rel_half_range,final_iter_roundtrips,D_scaling_reference,n_iter_factor,n_iter_effective,block_dxi,local_dxi")
        for r in rows
            println(io, join((basename(r.file_path), r.D, r.invD, r.roundtrip_target,
                              r.steps_estimate, r.converged, r.rel_half_range, r.final_iter_roundtrips,
                              r.D_scaling_reference, r.n_iter_factor, r.n_iter_effective,
                              r.block_dxi, r.local_dxi), ","))
        end
    end

    fit_csv = joinpath(output_dir, "roundtrip_scaling_power_law_fit.csv")
    open(fit_csv, "w") do io
        println(io, "C,alpha,r2,n,valid")
        println(io, join((fit.C, fit.alpha, fit.r2, fit.n, fit.valid), ","))
    end

    return rows_csv, fit_csv
end

function abp_write_roundtrip_scaling_data(file_paths::Vector{String}; output_dir::AbstractString=".")
    abp_ensure_dir(output_dir)
    rows = abp_read_roundtrip_scaling_rows(file_paths)
    isempty(rows) && return String[]

    subset = [r for r in rows if isfinite(r.steps_estimate) && r.steps_estimate > 0]
    fit = abp_power_law_fit(Float64[r.invD for r in subset], Float64[r.steps_estimate for r in subset])
    rows_csv, fit_csv = abp_write_roundtrip_scaling_csv(rows, fit, output_dir)

    println("Roundtrip scaling data saved:")
    println("  ", rows_csv)
    println("  ", fit_csv)
    println("  steps ≈ ", round(fit.C; sigdigits=4), " * (1/D)^", round(fit.alpha; sigdigits=4),
            " | R²=", round(fit.r2; digits=4), " | n=", fit.n)

    return [rows_csv, fit_csv]
end

# -----------------------------
# Main sweep driver
# -----------------------------

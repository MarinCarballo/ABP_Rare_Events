# Compact copy of MUCA production case files for the Fokker-Planck comparison.
#
# Keeps what the comparison reads (metadata, histogram edges, x(T)>0.5 path histograms
# incl. the slab (y, theta) histograms when present, per-chain sufficient statistics for
# jackknife errors, reweighting and round-trip summaries) and drops the bulky parts
# (round-trip traces, saved trajectories, movie paths).  Typically ~100 MB instead of ~650 MB.
#
# Usage (from the project root):
#   julia --project=. scripts/export_compact_for_fp.jl data/abp_low_noise_single_*/**/*.jld2
#   julia --project=. scripts/export_compact_for_fp.jl --out compact_for_fp data/<run>/combined/*.jld2
# Writes <out>/<run folder>__<subfolder>__<file name> (default out = compact_for_fp).

using JLD2

const DROP_PREFIXES = (
    "roundtrips/bias_values", "roundtrips/chain_ids", "roundtrips/counts",
    "roundtrips/local_steps", "roundtrips/steps",
    "saved_trajectories", "movie", "muca_movie",
)

keep(path) = !any(p -> startswith(path, p), DROP_PREFIXES)

function copy_tree!(out, g, prefix)
    for k in keys(g)
        path = isempty(prefix) ? k : "$prefix/$k"
        keep(path) || continue
        v = g[k]
        if v isa JLD2.Group
            copy_tree!(out, v, path)
        else
            out[path] = v
        end
    end
end

function main(args)
    outdir = "compact_for_fp"
    files = String[]
    i = 1
    while i <= length(args)
        if args[i] == "--out"
            outdir = args[i + 1]; i += 2
        else
            push!(files, args[i]); i += 1
        end
    end
    isempty(files) && error("no input .jld2 files given")
    mkpath(outdir)
    for f in files
        endswith(f, ".jld2") || continue
        occursin("_compact", f) && continue
        d = dirname(abspath(f))
        tag = basename(dirname(d)) * "__" * basename(d)     # run folder + subfolder (e.g. .../combined)
        dest = joinpath(outdir, "$(tag)__$(basename(f))")
        jldopen(f, "r") do src
            jldopen(dest, "w") do out
                copy_tree!(out, src, "")
            end
        end
        println(rpad(dest, 100), round(filesize(dest) / 1e6; digits=1), " MB  (from ",
                round(filesize(f) / 1e6; digits=1), " MB)")
    end
end

main(ARGS)

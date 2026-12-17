# Summarize and plot the velocity-mesh scan written by scan_velocity_mesh.jl.
#
#   julia --project=. test/UEDGE/plot_velocity_mesh_scan.jl [dir] [state ...]
#
# Writes <dir>/mesh_scan_summary.csv (median of each metric over chords that
# are trusted at every mesh_size, and the median |change| relative to the
# finest full scan) and <dir>/mesh_scan.png.

using Plots, Statistics, DelimitedFiles

const MESH_COLORS = ["#440154", "#3B528B", "#21908C", "#5DC863", "#C2DF23"]   # viridis-like, ordered
const MESH_METRICS = [(:sion_peak_ratio, "S_ion peak / S_ion(LCFS)"), (:penetration_depth_m, "penetration depth (mm)"),
                      (:lcfs_flux_ratio, "Γ_LCFS  KN1D / UEDGE"), (:core_fueling, "core fueling (rel. to finest)"),
                      (:nH_lcfs_ratio, "n_H(LCFS)  KN1D / UEDGE")]

_label(n) = n == "uedge_state" ? "state 1" : replace(n, "uedge_state_" => "state ")

function read_csv_table(path)
    d, h = readdlm(path, ','; header=true)
    cols = Symbol.(vec(h))
    isbool(x) = x isa Bool || x in ("true", "false")
    parsecol(v) = all(isbool, v) ? [x === true || x == "true" for x in v] :
                  all(x -> x isa Number, v) ? Float64.(v) : string.(v)
    return Dict(c => parsecol(d[:, i]) for (i, c) in enumerate(cols))
end

function main(args)
    dir = length(args) >= 1 ? args[1] : joinpath(@__DIR__, "results", "mesh_scan")
    names = length(args) >= 2 ? args[2:end] : ["uedge_state", "uedge_state_3"]
    summary = Any[]
    panels = Plots.Plot[]
    for name in names
        t = read_csv_table(joinpath(dir, "$(name)_mesh_chords.csv"))
        ms = Int.(t[:mesh_size]); ix = Int.(t[:ix])
        full_sizes = sort(unique(ms[[count(==(m), ms) > 1 for m in ms]]))
        finest = maximum(full_sizes)
        # chords trusted at every full-scan mesh size
        good = [i for i in unique(ix) if all(any((ix .== i) .& (ms .== m) .& t[:trusted]) for m in full_sizes)]
        for m in sort(unique(ms))
            sel = (ms .== m) .& in.(ix, Ref(good))
            any(sel) || continue
            row = Any[_label(name), m, count(sel)]
            for (k, _) in MESH_METRICS
                v = t[k][sel]
                ref = [t[k][(ms .== finest) .& (ix .== i)][1] for i in ix[sel] if any((ms .== finest) .& (ix .== i))]
                push!(row, median(v))
                push!(row, length(ref) == length(v) ? median(abs.(v ./ ref .- 1)) : NaN)
            end
            push!(summary, row)
        end
        # OMP profiles
        p = read_csv_table(joinpath(dir, "$(name)_mesh_omp_profiles.csv"))
        pm = Int.(p[:mesh_size])
        pS = plot(; yscale=:log10, xlabel="depth inside LCFS (cm)", ylabel="S_ion (m⁻³ s⁻¹)",
                  title="$(_label(name)), outboard midplane", legend=:bottomleft, framestyle=:box, xlims=(-3.5, 10))
        pn = plot(; yscale=:log10, xlabel="depth inside LCFS (cm)", ylabel="n_H (m⁻³)",
                  title="$(_label(name)), outboard midplane", legend=false, framestyle=:box, xlims=(-3.5, 10))
        for (j, m) in enumerate(sort(unique(pm)))
            s = pm .== m
            d = 100 .* p[:depth][s]
            ok = p[:Sion][s] .> 0
            plot!(pS, d[ok], p[:Sion][s][ok]; color=MESH_COLORS[j], lw=2, label="mesh_size $m")
            plot!(pn, d, p[:nH][s]; color=MESH_COLORS[j], lw=2)
        end
        vline!(pS, [0]; color=:gray, ls=:dot, label="LCFS"); vline!(pn, [0]; color=:gray, ls=:dot)
        push!(panels, pS, pn)
    end
    hdr = Any["state", "mesh_size", "n_chords"]
    for (k, _) in MESH_METRICS; push!(hdr, "median_$k", "median_absrel_vs_finest_$k"); end
    open(joinpath(dir, "mesh_scan_summary.csv"), "w") do io
        println(io, join(hdr, ","))
        for r in summary; println(io, join(r, ",")); end
    end
    fig = plot(panels...; layout=(length(names), 2), size=(1250, 430 * length(names)), left_margin=6Plots.mm,
               bottom_margin=4Plots.mm, plot_title="KN1D_lite hybrid: kinetic_h velocity mesh_size scan", plot_titlefontsize=12)
    savefig(fig, joinpath(dir, "mesh_scan.png"))
    for r in summary; println(r); end
end

main(ARGS)

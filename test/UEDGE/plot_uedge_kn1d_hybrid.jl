using Plots
using Statistics

include("uedge_kn1d_hybrid.jl")

# Two-series comparison colours (blue / orange: distinguishable under the
# common colour-vision deficiencies) and a fixed categorical order for the
# atom-fate series (Okabe-Ito).
const HYBRID_KN1D_COLOR = "#0072B2"
const HYBRID_UEDGE_COLOR = "#E69F00"
const HYBRID_FATE_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
const HYBRID_MAP_CMAP = :inferno

"""
    representative_hybrid_runs(out) -> Vector{Pair{String,run}}

Four chords spread around the core: outboard midplane (max R at the LCFS),
top (max Z), inboard midplane (min R), and the chord next to the X-point
on the outboard side (last core chord).
"""
function representative_hybrid_runs(out)
    st = out.state
    isep = separatrix_row(st)
    R(run) = st.rm[1, isep, run.chord.ixj]
    Z(run) = st.zm[1, isep, run.chord.ixj]
    runs = out.runs
    picks = [
        "outboard midplane" => runs[argmax(R.(runs))],
        "top" => runs[argmax(Z.(runs))],
        "inboard midplane" => runs[argmin(R.(runs))],
        "near X-point" => runs[end],
    ]
    return picks
end

"""
    save_hybrid_profiles(out, path)

n_H and S_ion along four representative chords (KN1D vs UEDGE), against
distance from the wall. Dashed lines mark the LCFS and UEDGE's inner boundary.
"""
function save_hybrid_profiles(out, path::AbstractString)
    picks = representative_hybrid_runs(out)
    panels = Plots.Plot[]
    for (row, (field, ued, ylab)) in enumerate(((:nH, :na_ued, "atom density (m⁻³)"),
                                               (:Sion, :siz_ued, "ionization (m⁻³ s⁻¹)")))
        for (col, (name, run)) in enumerate(picks)
            ch, r = run.chord, run.result
            y = getfield(r, field)
            yu = getfield(ch, ued)
            p = plot(; yscale=:log10, xlabel=row == 2 ? "distance from wall (cm)" : "",
                     ylabel=col == 1 ? ylab : "", title=row == 1 ? "$name (ix $(ch.ix))" : "",
                     titlefontsize=9, guidefontsize=8, tickfontsize=7, legendfontsize=7,
                     legend=(row == 1 && col == 1) ? :bottomleft : false, grid=:y, gridalpha=0.25)
            ok = y .> 0
            plot!(p, 100 .* r.xH[ok], y[ok]; lw=2, color=HYBRID_KN1D_COLOR, label="KN1D")
            oku = yu .> 0
            plot!(p, 100 .* ch.x_ued[oku], yu[oku]; lw=2, ls=:solid, color=HYBRID_UEDGE_COLOR,
                  marker=:circle, ms=2.5, msw=0, label="UEDGE")
            vline!(p, [100 * ch.x_lcfs]; color=:gray30, ls=:dash, lw=1, label="LCFS")
            vline!(p, [100 * ch.x_uedge_end]; color=:gray60, ls=:dot, lw=1, label="UEDGE inner edge")
            vals = vcat(y[ok], yu[oku])
            lo, hi = extrema(vals)
            ylims!(p, (max(lo, hi * 1e-4), hi * 2))
            push!(panels, p)
        end
    end
    fig = plot(panels...; layout=(2, length(picks)), size=(1500, 650), left_margin=6Plots.mm,
               bottom_margin=5Plots.mm, plot_title="KN1D hybrid vs UEDGE: radial profiles", plot_titlefontsize=11)
    savefig(fig, path)
    return path
end

"""
    save_hybrid_poloidal_summary(out, path)

Per-chord LCFS comparisons and the fate of launched atoms, against poloidal index.
"""
function save_hybrid_poloidal_summary(out, path::AbstractString)
    m = out.metrics
    ix = [r.ix for r in m]
    common = (xlabel="poloidal index ix", guidefontsize=8, tickfontsize=7, legendfontsize=7,
              titlefontsize=9, grid=:y, gridalpha=0.25)

    xl = (minimum(ix) - 1, maximum(ix) + 1)
    p1 = plot(; ylabel="KN1D / UEDGE", title="At the LCFS (1 = agreement)", legend=:topright, xlims=xl, common...)
    hline!(p1, [1.0]; color=:gray50, ls=:dash, lw=1, label="")
    plot!(p1, ix, [r.lcfs_flux_ratio for r in m]; lw=2, marker=:circle, ms=3, msw=0,
          color=HYBRID_KN1D_COLOR, label="net atom flux into core")
    plot!(p1, ix, [r.nH_lcfs_ratio for r in m]; lw=2, marker=:diamond, ms=3, msw=0,
          color=HYBRID_UEDGE_COLOR, label="atom density")

    p2 = plot(; ylabel="net inward flux (m⁻² s⁻¹)", yscale=:log10, title="Net atom flux through the LCFS",
              legend=:topright, xlims=xl, common...)
    kn = [r.lcfs_flux_ratio * r.lcfs_flux_uedge for r in m]
    ue = [r.lcfs_flux_uedge for r in m]
    okk, oku = kn .> 0, ue .> 0
    plot!(p2, ix[okk], kn[okk]; lw=2, marker=:circle, ms=3, msw=0, color=HYBRID_KN1D_COLOR, label="KN1D")
    plot!(p2, ix[oku], ue[oku]; lw=2, marker=:circle, ms=3, msw=0, color=HYBRID_UEDGE_COLOR, label="UEDGE")
    plot!(p2, ix, [r.wall_flux for r in m]; lw=1, ls=:dash, color=:gray40, label="wall recycling (input)")

    p3 = plot(; ylabel="per wall-launched atom",
              title="Where atoms end up (per atom launched from the wall; the SOL source adds atoms, so sums can exceed 1)",
              legend=:outerright, ylims=(0, 1), xlims=xl, common...)
    for (k, (f, lab)) in enumerate(((:frac_back_to_wall, "back to wall"), (:frac_ion_sol, "ionized in SOL"),
                                    (:frac_ion_core, "ionized inside LCFS (UEDGE region)"),
                                    (:frac_ion_deep, "ionized deeper than UEDGE")))
        plot!(p3, ix, [getfield(r, f) for r in m]; lw=2, color=HYBRID_FATE_COLORS[k], label=lab)
    end

    fig = plot(p1, p2, p3; layout=(3, 1), size=(1000, 900), left_margin=6Plots.mm,
               plot_title="KN1D hybrid vs UEDGE: poloidal summary", plot_titlefontsize=11)
    savefig(fig, path)
    return path
end

"""
    save_hybrid_maps(out, path; sol_cm=4.0, core_cm=6.0, dz_mm=1.0)

Unrolled maps of the near-LCFS region: poloidal index (horizontal) against
distance from the LCFS (vertical, positive = into the core). Columns are KN1D,
UEDGE and KN1D/UEDGE; rows are atom density and ionization. Both codes are
sampled on the same depth grid (UEDGE log-interpolated between cell centres);
blank where a chord's UEDGE domain does not reach.
"""
function save_hybrid_maps(out, path::AbstractString; sol_cm::Real=4.0, core_cm::Real=6.0, dz_mm::Real=1.0)
    depth = collect(-sol_cm:(dz_mm / 10):core_cm)               # cm, + into the core
    ixs = [run.chord.ix for run in out.runs]
    F = Dict(k => fill(NaN, length(depth), length(ixs)) for k in (:nk, :nu, :sk, :su))
    for (j, run) in enumerate(out.runs)
        ch, r = run.chord, run.result
        xq = ch.x_lcfs .+ depth ./ 100
        inside = (xq .>= ch.x_ued[1]) .& (xq .<= ch.x_uedge_end)
        logi(xs, ys, q) = exp.(interp_1d(xs, log.(max.(ys, 1e-30)), q))
        F[:nk][inside, j] = interp_1d(r.xH, r.nH, xq[inside])
        F[:sk][inside, j] = interp_1d(r.xH, r.Sion, xq[inside])
        F[:nu][inside, j] = logi(ch.x_ued, ch.na_ued, xq[inside])
        F[:su][inside, j] = logi(ch.x_ued, ch.siz_ued, xq[inside])
    end
    lg(A) = map(v -> v > 0 ? log10(v) : NaN, A)
    qlim(A, B) = (q = filter(isfinite, vcat(vec(A), vec(B))); (quantile(q, 0.02), quantile(q, 0.995)))
    common = (xlabel="poloidal index ix", ylabel="depth inside LCFS (cm)", titlefontsize=9,
              guidefontsize=8, tickfontsize=7, yflip=true, framestyle=:box)
    function mapp(A, clim, cmap, title)
        p = heatmap(ixs, depth, A; clims=clim, c=cmap, title=title, colorbar_title="", common...)
        hline!(p, [0.0]; color=:cyan, lw=1.5, label="")
        return p
    end
    panels = Plots.Plot[]
    for (k, u, name, unit) in ((:nk, :nu, "atom density", "log₁₀ m⁻³"), (:sk, :su, "ionization", "log₁₀ m⁻³ s⁻¹"))
        A, B = lg(F[k]), lg(F[u])
        c = qlim(A, B)
        push!(panels, mapp(A, c, HYBRID_MAP_CMAP, "KN1D $name ($unit)"))
        push!(panels, mapp(B, c, HYBRID_MAP_CMAP, "UEDGE $name ($unit)"))
        push!(panels, mapp(A .- B, (-0.6, 0.6), :RdBu, "log₁₀ KN1D/UEDGE $name (0 = agree)"))
    end
    fig = plot(panels...; layout=(2, 3), size=(1500, 800), left_margin=5Plots.mm, bottom_margin=4Plots.mm,
               plot_title="KN1D hybrid vs UEDGE near the LCFS (cyan = LCFS; negative depth = SOL)",
               plot_titlefontsize=11)
    savefig(fig, path)
    return path
end

"""
    save_hybrid_figures(out, outdir; prefix)

Write the three hybrid figures to `outdir` and return their paths.
"""
function save_hybrid_figures(out, outdir::AbstractString; prefix::AbstractString="hybrid")
    mkpath(outdir)
    return [
        save_hybrid_maps(out, joinpath(outdir, "$(prefix)_maps.png")),
        save_hybrid_profiles(out, joinpath(outdir, "$(prefix)_profiles.png")),
        save_hybrid_poloidal_summary(out, joinpath(outdir, "$(prefix)_poloidal.png")),
    ]
end

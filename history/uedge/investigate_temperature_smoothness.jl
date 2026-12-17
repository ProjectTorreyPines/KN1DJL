using DelimitedFiles, Statistics, Plots

include("kn1d_uedge_solver.jl")

const OUTDIR = joinpath(@__DIR__)
const CORE_CSV = joinpath(OUTDIR, "full_core_sweep_results.csv")
const DOMAIN_CSV = joinpath(OUTDIR, "full_domain_sweep_results.csv")
const STATE_PATHS = (
    state1=joinpath(OUTDIR, "uedge_state.h5"),
    state2=joinpath(OUTDIR, "uedge_state_2.h5"),
)

Plots.default(fontfamily="Helvetica", titlefontsize=15, guidefontsize=13, tickfontsize=11, legendfontsize=10,
    linewidth=2.5, framestyle=:box, grid=true, gridalpha=0.25, background_color=:white, dpi=200)

raw1, h1 = readdlm(CORE_CSV, ','; header=true)
raw2, h2 = readdlm(DOMAIN_CSV, ','; header=true)
h1 = vec(h1)
h2 = vec(h2)
col1(n) = raw1[:, findfirst(==(n), h1)]
col2(n) = raw2[:, findfirst(==(n), h2)]

"""
    roughness(x, y)

Total variation of `y` per unit range of `x` (mean |dy| between consecutive
points, in eV per chord step) -- a simple, easily-interpreted "how jagged is
this curve" number, independent of the smooth trend it rides on.
"""
function roughness(y::Vector{Float64})::Float64
    return mean(abs.(diff(y)))
end

"""
    turning_points(y)

Number of local extrema (sign changes in the discrete derivative) -- an
amplitude-independent measure of how "wiggly" a curve is. A curve that rises
and falls once has ~1 turning point; a noisy curve flips direction almost
every step.
"""
function turning_points(y::Vector{Float64})::Int
    d = diff(y)
    s = sign.(d)
    return count(i -> s[i] != 0 && s[i + 1] != 0 && s[i] != s[i + 1], 1:(length(s) - 1))
end

println("=== Roughness of boundary temperature vs. UEDGE poloidal index (mean |T[i+1]-T[i]|, eV) ===")
for st in ("state1", "state2")
    m1 = String.(col1("state")) .== st
    m2 = String.(col2("state")) .== st
    ix1 = Int.(col1("ix0"))[m1]
    ix2 = Int.(col2("ix0"))[m2]
    order1 = sortperm(ix1)
    order2 = sortperm(ix2)
    T_A = Float64.(col1("T_derived"))[m1][order1]
    T_B = Float64.(col2("T_full_domain"))[m2][order2]

    state = load_uedge_state(STATE_PATHS[Symbol(st)])
    iy_sep = state.iysptrx + 1
    ta_raw = [state.ta[iy_sep, ix0 + 1] for ix0 in ix1[order1]]
    ti_raw = [state.ti[iy_sep, ix0 + 1] for ix0 in ix1[order1]]
    te_raw = [state.te[iy_sep, ix0 + 1] for ix0 in ix1[order1]]

    range_A = maximum(T_A) - minimum(T_A)
    range_B = maximum(T_B) - minimum(T_B)
    println("[$st]  ($(length(T_A)) chords)")
    println("  Method A (T_derived, = raw UEDGE ta at LCFS cell):")
    println("    range=", round(range_A; sigdigits=3), " eV  roughness=", round(roughness(T_A); sigdigits=3),
            " eV  normalized=", round(roughness(T_A) / range_A; sigdigits=3), "  turning points=", turning_points(T_A), "/", length(T_A) - 2)
    println("  Method B (T_full_domain, KN1D-emergent):")
    println("    range=", round(range_B; sigdigits=3), " eV  roughness=", round(roughness(T_B); sigdigits=3),
            " eV  normalized=", round(roughness(T_B) / range_B; sigdigits=3), "  turning points=", turning_points(T_B), "/", length(T_B) - 2)
    println("  raw UEDGE ta[iy_sep,:] (feeds Method A directly, max|T_A-ta_raw|=", round(maximum(abs.(T_A .- ta_raw)); sigdigits=3), "):")
    println("    roughness=", round(roughness(ta_raw); sigdigits=3), " eV  turning points=", turning_points(ta_raw), "/", length(ta_raw) - 2)
    println("  raw UEDGE ti[iy_sep,:] (ion temp, comparison):      roughness=", round(roughness(ti_raw); sigdigits=3), " eV  turning points=", turning_points(ti_raw), "/", length(ti_raw) - 2)
    println("  raw UEDGE te[iy_sep,:] (electron temp, comparison): roughness=", round(roughness(te_raw); sigdigits=3), " eV  turning points=", turning_points(te_raw), "/", length(te_raw) - 2)
    println()

    p1 = plot(ix1[order1], T_A; marker=:circle, ms=3, label="Method A (T_derived)", color=:steelblue,
        xlabel="UEDGE poloidal index", ylabel="temperature [eV]",
        title="$st: Method A == raw UEDGE ta at the LCFS cell")
    plot!(p1, ix1[order1], ta_raw; ls=:dash, lw=1.5, color=:black, label="raw state.ta[iy_sep,:]")
    p2 = plot(ix1[order1], ta_raw; marker=:circle, ms=3, label="ta (neutral temp, feeds Method A)", color=:steelblue,
        xlabel="UEDGE poloidal index", ylabel="temperature [eV]",
        title="$st: raw UEDGE fields at the LCFS cell, by species")
    plot!(p2, ix1[order1], ti_raw; marker=:circle, ms=3, label="ti (ion temp)", color=:seagreen)
    plot!(p2, ix1[order1], te_raw; marker=:circle, ms=3, label="te (electron temp)", color=:darkorange)

    fig = plot(p1, p2; layout=(1, 2), size=(1900, 750),
        left_margin=9*Plots.mm, right_margin=4*Plots.mm, top_margin=8*Plots.mm, bottom_margin=10*Plots.mm)
    outfile = joinpath(OUTDIR, "temperature_smoothness_$(st).png")
    savefig(fig, outfile)
    println("saved: ", outfile)
    println()
end

using Plots
using DelimitedFiles
using Statistics

const OUTDIR = joinpath(@__DIR__)
const CORE_CSV = joinpath(OUTDIR, "full_core_sweep_results.csv")
const DOMAIN_CSV = joinpath(OUTDIR, "full_domain_sweep_results.csv")

raw1, h1 = readdlm(CORE_CSV, ','; header=true)
raw2, h2 = readdlm(DOMAIN_CSV, ','; header=true)
h1 = vec(h1)
h2 = vec(h2)
col1(name) = raw1[:, findfirst(==(name), h1)]
col2(name) = raw2[:, findfirst(==(name), h2)]

state = String.(col1("state"))
ix0 = Float64.(col1("ix0"))
@assert state == String.(col2("state")) && ix0 == Float64.(col2("ix0")) "row order must match between the two sweep CSVs"

T_derived = Float64.(col1("T_derived"))
T_twostage = Float64.(col1("T_calibrated"))
T_fulldomain = Float64.(col2("T_full_domain"))

der_near = Float64.(col1("derived_e_nH_near"))
cla_near = Float64.(col1("classic_e_nH_near"))
two_near = Float64.(col1("calibrated_e_nH_near"))
fd_near = Float64.(col2("e_nH_near"))

der_whole = Float64.(col1("derived_e_nH"))
cla_whole = Float64.(col1("classic_e_nH"))
two_whole = Float64.(col1("calibrated_e_nH"))
fd_whole = Float64.(col2("e_nH"))

names4 = ["derived", "classic", "two-stage", "full-domain"]

for st in ("state1", "state2")
    mask = state .== st
    ix = ix0[mask]
    order = sortperm(ix)
    ix = ix[order]

    p1 = plot(ix, T_derived[mask][order]; lw=2.5, marker=:circle, ms=3, color=:steelblue,
        label="UEDGE-derived", xlabel="UEDGE poloidal index ix0", ylabel="boundary temperature [eV]",
        title="$st: full-domain vs. two-stage vs. UEDGE-derived T", legend=:topright)
    plot!(p1, ix, T_twostage[mask][order]; lw=2, ls=:dash, marker=:circle, ms=3, color=:seagreen, label="two-stage calibrated")
    plot!(p1, ix, T_fulldomain[mask][order]; lw=2.5, marker=:circle, ms=3, color=:purple, label="full-domain calibrated")

    p2 = plot(ix, der_near[mask][order]; lw=2, marker=:circle, ms=3, color=:steelblue,
        label="derived", xlabel="UEDGE poloidal index ix0", ylabel="RMS log10 error (n_H vs UEDGE na)",
        title="$st: near-boundary accuracy, four candidates", legend=:topright)
    plot!(p2, ix, cla_near[mask][order]; lw=2, marker=:circle, ms=3, color=:darkorange, label="classic 3 eV")
    plot!(p2, ix, two_near[mask][order]; lw=2, ls=:dash, marker=:circle, ms=3, color=:seagreen, label="two-stage")
    plot!(p2, ix, fd_near[mask][order]; lw=2.5, marker=:circle, ms=3, color=:purple, label="full-domain")

    p3 = plot(ix, der_whole[mask][order]; lw=2, marker=:circle, ms=3, color=:steelblue,
        label="derived", xlabel="UEDGE poloidal index ix0", ylabel="RMS log10 error (n_H vs UEDGE na)",
        title="$st: whole-profile accuracy, four candidates", legend=:topright)
    plot!(p3, ix, cla_whole[mask][order]; lw=2, marker=:circle, ms=3, color=:darkorange, label="classic 3 eV")
    plot!(p3, ix, two_whole[mask][order]; lw=2, ls=:dash, marker=:circle, ms=3, color=:seagreen, label="two-stage")
    plot!(p3, ix, fd_whole[mask][order]; lw=2.5, marker=:circle, ms=3, color=:purple, label="full-domain")

    idxs = findall(mask)
    near_winner = [names4[argmin([der_near[i], cla_near[i], two_near[i], fd_near[i]])] for i in idxs]
    whole_winner = [names4[argmin([der_whole[i], cla_whole[i], two_whole[i], fd_whole[i]])] for i in idxs]
    n = length(idxs)
    near_counts = [count(==(nm), near_winner) for nm in names4]
    whole_counts = [count(==(nm), whole_winner) for nm in names4]

    group_centers = 1:length(names4)
    p4 = bar(
        group_centers .- 0.2, near_counts;
        bar_width=0.4, label="near-boundary wins",
        color=:goldenrod, ylabel="chords won (of $n)",
        title="$st: outright winner counts, all four candidates",
        xticks=(group_centers, names4), xrotation=10, legend=:topright,
    )
    bar!(p4, group_centers .+ 0.2, whole_counts;
        bar_width=0.4, label="whole-profile wins", color=:slategray)

    fig = plot(p1, p2, p3, p4; layout=(2, 2), size=(1650, 1150),
        left_margin=9 * Plots.mm, right_margin=8 * Plots.mm, top_margin=6 * Plots.mm, bottom_margin=10 * Plots.mm,
        plot_title="$st: full-domain GaugeH2 calibration vs. two-stage vs. UEDGE-derived ($n chords)")
    outfile = joinpath(OUTDIR, "full_domain_sweep_summary_$(st).png")
    savefig(fig, outfile)
    println("saved: ", outfile)

    ratio = T_fulldomain[mask] ./ T_derived[mask]
    println("$st: T_full_domain/T_derived ratio mean=", round(mean(ratio); digits=3),
            " min=", round(minimum(ratio); digits=3), " max=", round(maximum(ratio); digits=3))
    println("$st: near-boundary winners: ", collect(zip(names4, near_counts)))
    println("$st: whole-profile winners: ", collect(zip(names4, whole_counts)))
    println()
end

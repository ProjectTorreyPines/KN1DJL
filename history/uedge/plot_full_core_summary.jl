using Plots
using DelimitedFiles

const OUTDIR = joinpath(@__DIR__)
const CSV_PATH = joinpath(OUTDIR, "full_core_sweep_results.csv")

raw, header = readdlm(CSV_PATH, ','; header=true)
header = vec(header)
col(name) = raw[:, findfirst(==(name), header)]

state = String.(col("state"))
ix0 = Float64.(col("ix0"))
T_derived = Float64.(col("T_derived"))
T_calibrated = Float64.(col("T_calibrated"))
cal_e_nH_near = Float64.(col("calibrated_e_nH_near"))
der_e_nH_near = Float64.(col("derived_e_nH_near"))
cla_e_nH_near = Float64.(col("classic_e_nH_near"))
cal_e_nH = Float64.(col("calibrated_e_nH"))
der_e_nH = Float64.(col("derived_e_nH"))
cla_e_nH = Float64.(col("classic_e_nH"))

for st in ("state1", "state2")
    mask = state .== st
    ix = ix0[mask]
    order = sortperm(ix)
    ix = ix[order]

    p1 = plot(ix, T_derived[mask][order]; lw=2.5, marker=:circle, ms=3, color=:steelblue,
        label="UEDGE-derived", xlabel="UEDGE poloidal index ix0", ylabel="boundary temperature [eV]",
        title="$st: calibrated vs. UEDGE-derived boundary temperature across the core", legend=:topright)
    plot!(p1, ix, T_calibrated[mask][order]; lw=2.5, marker=:circle, ms=3, color=:seagreen, label="two-stage calibrated")
    hline!(p1, [3.0]; ls=:dash, color=:darkorange, label="classic 3 eV")

    p2 = plot(ix, der_e_nH_near[mask][order]; lw=2.5, marker=:circle, ms=3, color=:steelblue,
        label="UEDGE-derived", xlabel="UEDGE poloidal index ix0", ylabel="RMS log10 error (n_H vs UEDGE na)",
        title="$st: near-boundary accuracy across the core (x<=0.015 m)", legend=:topright)
    plot!(p2, ix, cal_e_nH_near[mask][order]; lw=2.5, marker=:circle, ms=3, color=:seagreen, label="two-stage calibrated")
    plot!(p2, ix, cla_e_nH_near[mask][order]; lw=2.5, marker=:circle, ms=3, color=:darkorange, label="classic 3 eV")

    p3 = plot(ix, der_e_nH[mask][order]; lw=2.5, marker=:circle, ms=3, color=:steelblue,
        label="UEDGE-derived", xlabel="UEDGE poloidal index ix0", ylabel="RMS log10 error (n_H vs UEDGE na)",
        title="$st: whole-profile accuracy across the core", legend=:topright)
    plot!(p3, ix, cal_e_nH[mask][order]; lw=2.5, marker=:circle, ms=3, color=:seagreen, label="two-stage calibrated")
    plot!(p3, ix, cla_e_nH[mask][order]; lw=2.5, marker=:circle, ms=3, color=:darkorange, label="classic 3 eV")

    n_chords = count(mask)
    n_near_wins = count(cal_e_nH_near[mask] .< der_e_nH_near[mask])
    n_whole_wins = count(cal_e_nH[mask] .< der_e_nH[mask])
    n_beats_classic_near = count(cal_e_nH_near[mask] .< cla_e_nH_near[mask])
    p4 = bar(["near-boundary\nvs UEDGE-derived", "whole-profile\nvs UEDGE-derived", "near-boundary\nvs classic 3eV"],
        [n_near_wins / n_chords, n_whole_wins / n_chords, n_beats_classic_near / n_chords];
        color=[:seagreen, :seagreen, :seagreen], legend=false, ylim=(0, 1),
        ylabel="fraction of $n_chords chords where calibrated wins",
        title="$st: calibrated method win rate across the full core")

    fig = plot(p1, p2, p3, p4; layout=(2, 2), size=(1650, 1150),
        left_margin=9 * Plots.mm, right_margin=8 * Plots.mm, top_margin=6 * Plots.mm, bottom_margin=10 * Plots.mm,
        plot_title="$st: full-core validation of the GaugeH2 calibration method ($n_chords chords)")
    outfile = joinpath(OUTDIR, "full_core_sweep_summary_$(st).png")
    savefig(fig, outfile)
    println("saved: ", outfile)
    println("$st: calibrated beats UEDGE-derived near-boundary in $n_near_wins/$n_chords chords, whole-profile in $n_whole_wins/$n_chords, beats classic-3eV near-boundary in $n_beats_classic_near/$n_chords")
end

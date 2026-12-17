using Plots

include("plot_full_kn1d_boundary_calibration.jl")

const OUTDIR = joinpath(@__DIR__)
const STATE_PATHS = (
    state1=joinpath(OUTDIR, "uedge_state.h5"),
    state2=joinpath(OUTDIR, "uedge_state_2.h5"),
)
const CFG = joinpath(OUTDIR, "..", "kn1d_lite_test_config.json")
const IX0 = 31

Plots.default(fontfamily="Helvetica", titlefontsize=15, guidefontsize=13, tickfontsize=11, legendfontsize=11,
    linewidth=2.5, framestyle=:box, grid=true, gridalpha=0.25, background_color=:white, dpi=200)

results = [
    (label=label, cal=calibrate_gauge_h2(load_uedge_state(path), IX0, CFG))
    for (label, path) in (("State 1", STATE_PATHS.state1), ("State 2", STATE_PATHS.state2))
]

all_g = vcat([[r.GaugeH2 for r in res.cal.scan_results] for res in results]...)
all_nH = vcat(
    [[r.nH for r in res.cal.scan_results] for res in results]...,
    [res.cal.prof.na_sep for res in results],
)
xpad = (log10(maximum(all_g)) - log10(minimum(all_g))) * 0.08
ypad = (log10(maximum(all_nH)) - log10(minimum(all_nH))) * 0.08
shared_xlims = (10.0^(log10(minimum(all_g)) - xpad), 10.0^(log10(maximum(all_g)) + xpad))
shared_ylims = (10.0^(log10(minimum(all_nH)) - ypad), 10.0^(log10(maximum(all_nH)) + ypad))

fig = plot(
    xscale=:log10, yscale=:log10,
    xlims=shared_xlims, ylims=shared_ylims,
    xlabel="GaugeH2 (molecular wall pressure) [mtorr]", ylabel="density at LCFS [m^-3]",
    title="Sensitivity: Method B's prediction depends strongly on the tuned wall pressure",
    legend=:outertopright, size=(1400, 800),
    left_margin=9*Plots.mm, right_margin=4*Plots.mm, top_margin=6*Plots.mm, bottom_margin=10*Plots.mm,
)
for (res, color) in zip(results, (:steelblue, :darkorange))
    g = [r.GaugeH2 for r in res.cal.scan_results]
    nH = [r.nH for r in res.cal.scan_results]
    plot!(fig, g, nH; marker=:circle, ms=6, color=color, label="$(res.label): KN1D n_H(LCFS)")
    hline!(fig, [res.cal.prof.na_sep]; color=color, ls=:dash, lw=2, label="$(res.label): UEDGE na target")
    scatter!(
        fig, [res.cal.calibrated.GaugeH2], [res.cal.calibrated.nH];
        ms=9, color=color, markerstrokecolor=:black, markerstrokewidth=1.5,
        label="$(res.label): calibrated match (GaugeH2=$(round(res.cal.calibrated.GaugeH2; sigdigits=3)))",
    )
end

outfile = joinpath(OUTDIR, "sensitivity_gauge_h2_shared_axes_ix$(IX0).png")
savefig(fig, outfile)
println("saved: ", outfile)

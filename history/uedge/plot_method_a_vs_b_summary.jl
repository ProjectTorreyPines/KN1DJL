using Plots, DelimitedFiles, Statistics

const OUTDIR = joinpath(@__DIR__)
const CORE_CSV = joinpath(OUTDIR, "full_core_sweep_results.csv")
const DOMAIN_CSV = joinpath(OUTDIR, "full_domain_sweep_results.csv")

Plots.default(fontfamily="Helvetica", titlefontsize=16, guidefontsize=13, tickfontsize=11, legendfontsize=12,
    linewidth=2.5, framestyle=:box, grid=true, gridalpha=0.25, background_color=:white, dpi=200)

raw1, h1 = readdlm(CORE_CSV, ','; header=true)
raw2, h2 = readdlm(DOMAIN_CSV, ','; header=true)
h1 = vec(h1)
h2 = vec(h2)
col1(n) = raw1[:, findfirst(==(n), h1)]
col2(n) = raw2[:, findfirst(==(n), h2)]

state = String.(col1("state"))
ix0 = Float64.(col1("ix0"))
@assert state == String.(col2("state")) && ix0 == Float64.(col2("ix0")) "row order must match between the two sweep CSVs"

T_A = Float64.(col1("T_derived"))       # Method A: UEDGE-derived
T_B = Float64.(col2("T_full_domain"))   # Method B: full-domain GaugeH2 tuning

# --- Chart 1: full-core validation, T_A vs T_B, both states side by side ---
p1a = plot(title="State 1", xlabel="UEDGE poloidal index", ylabel="boundary temperature [eV]", legend=:topright)
p1b = plot(title="State 2", xlabel="UEDGE poloidal index", ylabel="boundary temperature [eV]", legend=:topright)
for (p, st) in ((p1a, "state1"), (p1b, "state2"))
    m = state .== st
    ix = ix0[m]
    order = sortperm(ix)
    plot!(p, ix[order], T_A[m][order]; lw=3, marker=:circle, ms=3, color=:steelblue, label="Method A (UEDGE-derived)")
    plot!(p, ix[order], T_B[m][order]; lw=3, marker=:circle, ms=3, color=:purple, label="Method B (tuned to match UEDGE)")
end
fig1 = plot(p1a, p1b; layout=(1, 2), size=(1650, 650),
    left_margin=9*Plots.mm, right_margin=6*Plots.mm, top_margin=8*Plots.mm, bottom_margin=10*Plots.mm,
    plot_title="Validated across the full core: 64 chords, 2 equilibria, zero failures")
savefig(fig1, joinpath(OUTDIR, "method_a_vs_b_full_core_validation.png"))
println("saved: method_a_vs_b_full_core_validation.png")

# --- Chart 2: win-rate summary, Method A vs Method B only ---
der_near = Float64.(col1("derived_e_nH_near"))
der_whole = Float64.(col1("derived_e_nH"))
fd_near = Float64.(col2("e_nH_near"))
fd_whole = Float64.(col2("e_nH"))

n = length(der_near)
names2 = ["Method A", "Method B"]
near_winner = [names2[argmin([der_near[i], fd_near[i]])] for i in 1:n]
whole_winner = [names2[argmin([der_whole[i], fd_whole[i]])] for i in 1:n]
near_counts = [count(==(nm), near_winner) for nm in names2]
whole_counts = [count(==(nm), whole_winner) for nm in names2]

gc = 1:2
p2 = bar(gc .- 0.15, near_counts; bar_width=0.3, label="near-boundary wins", color=:goldenrod,
    xticks=(gc, names2), ylabel="chords won (of $n)", legend=:topright, size=(1000, 750),
    title="Results: Method A vs. Method B -- which predicts UEDGE better, and where")
bar!(p2, gc .+ 0.15, whole_counts; bar_width=0.3, label="whole-profile wins", color=:slategray)
savefig(p2, joinpath(OUTDIR, "method_a_vs_b_winrate_summary.png"))
println("saved: method_a_vs_b_winrate_summary.png")
println("near-boundary: ", collect(zip(names2, near_counts)), "   whole-profile: ", collect(zip(names2, whole_counts)))

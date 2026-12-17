using Plots

include("kn1d_uedge_solver.jl")

const OUTDIR = joinpath(@__DIR__)
const STATE_PATHS = (
    state1=joinpath(OUTDIR, "uedge_state.h5"),
    state2=joinpath(OUTDIR, "uedge_state_2.h5"),
)
const NE_SCALES = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]

Plots.default(fontfamily="Helvetica", titlefontsize=15, guidefontsize=13, tickfontsize=11, legendfontsize=11,
    linewidth=2.5, framestyle=:box, grid=true, gridalpha=0.25, background_color=:white, dpi=200)

"""
    ne_sensitivity(state_path; target_z=1.6)

Rerun KN1D_lite on a single outer-midplane chord with the UEDGE electron
density profile scaled by each factor in `NE_SCALES`, holding Ti/Te/vxi and
the incident neutral boundary condition fixed. KN1D's incident_n0 boundary
condition is applied at x=0 (the separatrix), so nH there is pinned by the
wall flux almost independent of ne. The quantity that actually reflects ne's
effect on neutral penetration is nH at the deepest (innermost, most-attenuated)
point of the chord, x=x[end] -- that's what's tracked here.
"""
function ne_sensitivity(state_path::AbstractString; target_z::Real=1.6)
    state = load_uedge_state(state_path)
    inputs = uedge_to_kn1d_lite_inputs(state; target_z=target_z, density_field=:ne)

    nH_core = Float64[]
    for scale in NE_SCALES
        result = kn1d_lite(
            inputs.x,
            inputs.mu,
            inputs.Ti,
            inputs.Te,
            inputs.n .* scale,
            inputs.vxi,
            inputs.incident_n0;
            boundary_temperature_eV=inputs.incident_temperature_eV,
            boundary_shift_ms=inputs.incident_drift_velocity_ms,
        )
        push!(nH_core, result.nH[end])
    end

    ne_core_baseline = inputs.n[end]
    uedge_na_target = state.na[inputs.y_indices[end], inputs.ix]
    core_depth_m = inputs.x[end]
    return (
        ne_values=NE_SCALES .* ne_core_baseline,
        nH_core=nH_core,
        ne_baseline=ne_core_baseline,
        uedge_na_target=uedge_na_target,
        core_depth_m=core_depth_m,
    )
end

results = (state1=ne_sensitivity(STATE_PATHS.state1), state2=ne_sensitivity(STATE_PATHS.state2))

function _sensitivity_panel(st, title; kwargs...)
    baseline_idx = findfirst(==(1.0), NE_SCALES)
    p = plot(
        st.ne_values, st.nH_core;
        xscale=:log10, yscale=:log10,
        marker=:circle, ms=6, color=:steelblue,
        label="KN1D n_H (deepest core point)",
        xlabel="assumed n_e at that point [m^-3]", ylabel="n_H [m^-3]",
        title=title,
        legend=:topleft,
        kwargs...,
    )
    hline!(p, [st.uedge_na_target]; color=:black, ls=:dash, lw=2, label="UEDGE na target")
    scatter!(
        p, [st.ne_values[baseline_idx]], [st.nH_core[baseline_idx]];
        ms=9, color=:red, markerstrokecolor=:black, markerstrokewidth=1,
        label="measured n_e (baseline)",
    )
    return p
end

baseline_idx = findfirst(==(1.0), NE_SCALES)
all_ne = vcat(results.state1.ne_values, results.state2.ne_values)
all_nH = vcat(results.state1.nH_core, results.state2.nH_core, [results.state1.uedge_na_target, results.state2.uedge_na_target])
xpad = (log10(maximum(all_ne)) - log10(minimum(all_ne))) * 0.08
ypad = (log10(maximum(all_nH)) - log10(minimum(all_nH))) * 0.08
shared_xlims = (10.0^(log10(minimum(all_ne)) - xpad), 10.0^(log10(maximum(all_ne)) + xpad))
shared_ylims = (10.0^(log10(minimum(all_nH)) - ypad), 10.0^(log10(maximum(all_nH)) + ypad))

fig = plot(
    xscale=:log10, yscale=:log10,
    xlims=shared_xlims, ylims=shared_ylims,
    xlabel="assumed n_e at deepest core point [m^-3]", ylabel="n_H at deepest core point [m^-3]",
    title="Sensitivity: KN1D core neutral density prediction vs. assumed electron density",
    legend=:outertopright, size=(1400, 800),
    left_margin=9*Plots.mm, right_margin=4*Plots.mm, top_margin=6*Plots.mm, bottom_margin=10*Plots.mm,
)
for (st, label, color) in ((results.state1, "State 1", :steelblue), (results.state2, "State 2", :darkorange))
    plot!(fig, st.ne_values, st.nH_core; marker=:circle, ms=6, color=color, label="$label: KN1D n_H")
    hline!(fig, [st.uedge_na_target]; color=color, ls=:dash, lw=2, label="$label: UEDGE na target")
    scatter!(
        fig, [st.ne_values[baseline_idx]], [st.nH_core[baseline_idx]];
        ms=9, color=color, markerstrokecolor=:black, markerstrokewidth=1.5,
        label="$label: measured n_e (baseline)",
    )
end
outfile = joinpath(OUTDIR, "sensitivity_electron_density_combined.png")
savefig(fig, outfile)
println("saved: ", outfile)

for (st, name) in ((results.state1, "state1"), (results.state2, "state2"))
    p = _sensitivity_panel(st, "Sensitivity of core n_H to n_e (depth = $(round(st.core_depth_m; digits=3)) m)"; size=(1000, 750))
    single_outfile = joinpath(OUTDIR, "sensitivity_electron_density_$(name).png")
    savefig(p, single_outfile)
    println("saved: ", single_outfile)
end

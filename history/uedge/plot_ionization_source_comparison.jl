using Plots
using KN1DJl

include(joinpath(@__DIR__, "kn1d_uedge_solver.jl"))

"""
    save_ionization_source_comparison(state_path; outfile, poloidal_sweeps=3, kwargs...)

Compare KN1D's kinetic ionization source (Sion) against UEDGE's own fluid
ionization source (`siz`) over the full closed-flux core, both uncoupled
(each chord solved in isolation) and coupled (poloidal source/sink sweep).

Produces a 4-panel figure:
  1. Poloidal profile of Sion vs siz at the separatrix
  2. Radial profile at an X-point-adjacent chord
  3. Radial profile at an outboard-midplane-like chord
  4. log10(KN1D Sion / UEDGE siz) over the full (ix, iy) grid, coupled case

UEDGE's `siz` is the ionization *sink* term in the neutral continuity
equation, so it is stored uniformly negative; `abs.(siz)` is compared against
KN1D's Sion, which is a positive rate.

Saves alongside `outfile` the underlying arrays are not persisted -- rerun to
regenerate.
"""
function save_ionization_source_comparison(
    state_path::AbstractString;
    outfile::AbstractString,
    poloidal_sweeps::Integer=3,
    incident_boundary::Symbol=:moment_flux,
    truncate::Real=1.0e-2,
    max_gen::Integer=15,
    config_path::AbstractString=joinpath(@__DIR__, "..", "kn1d_lite_test_config.json"),
    xpt_chord_ix::Union{Nothing,Integer}=nothing,
    mid_chord_ix::Union{Nothing,Integer}=nothing,
    uedge_kwargs...,
)::String
    println("Running uncoupled chords...")
    uncoupled = run_uedge_kn1d_lite_chords(
        state_path;
        incident_boundary=incident_boundary,
        truncate=truncate,
        max_gen=max_gen,
        config_path=config_path,
        uedge_kwargs...,
    )
    println("Running coupled poloidal sweep ($(poloidal_sweeps) sweeps)...")
    coupled = run_uedge_kn1d_lite_chords_coupled(
        state_path;
        poloidal_sweeps=poloidal_sweeps,
        incident_boundary=incident_boundary,
        truncate=truncate,
        max_gen=max_gen,
        config_path=config_path,
        uedge_kwargs...,
    )

    state = coupled.state
    grid_u = uncoupled.filled_grid
    grid_c = coupled.filled_grid
    iy_sep = state.iysptrx + 1
    chord_ixs = coupled.grid.chord_ixs

    xpt_ix = xpt_chord_ix === nothing ? chord_ixs[argmin(abs.(chord_ixs .- (state.ixpt1 + 3)))] : Int(xpt_chord_ix)
    mid_ix = mid_chord_ix === nothing ? chord_ixs[argmin(abs.(chord_ixs .- round(Int, (state.ixpt1 + state.ixpt2) / 2)))] : Int(mid_chord_ix)

    # UEDGE stores siz as the neutral-equation sink (uniformly negative);
    # compare magnitudes against KN1D's positive Sion.
    siz_abs = abs.(state.siz)

    # --- Panel 1: poloidal profile at the separatrix -------------------------
    ix_axis = collect(0:(size(state.te, 2) - 1))
    siz_sep = siz_abs[iy_sep, :]
    sion_u_sep = grid_u.Sion[iy_sep, :]
    sion_c_sep = grid_c.Sion[iy_sep, :]

    p1 = plot(
        xlabel="UEDGE ix", ylabel="ionization source [m^-3 s^-1]",
        title="Separatrix (iy=$(state.iysptrx)) poloidal profile",
        yscale=:log10, legend=:topright,
    )
    plot!(p1, ix_axis, max.(siz_sep, 1.0), lw=2.5, color=:black, label="UEDGE siz")
    plot!(p1, ix_axis, max.(sion_u_sep, 1.0), lw=2, ls=:dash, color=:firebrick, label="KN1D Sion (uncoupled)")
    plot!(p1, ix_axis, max.(sion_c_sep, 1.0), lw=2, color=:steelblue, label="KN1D Sion (coupled)")
    vline!(p1, [state.ixpt1, state.ixpt2]; color=:lime, alpha=0.6, lw=1.5, ls=:dot, label="X-point legs")

    # --- Panels 2 & 3: radial profiles at two representative chords ----------
    function radial_panel(ix::Int, title::AbstractString)
        chord_idx = findfirst(==(ix), chord_ixs)
        y_indices = chord_idx === nothing ? findall(isfinite, siz_abs[:, ix]) : coupled.grid.chord_y_indices[chord_idx]
        uc_item = uncoupled.chords[findfirst(item -> item.inputs.ix == ix, uncoupled.chords)]
        c_item = coupled.chords[findfirst(item -> item.inputs.ix == ix, coupled.chords)]
        map_x = uc_item.inputs.map_x
        siz_col = siz_abs[y_indices, ix]

        p = plot(
            xlabel="x inward from separatrix [m]", ylabel="ionization source [m^-3 s^-1]",
            title=title, yscale=:log10, legend=:topright,
        )
        plot!(p, map_x, max.(siz_col, 1.0), lw=2.5, color=:black, label="UEDGE siz", marker=:circle, ms=3)
        mask_u = isfinite.(uc_item.result.Sion) .& (uc_item.result.Sion .> 0.0)
        mask_c = isfinite.(c_item.result.Sion) .& (c_item.result.Sion .> 0.0)
        plot!(p, uc_item.result.xH[mask_u], uc_item.result.Sion[mask_u], lw=2, ls=:dash, color=:firebrick, label="KN1D (uncoupled)")
        plot!(p, c_item.result.xH[mask_c], c_item.result.Sion[mask_c], lw=2, color=:steelblue, label="KN1D (coupled)")
        return p
    end

    p2 = radial_panel(xpt_ix, "X-point-adjacent chord (ix=$(xpt_ix - 1))")
    p3 = radial_panel(mid_ix, "Interior chord (ix=$(mid_ix - 1))")

    # --- Panel 4: full-grid log10 ratio, coupled KN1D / UEDGE ----------------
    ratio = fill(NaN, size(grid_c.Sion))
    mask = isfinite.(grid_c.Sion) .& isfinite.(siz_abs) .& (grid_c.Sion .> 0.0) .& (siz_abs .> 0.0)
    ratio[mask] = log10.(grid_c.Sion[mask] ./ siz_abs[mask])
    clim = maximum(abs, ratio[isfinite.(ratio)]; init=1.0)
    iy_axis = collect(0:(size(state.te, 1) - 1))

    p4 = contourf(
        ix_axis, iy_axis, ratio;
        xlabel="UEDGE ix", ylabel="UEDGE iy",
        title="log10(KN1D Sion / UEDGE siz), coupled",
        colorbar_title="log10 ratio",
        color=:balance, clim=(-clim, clim),
        fill=true,
    )
    hline!(p4, [state.iysptrx]; color=:cyan, lw=2, label="separatrix")
    vline!(p4, [state.ixpt1, state.ixpt2]; color=:lime, lw=1.5, ls=:dash, label="X-point legs")

    fig = plot(
        p1, p2, p3, p4;
        layout=(2, 2), size=(1650, 1150),
        left_margin=9 * Plots.mm, right_margin=12 * Plots.mm,
        top_margin=6 * Plots.mm, bottom_margin=9 * Plots.mm,
    )
    savefig(fig, outfile)
    return outfile
end

if abspath(PROGRAM_FILE) == @__FILE__
    state_file = get(ARGS, 1, "uedge_state.h5")
    outfile = get(ARGS, 2, joinpath(@__DIR__, "ionization_source_comparison.png"))
    state_path = joinpath(@__DIR__, state_file)
    saved = save_ionization_source_comparison(state_path; outfile=outfile)
    println(saved)
end

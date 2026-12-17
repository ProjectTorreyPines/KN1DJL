using Plots
using KN1DJl

include(joinpath(@__DIR__, "kn1d_uedge_solver.jl"))

"""
    save_neutral_density_comparison(state_path; outfile, poloidal_sweeps=3, kwargs...)

Compare KN1D's kinetic neutral density (nH) against UEDGE's own fluid neutral
density (`na`) over the full closed-flux core, both uncoupled (each chord
solved in isolation) and coupled (poloidal source/sink sweep).

Motivation: KN1D and UEDGE agree well on the ionization source (Sion vs siz)
away from the X-point, but diverge near it. Since Sion = ne*nH*<sigma v>, and
ne/<sigma v> are shared/well-behaved, a residual Sion mismatch traces back to
nH itself -- specifically, whether KN1D's kinetic neutral density decays at a
different rate near the LCFS than UEDGE's fluid na. This plot isolates that
question directly, independent of the poloidal-coupling D_pol question.

Produces a 4-panel figure:
  1. Poloidal profile of nH vs na at the separatrix
  2. Radial profile at an X-point-adjacent chord, with e-folding length fits
  3. Radial profile at an interior chord, with e-folding length fits
  4. log10(KN1D nH / UEDGE na) over the full (ix, iy) grid, coupled case
"""
function save_neutral_density_comparison(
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

    # --- Panel 1: poloidal profile at the separatrix -------------------------
    ix_axis = collect(0:(size(state.te, 2) - 1))
    na_sep = state.na[iy_sep, :]
    nh_u_sep = grid_u.nH[iy_sep, :]
    nh_c_sep = grid_c.nH[iy_sep, :]

    p1 = plot(
        xlabel="UEDGE ix", ylabel="neutral density [m^-3]",
        title="Separatrix (iy=$(state.iysptrx)) poloidal profile",
        yscale=:log10, legend=:topright,
    )
    plot!(p1, ix_axis, max.(na_sep, 1.0), lw=2.5, color=:black, label="UEDGE na")
    plot!(p1, ix_axis, max.(nh_u_sep, 1.0), lw=2, ls=:dash, color=:firebrick, label="KN1D nH (uncoupled)")
    plot!(p1, ix_axis, max.(nh_c_sep, 1.0), lw=2, color=:steelblue, label="KN1D nH (coupled)")
    vline!(p1, [state.ixpt1, state.ixpt2]; color=:lime, alpha=0.6, lw=1.5, ls=:dot, label="X-point legs")

    # e-folding length from the first few points: fit log(n) ~ -x/lambda
    function efold_length(x::AbstractVector{<:Real}, n::AbstractVector{<:Real}; npts::Integer=4)
        k = min(npts, length(x))
        k >= 2 || return NaN
        xs = Float64.(x[1:k])
        ys = log.(max.(Float64.(n[1:k]), 1.0))
        xbar = sum(xs) / k
        ybar = sum(ys) / k
        num = sum((xs .- xbar) .* (ys .- ybar))
        den = sum((xs .- xbar) .^ 2)
        den > 0.0 || return NaN
        slope = num / den
        return slope < 0.0 ? -1.0 / slope : NaN
    end

    # --- Panels 2 & 3: radial profiles at two representative chords ----------
    function radial_panel(ix::Int, title::AbstractString)
        chord_idx = findfirst(==(ix), chord_ixs)
        y_indices = chord_idx === nothing ? findall(isfinite, state.na[:, ix]) : coupled.grid.chord_y_indices[chord_idx]
        uc_item = uncoupled.chords[findfirst(item -> item.inputs.ix == ix, uncoupled.chords)]
        c_item = coupled.chords[findfirst(item -> item.inputs.ix == ix, coupled.chords)]
        map_x = uc_item.inputs.map_x
        na_col = state.na[y_indices, ix]

        mask_u = isfinite.(uc_item.result.nH) .& (uc_item.result.nH .> 0.0)
        mask_c = isfinite.(c_item.result.nH) .& (c_item.result.nH .> 0.0)
        lambda_kn1d = efold_length(c_item.result.xH[mask_c], c_item.result.nH[mask_c])
        lambda_uedge = efold_length(map_x, na_col)
        subtitle = "e-fold: KN1D=$(round(lambda_kn1d*100; sigdigits=3)) cm, UEDGE=$(round(lambda_uedge*100; sigdigits=3)) cm"

        p = plot(
            xlabel="x inward from separatrix [m]", ylabel="neutral density [m^-3]",
            title="$(title)\n$(subtitle)", titlefontsize=10, yscale=:log10, legend=:topright,
        )
        plot!(p, map_x, max.(na_col, 1.0), lw=2.5, color=:black, label="UEDGE na", marker=:circle, ms=3)
        plot!(p, uc_item.result.xH[mask_u], uc_item.result.nH[mask_u], lw=2, ls=:dash, color=:firebrick, label="KN1D (uncoupled)")
        plot!(p, c_item.result.xH[mask_c], c_item.result.nH[mask_c], lw=2, color=:steelblue, label="KN1D (coupled)")

        return p, lambda_kn1d, lambda_uedge
    end

    p2, lam_kn1d_xpt, lam_uedge_xpt = radial_panel(xpt_ix, "X-point-adjacent chord (ix=$(xpt_ix - 1))")
    p3, lam_kn1d_mid, lam_uedge_mid = radial_panel(mid_ix, "Interior chord (ix=$(mid_ix - 1))")

    println("  X-point-adjacent (ix=$(xpt_ix-1)): KN1D e-fold = $(round(lam_kn1d_xpt*100; sigdigits=3)) cm, UEDGE e-fold = $(round(lam_uedge_xpt*100; sigdigits=3)) cm")
    println("  Interior (ix=$(mid_ix-1)): KN1D e-fold = $(round(lam_kn1d_mid*100; sigdigits=3)) cm, UEDGE e-fold = $(round(lam_uedge_mid*100; sigdigits=3)) cm")

    # --- Panel 4: full-grid log10 ratio, coupled KN1D / UEDGE ----------------
    ratio = fill(NaN, size(grid_c.nH))
    mask = isfinite.(grid_c.nH) .& isfinite.(state.na) .& (grid_c.nH .> 0.0) .& (state.na .> 0.0)
    ratio[mask] = log10.(grid_c.nH[mask] ./ state.na[mask])
    clim = maximum(abs, ratio[isfinite.(ratio)]; init=1.0)
    iy_axis = collect(0:(size(state.te, 1) - 1))

    p4 = contourf(
        ix_axis, iy_axis, ratio;
        xlabel="UEDGE ix", ylabel="UEDGE iy",
        title="log10(KN1D nH / UEDGE na), coupled",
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
    outfile = get(ARGS, 2, joinpath(@__DIR__, "neutral_density_comparison.png"))
    state_path = joinpath(@__DIR__, state_file)
    saved = save_neutral_density_comparison(state_path; outfile=outfile)
    println(saved)
end

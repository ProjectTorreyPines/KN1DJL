using KN1DJl

include("uedge_kn1d_mesh.jl")

"""
    _kn1d_lite_boundary_kwargs(inputs, energies_eV)

Boundary-condition keyword arguments for `prepare_kn1d_lite`/`kn1d_lite`. By
default, builds a physical shifted half-Maxwellian at the UEDGE-derived
neutral temperature/drift velocity (matching how the full kn1d.jl driver
builds its wall boundary condition), rather than a mono-energetic beam. An
explicit `energies_eV` (e.g. for parity tests or a caller who wants the old
mono-energetic behavior) overrides this and is passed straight through.
"""
function _kn1d_lite_boundary_kwargs(inputs::UEDGEKN1DInputs, energies_eV)
    return energies_eV !== nothing ?
           (; energies_eV=energies_eV) :
           (;
               boundary_temperature_eV=inputs.incident_temperature_eV,
               boundary_shift_ms=inputs.incident_drift_velocity_ms,
           )
end

function prepare_uedge_kn1d_lite(
    uedge_state_path::AbstractString;
    energies_eV=nothing,
    truncate::Real=1.0e-3,
    max_gen::Integer=50,
    full_domain::Bool=false,
    compute_errors::Bool=false,
    debrief::Bool=false,
    debug::Bool=false,
    config_path::AbstractString=DEFAULT_CONFIG_PATH,
    jh::Union{Nothing,JohnsonHinnov}=nothing,
    uedge_kwargs...,
)::Tuple{KN1DLiteProblem,UEDGEKN1DInputs}
    inputs = uedge_to_kn1d_lite_inputs(uedge_state_path; uedge_kwargs...)
    problem = prepare_kn1d_lite(
        inputs.x,
        inputs.mu,
        inputs.Ti,
        inputs.Te,
        inputs.n,
        inputs.vxi,
        inputs.incident_n0;
        _kn1d_lite_boundary_kwargs(inputs, energies_eV)...,
        truncate=truncate,
        max_gen=max_gen,
        full_domain=full_domain,
        compute_errors=compute_errors,
        debrief=debrief,
        debug=debug,
        config_path=config_path,
        jh=jh,
    )
    return problem, inputs
end

function run_uedge_kn1d_lite(
    uedge_state_path::AbstractString;
    energies_eV=nothing,
    truncate::Real=1.0e-3,
    max_gen::Integer=50,
    full_domain::Bool=false,
    compute_errors::Bool=false,
    debrief::Bool=false,
    debug::Bool=false,
    config_path::AbstractString=DEFAULT_CONFIG_PATH,
    jh::Union{Nothing,JohnsonHinnov}=nothing,
    uedge_kwargs...,
)::NamedTuple
    inputs = uedge_to_kn1d_lite_inputs(uedge_state_path; uedge_kwargs...)
    result = kn1d_lite(
        inputs.x,
        inputs.mu,
        inputs.Ti,
        inputs.Te,
        inputs.n,
        inputs.vxi,
        inputs.incident_n0;
        _kn1d_lite_boundary_kwargs(inputs, energies_eV)...,
        truncate=truncate,
        max_gen=max_gen,
        full_domain=full_domain,
        compute_errors=compute_errors,
        debrief=debrief,
        debug=debug,
        config_path=config_path,
        jh=jh,
    )
    return (inputs=inputs, result=result)
end

function prepare_uedge_kn1d_lite_chords(
    uedge_state_path::AbstractString;
    energies_eV=nothing,
    truncate::Real=1.0e-3,
    max_gen::Integer=50,
    full_domain::Bool=false,
    compute_errors::Bool=false,
    debrief::Bool=false,
    debug::Bool=false,
    config_path::AbstractString=DEFAULT_CONFIG_PATH,
    jh::Union{Nothing,JohnsonHinnov}=nothing,
    uedge_kwargs...,
)::Vector{NamedTuple}
    inputs_by_chord = uedge_to_kn1d_lite_chords(uedge_state_path; uedge_kwargs...)
    return [
        begin
            problem = prepare_kn1d_lite(
                inputs.x,
                inputs.mu,
                inputs.Ti,
                inputs.Te,
                inputs.n,
                inputs.vxi,
                inputs.incident_n0;
                _kn1d_lite_boundary_kwargs(inputs, energies_eV)...,
                truncate=truncate,
                max_gen=max_gen,
                full_domain=full_domain,
                compute_errors=compute_errors,
                debrief=debrief,
                debug=debug,
                config_path=config_path,
                jh=jh,
            )
            (inputs=inputs, problem=problem)
        end
        for inputs in inputs_by_chord
    ]
end

function run_uedge_kn1d_lite_chords(
    uedge_state_path::AbstractString;
    energies_eV=nothing,
    truncate::Real=1.0e-3,
    max_gen::Integer=50,
    full_domain::Bool=false,
    compute_errors::Bool=false,
    debrief::Bool=false,
    debug::Bool=false,
    config_path::AbstractString=DEFAULT_CONFIG_PATH,
    jh::Union{Nothing,JohnsonHinnov}=nothing,
    map_to_uedge_grid::Bool=true,
    interpolate_to_uedge_grid::Bool=true,
    uedge_kwargs...,
)::NamedTuple
    state = load_uedge_state(uedge_state_path)
    inputs_by_chord = uedge_to_kn1d_lite_chords(state; uedge_kwargs...)
    chord_results = [
        begin
            result = kn1d_lite(
                inputs.x,
                inputs.mu,
                inputs.Ti,
                inputs.Te,
                inputs.n,
                inputs.vxi,
                inputs.incident_n0;
                _kn1d_lite_boundary_kwargs(inputs, energies_eV)...,
                truncate=truncate,
                max_gen=max_gen,
                full_domain=full_domain,
                compute_errors=compute_errors,
                debrief=debrief,
                debug=debug,
                config_path=config_path,
                jh=jh,
            )
            (inputs=inputs, result=result)
        end
        for inputs in inputs_by_chord
    ]
    grid = map_to_uedge_grid ? map_uedge_kn1d_results_to_grid(state, chord_results) : nothing
    filled_grid = (grid !== nothing && interpolate_to_uedge_grid) ?
                  interpolate_uedge_kn1d_grid_across_chords(state, grid) :
                  nothing
    return (state=state, chords=chord_results, grid=grid, filled_grid=filled_grid)
end

"""
    _poloidal_correction_alpha_loss(inputs, grid, correction; min_density=1.0e10)

Net poloidal *outflow* from `finite_volume_poloidal_correction`'s S_total (a
density rate, m^-3 s^-1), converted to a loss frequency (1/s) on this chord's
coarse (UEDGE) x grid -- the units `prepare_kn1d_lite`'s `alpha_pol_loss`
keyword expects. Only the negative part of S_total (net poloidal export) is a
loss; the positive part is handled separately as a gain (see
`_poloidal_correction_gain_coarse`). Points where the correction is undefined
(the two end chords in a chord sweep, or wherever neighbor densities weren't
finite/positive) fall back to zero -- i.e. no correction, matching the
uncoupled single-chord behavior there.
"""
function _poloidal_correction_alpha_loss(
    inputs::UEDGEKN1DInputs,
    grid::UEDGEKN1DGridResults,
    correction::UEDGEKN1DPoloidalCorrection;
    min_density::Real=1.0e10,
)::Vector{Float64}
    y_indices = inputs.y_indices
    ix = inputs.ix
    S_col = correction.S_total[y_indices, ix]
    nH_col = grid.nH[y_indices, ix]
    loss = zeros(Float64, length(inputs.x))
    @inbounds for m in eachindex(loss)
        s = S_col[m]
        (isfinite(s) && s < 0.0) || continue
        nHm = isfinite(nH_col[m]) ? max(nH_col[m], Float64(min_density)) : Float64(min_density)
        loss[m] = -s / nHm
    end
    return loss
end

"""
    _poloidal_correction_gain_coarse(inputs, correction)

Net poloidal *inflow* from S_total (density rate, m^-3 s^-1) on this chord's
coarse x grid. Converted to a velocity-space source (fSH_source) once the
chord's fine mesh is known -- see `_poloidal_gain_source`.
"""
function _poloidal_correction_gain_coarse(
    inputs::UEDGEKN1DInputs,
    correction::UEDGEKN1DPoloidalCorrection,
)::Vector{Float64}
    y_indices = inputs.y_indices
    ix = inputs.ix
    S_col = correction.S_total[y_indices, ix]
    gain = zeros(Float64, length(inputs.x))
    @inbounds for m in eachindex(gain)
        s = S_col[m]
        (isfinite(s) && s > 0.0) || continue
        gain[m] = s
    end
    return gain
end

"""
    _poloidal_gain_source(inputs, gain_coarse, kh_mesh, mu)

Shape the coarse-grid poloidal gain rate (m^-3 s^-1) into a velocity-space
source (nvr, nvx, nx) on `kh_mesh`'s fine grid, for `run_kn1d_lite`'s
`fSH_source`. Poloidal-origin neutrals are assumed isotropic and Maxwellian at
the chord's local Ti -- a physically reasonable default (this is exactly the
CX-birth-energy population dominating recycling neutrals) that avoids having
to reconcile velocity-space shapes across sweeps whose fine meshes can differ
(alpha_pol_loss changes the mesh's required resolution each sweep, so the
previous sweep's fH lives on a different x grid and can't be reused directly).
"""
function _poloidal_gain_source(
    inputs::UEDGEKN1DInputs,
    gain_coarse::Vector{Float64},
    kh_mesh::KineticMesh,
    mu::Integer,
)::Array{Float64,3}
    gain_fine = interp_1d(inputs.x, gain_coarse, kh_mesh.x; fill_value="extrapolate")
    Ti_fine = interp_1d(inputs.x, inputs.Ti, kh_mesh.x; fill_value="extrapolate")
    nk = length(kh_mesh.x)
    maxwell = create_shifted_maxwellian(
        kh_mesh.vr, kh_mesh.vx, Ti_fine, zeros(Float64, nk), Int(mu), 1, kh_mesh.Tnorm,
    )
    fSH_source = similar(maxwell)
    @inbounds for k in 1:nk
        scale = max(gain_fine[k], 0.0)
        for j in axes(maxwell, 2), i in axes(maxwell, 1)
            fSH_source[i, j, k] = maxwell[i, j, k] * scale
        end
    end
    return fSH_source
end

"""
    run_uedge_kn1d_lite_chords_coupled(uedge_state_path; poloidal_sweeps=3, D_pol=1.0, ...)

Like `run_uedge_kn1d_lite_chords`, but instead of solving each chord in
isolation and only patching the diagnostic Sion afterward
(`finite_volume_poloidal_correction`'s original use), this feeds the poloidal
diffusion/convection correction directly into each chord's internal transport
solve as a real source (`fSH_source`, net poloidal inflow) and sink
(`alpha_pol_loss`, net poloidal outflow) -- so nH/TH/GammaxH/Sion all reflect
the poloidal coupling self-consistently, not just Sion after the fact.

Runs a fixed number of Jacobi-style sweeps: sweep 1 solves every chord
uncoupled (alpha_pol_loss=0, fSH_source=0, identical to
`run_uedge_kn1d_lite_chords`); each subsequent sweep rebuilds the poloidal
correction from the previous sweep's full chord set, then re-solves every
chord with that correction. The two end chords in the sweep set never get a
correction (no both-sided neighbors for the central difference) and are
solved uncoupled every sweep.

Each `prepare_kn1d_lite` call rebuilds the chord's velocity/space mesh, since
`alpha_pol_loss` changes the mean free path the mesh must resolve -- this is
markedly more expensive per sweep than a plain re-solve.
"""
function run_uedge_kn1d_lite_chords_coupled(
    uedge_state_path::AbstractString;
    poloidal_sweeps::Integer=3,
    D_pol::Real=1.0,
    energies_eV=nothing,
    truncate::Real=1.0e-3,
    max_gen::Integer=50,
    full_domain::Bool=false,
    compute_errors::Bool=false,
    debrief::Bool=false,
    debug::Bool=false,
    config_path::AbstractString=DEFAULT_CONFIG_PATH,
    jh::Union{Nothing,JohnsonHinnov}=nothing,
    map_to_uedge_grid::Bool=true,
    interpolate_to_uedge_grid::Bool=true,
    uedge_kwargs...,
)::NamedTuple
    Int(poloidal_sweeps) >= 1 || throw(ArgumentError("poloidal_sweeps must be >= 1"))

    state = load_uedge_state(uedge_state_path)
    inputs_by_chord = uedge_to_kn1d_lite_chords(state; uedge_kwargs...)

    solve_chord(inputs; alpha_pol_loss=nothing, fSH_source=nothing) = begin
        problem = prepare_kn1d_lite(
            inputs.x, inputs.mu, inputs.Ti, inputs.Te, inputs.n, inputs.vxi, inputs.incident_n0;
            _kn1d_lite_boundary_kwargs(inputs, energies_eV)...,
            alpha_pol_loss=alpha_pol_loss,
            truncate=truncate, max_gen=max_gen, full_domain=full_domain,
            compute_errors=compute_errors, debrief=debrief, debug=debug,
            config_path=config_path, jh=jh,
        )
        fSH = fSH_source === nothing ? nothing : fSH_source(problem.kh.mesh)
        result = run_kn1d_lite(problem; fSH_source=fSH)
        (inputs=inputs, result=result)
    end

    chord_results = [solve_chord(inputs) for inputs in inputs_by_chord]
    sweep_diagnostics = NamedTuple[]

    for sweep in 2:Int(poloidal_sweeps)
        grid = map_uedge_kn1d_results_to_grid(state, chord_results)
        correction = finite_volume_poloidal_correction(state, grid; D_pol=D_pol)

        prev_sum_nH = sum(item -> sum(item.result.nH), chord_results)
        alpha_losses = Vector{Float64}[]
        gains = Vector{Float64}[]
        chord_results = [
            begin
                inputs = item.inputs
                alpha_loss = _poloidal_correction_alpha_loss(inputs, grid, correction)
                gain_coarse = _poloidal_correction_gain_coarse(inputs, correction)
                push!(alpha_losses, alpha_loss)
                push!(gains, gain_coarse)
                solve_chord(
                    inputs;
                    alpha_pol_loss=alpha_loss,
                    fSH_source=mesh -> _poloidal_gain_source(inputs, gain_coarse, mesh, inputs.mu),
                )
            end
            for item in chord_results
        ]
        new_sum_nH = sum(item -> sum(item.result.nH), chord_results)
        push!(sweep_diagnostics, (
            sweep=sweep,
            max_alpha_pol_loss=maximum(maximum.(alpha_losses); init=0.0),
            max_poloidal_gain=maximum(maximum.(gains); init=0.0),
            total_nH_before=prev_sum_nH,
            total_nH_after=new_sum_nH,
            relative_change=prev_sum_nH > 0.0 ? abs(new_sum_nH - prev_sum_nH) / prev_sum_nH : NaN,
        ))
    end

    grid = map_to_uedge_grid ? map_uedge_kn1d_results_to_grid(state, chord_results) : nothing
    filled_grid = (grid !== nothing && interpolate_to_uedge_grid) ?
                  interpolate_uedge_kn1d_grid_across_chords(state, grid) :
                  nothing
    return (
        state=state,
        chords=chord_results,
        grid=grid,
        filled_grid=filled_grid,
        poloidal_sweeps=Int(poloidal_sweeps),
        sweep_diagnostics=sweep_diagnostics,
    )
end

function prepare_uedge_fuse_kn1d_lite_chords(
    uedge_state_path::AbstractString,
    fuse_source;
    time::Union{Nothing,Real}=nothing,
    profile_index::Union{Nothing,Integer}=nothing,
    radial_coordinate::Symbol=:rho_tor_norm,
    ion_label::AbstractString="D",
    energies_eV=nothing,
    truncate::Real=1.0e-3,
    max_gen::Integer=50,
    full_domain::Bool=false,
    compute_errors::Bool=false,
    debrief::Bool=false,
    debug::Bool=false,
    config_path::AbstractString=DEFAULT_CONFIG_PATH,
    jh::Union{Nothing,JohnsonHinnov}=nothing,
    fuse_kwargs...,
)::Vector{NamedTuple}
    state = load_uedge_state(uedge_state_path)
    fuse = fuse_source isa FUSERhoTorProfiles ? fuse_source :
           fuse_rho_tor_profiles(
               fuse_source;
               time=time,
               profile_index=profile_index,
               radial_coordinate=radial_coordinate,
               ion_label=ion_label,
           )
    inputs_by_chord = uedge_fuse_to_kn1d_lite_chords(state, fuse; fuse_kwargs...)
    return [
        begin
            problem = prepare_kn1d_lite(
                inputs.x,
                inputs.mu,
                inputs.Ti,
                inputs.Te,
                inputs.n,
                inputs.vxi,
                inputs.incident_n0;
                _kn1d_lite_boundary_kwargs(inputs, energies_eV)...,
                truncate=truncate,
                max_gen=max_gen,
                full_domain=full_domain,
                compute_errors=compute_errors,
                debrief=debrief,
                debug=debug,
                config_path=config_path,
                jh=jh,
            )
            (inputs=inputs, problem=problem)
        end
        for inputs in inputs_by_chord
    ]
end

function run_uedge_fuse_kn1d_lite_chords(
    uedge_state_path::AbstractString,
    fuse_source;
    time::Union{Nothing,Real}=nothing,
    profile_index::Union{Nothing,Integer}=nothing,
    radial_coordinate::Symbol=:rho_tor_norm,
    ion_label::AbstractString="D",
    energies_eV=nothing,
    truncate::Real=1.0e-3,
    max_gen::Integer=50,
    full_domain::Bool=false,
    compute_errors::Bool=false,
    debrief::Bool=false,
    debug::Bool=false,
    config_path::AbstractString=DEFAULT_CONFIG_PATH,
    jh::Union{Nothing,JohnsonHinnov}=nothing,
    map_to_uedge_grid::Bool=true,
    interpolate_to_uedge_grid::Bool=true,
    fuse_kwargs...,
)::NamedTuple
    state = load_uedge_state(uedge_state_path)
    fuse = fuse_source isa FUSERhoTorProfiles ? fuse_source :
           fuse_rho_tor_profiles(
               fuse_source;
               time=time,
               profile_index=profile_index,
               radial_coordinate=radial_coordinate,
               ion_label=ion_label,
           )
    inputs_by_chord = uedge_fuse_to_kn1d_lite_chords(state, fuse; fuse_kwargs...)
    chord_results = [
        begin
            result = kn1d_lite(
                inputs.x,
                inputs.mu,
                inputs.Ti,
                inputs.Te,
                inputs.n,
                inputs.vxi,
                inputs.incident_n0;
                _kn1d_lite_boundary_kwargs(inputs, energies_eV)...,
                truncate=truncate,
                max_gen=max_gen,
                full_domain=full_domain,
                compute_errors=compute_errors,
                debrief=debrief,
                debug=debug,
                config_path=config_path,
                jh=jh,
            )
            (inputs=inputs, result=result)
        end
        for inputs in inputs_by_chord
    ]
    grid = map_to_uedge_grid ? map_uedge_kn1d_results_to_grid(state, chord_results) : nothing
    filled_grid = (grid !== nothing && interpolate_to_uedge_grid) ?
                  interpolate_uedge_kn1d_grid_across_chords(state, grid) :
                  nothing
    return (state=state, fuse=fuse, chords=chord_results, grid=grid, filled_grid=filled_grid)
end

"""
    uedge_lcfs_neutral_boundary(state, inputs; min_temperature_eV=0.03)

UEDGE's atomic state at the LCFS cell of one chord, for flux-matched coupling:
`net_flux` is UEDGE's net *inward* radial atom flux `n_a · v_ya` (m^-2 s^-1,
positive = into the core; `vya` lives on the cell's north face, i.e. on the
separatrix), `temperature_eV` is the fluid `T_a`, and `drift_ms` the matching
inward drift `u = Γ_net / n_a` used to shift the incident half-Maxwellian.
"""
function uedge_lcfs_neutral_boundary(
    state::UEDGEState,
    inputs::UEDGEKN1DInputs;
    min_temperature_eV::Real=0.03,
)::NamedTuple
    iy, ix = inputs.iysptrx, inputs.ix
    core_y_sign = sign(inputs.y_indices[2] - iy)
    na = state.na[iy, ix]
    u = core_y_sign * state.vya[iy, ix]
    return (net_flux=na * u, temperature_eV=max(state.ta[iy, ix], Float64(min_temperature_eV)),
            drift_ms=u, na=na)
end

"""
    run_uedge_kn1d_lite_chords_flux_matched(uedge_state; core_boundary=:reflect, ...)

Flux-matched UEDGE -> KN1D_lite coupling for every core chord:

1. The incident distribution is the inward half of UEDGE's local atomic
   Maxwellian at the LCFS (temperature `T_a`, shifted by the net drift
   `u = Γ_net/n_a`). UEDGE's `n_a` sets only its shape, not its normalization.
2. Its normalization is iterated so that KN1D's *net* inward atom flux at the
   LCFS equals UEDGE's (`kn1d_lite_flux_matched`). `n_H(LCFS)` is then a KN1D
   prediction, not an input.
3. `core_boundary=:reflect` (default) closes the inner end of each chord,
   consistent with UEDGE's core boundary (which passes <1% of the LCFS
   neutral flux). Use `:open` for a free-streaming inner boundary.

`truncate` defaults to 1e-4: at 1e-2 the truncated charge-exchange generation
series drops ~20% of the atoms, so KN1D's net LCFS flux no longer equals its
integrated ionization and flux matching under-fuels the core by that amount.

Chords where UEDGE's net atom flux points outward (`net_flux <= 0`) cannot be
flux-matched; they fall back to the Method-A (`incident_boundary=:moment_flux`)
density boundary condition and are listed in `fallback_ixs`.

Returns `(state, chords, grid, filled_grid, fallback_ixs)`, with each chord a
`(inputs, result, boundary, incident_flux, flux_ratio)` named tuple, so the
existing grid-mapping and plotting helpers work unchanged.
"""
function run_uedge_kn1d_lite_chords_flux_matched(
    state::UEDGEState;
    core_boundary::Symbol=:reflect,
    truncate::Real=1.0e-4,
    max_gen::Integer=100,
    rtol::Real=1.0e-3,
    max_iter::Integer=6,
    min_temperature_eV::Real=0.03,
    config_path::AbstractString=DEFAULT_CONFIG_PATH,
    jh::Union{Nothing,JohnsonHinnov}=nothing,
    map_to_uedge_grid::Bool=true,
    interpolate_to_uedge_grid::Bool=true,
    uedge_kwargs...,
)::NamedTuple
    kw = (; incident_boundary=:moment_flux, uedge_kwargs...)
    inputs_by_chord = uedge_to_kn1d_lite_chords(state; kw...)
    fallback_ixs = Int[]
    chord_results = map(inputs_by_chord) do inputs
        bc = uedge_lcfs_neutral_boundary(state, inputs; min_temperature_eV=min_temperature_eV)
        if bc.net_flux > 0.0
            fm = kn1d_lite_flux_matched(
                inputs.x, inputs.mu, inputs.Ti, inputs.Te, inputs.n, inputs.vxi, bc.net_flux;
                core_boundary=core_boundary,
                boundary_temperature_eV=bc.temperature_eV,
                boundary_shift_ms=bc.drift_ms,
                rtol=rtol, max_iter=max_iter,
                truncate=truncate, max_gen=max_gen, config_path=config_path, jh=jh,
            )
            (inputs=inputs, result=fm.result, boundary=bc,
             incident_flux=fm.incident_flux, flux_ratio=fm.flux_ratio)
        else
            push!(fallback_ixs, inputs.ix)
            r = kn1d_lite(
                inputs.x, inputs.mu, inputs.Ti, inputs.Te, inputs.n, inputs.vxi, inputs.incident_n0;
                _kn1d_lite_boundary_kwargs(inputs, nothing)...,
                truncate=truncate, max_gen=max_gen, config_path=config_path, jh=jh,
            )
            (inputs=inputs, result=r, boundary=bc, incident_flux=r.GammaxHBC, flux_ratio=NaN)
        end
    end
    isempty(fallback_ixs) ||
        @warn "flux-matched coupling fell back to Method A on chords with outward UEDGE atom flux" fallback_ixs
    grid = map_to_uedge_grid ? map_uedge_kn1d_results_to_grid(state, chord_results) : nothing
    filled_grid = (grid !== nothing && interpolate_to_uedge_grid) ?
                  interpolate_uedge_kn1d_grid_across_chords(state, grid) : nothing
    return (state=state, chords=chord_results, grid=grid, filled_grid=filled_grid,
            fallback_ixs=fallback_ixs)
end

function run_uedge_kn1d_lite_chords_flux_matched(path::AbstractString; kwargs...)::NamedTuple
    return run_uedge_kn1d_lite_chords_flux_matched(load_uedge_state(path); kwargs...)
end

# ---------------------------------------------------------------------------
# Wall-launched coupling: UEDGE supplies the plasma everywhere, and only the
# wall recycling flux plus the poloidal atom source *outside* the LCFS. Inside
# the LCFS every neutral quantity is a KN1D prediction.
# ---------------------------------------------------------------------------

"""
    uedge_wall_to_core_chord(state, ix; core_extension_m=0.10, extension=:gradient,
                             min_temperature_eV=0.03)

Build a radial chord at UEDGE poloidal index `ix` (0-based) running from the
outer (wall) face of the last real SOL cell, through the SOL and the LCFS, to
UEDGE's inner boundary, then `core_extension_m` further into the core.

`x` is arc length along cell centres from the wall face (x increases toward
the core). Plasma (`Ti`, `Te`, `n`, `vxi`) comes from UEDGE; `vxi` is the
radial ion velocity re-signed so positive points toward the core. Beyond the
UEDGE inner boundary the plasma is extrapolated (`:gradient`: last-2-cm slope,
capped at 1/3x-3x the edge value; `:flat`: held constant), or pass
`extension=:none` / your own profiles to replace it (e.g. FUSE).

Also returns the UEDGE quantities used for initialization:
- `wall_net_flux`: UEDGE net inward atom flux through the wall face (m^-2 s^-1)
- `wall_temperature_eV`: UEDGE `T_a` in the wall cell
- `S_pol`: UEDGE's poloidal atom source on the chord points (m^-3 s^-1),
  `dΓ_r/dx + S_ion` per SOL cell (recombination is computed inside KN1D, so
  it is not added here); zero inside the LCFS and in the extension
- `x_lcfs`, UEDGE comparison profiles (`na`, `siz`) and their `x`.
"""
function uedge_wall_to_core_chord(
    state::UEDGEState,
    ix::Integer;
    core_extension_m::Real=0.10,
    extension::Symbol=:gradient,
    extension_dx_m::Real=0.005,
    min_temperature_eV::Real=0.03,
)::NamedTuple
    ny_total, nx_total = size(state.te)
    ixj = _uedge_index_to_julia(ix, nx_total, "ix")
    isep = _uedge_index_to_julia(state.iysptrx, ny_total, "iysptrx")
    iwall = ny_total - 1                       # last real cell; ny_total is the wall guard cell
    cells = collect(iwall:-1:2)                # wall -> core, skip core guard cell 1
    ctr(iy) = (state.rm[1, iy, ixj], state.zm[1, iy, ixj])
    # Wall face = midpoint of the north-west / north-east corners of the last cell.
    wface = (0.5 * (state.rm[4, iwall, ixj] + state.rm[5, iwall, ixj]),
             0.5 * (state.zm[4, iwall, ixj] + state.zm[5, iwall, ixj]))
    d(a, b) = hypot(a[1] - b[1], a[2] - b[2])
    xc = zeros(Float64, length(cells))
    xc[1] = d(wface, ctr(cells[1]))
    for k in 2:length(cells)
        xc[k] = xc[k - 1] + d(ctr(cells[k - 1]), ctr(cells[k]))
    end
    # LCFS = north face of the last closed cell (isep).
    kL = findfirst(==(isep), cells)
    x_lcfs = 0.5 * (xc[kL - 1] + xc[kL])

    Tmin = Float64(min_temperature_eV)
    Ti = max.(state.ti[cells, ixj], Tmin)
    Te = max.(state.te[cells, ixj], Tmin)
    n = max.(state.ni[cells, ixj], 0.0)
    vxi = -state.vyi[cells, ixj]               # +y is outward; chord x points inward

    # UEDGE inward atom flux on the north face of cell iy (vya is a north-face velocity).
    Gin(iy) = -0.5 * (state.na[iy, ixj] + state.na[iy + 1, ixj]) * state.vya[iy, ixj]
    wall_net_flux = Gin(iwall)
    S_pol = zeros(Float64, length(cells))
    for (k, iy) in enumerate(cells)
        iy > isep || continue                  # SOL cells only
        dr = d((state.rm[4, iy, ixj] + state.rm[5, iy, ixj], state.zm[4, iy, ixj] + state.zm[5, iy, ixj]) ./ 2,
               (state.rm[2, iy, ixj] + state.rm[3, iy, ixj], state.zm[2, iy, ixj] + state.zm[3, iy, ixj]) ./ 2)
        dGdx = (Gin(iy - 1) - Gin(iy)) / dr    # inward flux leaving through the south face minus entering
        S_pol[k] = dGdx + abs(state.siz[iy, ixj])
    end

    # Prepend the wall face (x = 0) with wall-cell plasma values.
    x = vcat(0.0, xc)
    pre(v) = vcat(v[1], v)
    Ti, Te, n, vxi, S_pol = pre(Ti), pre(Te), pre(n), pre(vxi), vcat(S_pol[1], S_pol)
    x_ued = copy(x)
    na_ued = pre(state.na[cells, ixj]); siz_ued = pre(abs.(state.siz[cells, ixj]))

    if extension != :none && core_extension_m > 0
        L = x[end]
        xe = collect(L + extension_dx_m:extension_dx_m:L + core_extension_m)
        ext(v) = if extension == :flat
            fill(v[end], length(xe))
        elseif extension == :gradient
            i0 = min(something(findfirst(>=(L - 0.02), x), length(x) - 1), length(x) - 1)
            g = (v[end] - v[i0]) / (L - x[i0])
            clamp.(v[end] .+ g .* (xe .- L), v[end] / 3, 3 * v[end])
        else
            throw(ArgumentError("extension must be :gradient, :flat or :none"))
        end
        Ti, Te, n = vcat(Ti, ext(Ti)), vcat(Te, ext(Te)), vcat(n, ext(n))
        vxi = vcat(vxi, zeros(length(xe))); S_pol = vcat(S_pol, zeros(length(xe)))
        x = vcat(x, xe)
    end

    return (x=x, Ti=Ti, Te=Te, n=n, vxi=vxi, S_pol=S_pol, x_lcfs=x_lcfs, x_uedge_end=x_ued[end],
            wall_net_flux=wall_net_flux, wall_temperature_eV=max(state.ta[iwall, ixj], Tmin),
            lcfs_net_flux=Gin(isep), na_lcfs=state.na[isep, ixj],
            x_ued=x_ued, na_ued=na_ued, siz_ued=siz_ued, ix=ixj, cells=cells, mu=2)
end

"""
    _pol_loss_rate(chord); _pol_source_fSH(state, chord, mesh, mu)

Split UEDGE's poloidal atom source onto the kinetic mesh: the positive part
becomes an isotropic Maxwellian atom source at the local UEDGE `T_a`
(`fSH_source`, normalized so ∫ fSH d³v = S_pol); the negative part is returned
as a loss frequency on the chord grid for `alpha_pol_loss`.
"""
function _pol_loss_rate(chord)::Vector{Float64}
    na_c = vcat(chord.na_ued, fill(chord.na_ued[end], length(chord.x) - length(chord.x_ued)))
    return max.(-chord.S_pol, 0.0) ./ max.(na_c, 1.0e8)
end

function _pol_source_fSH(state::UEDGEState, chord, mesh, mu::Integer)::Array{Float64,3}
    xk = mesh.x
    Spos = interp_1d(chord.x, max.(chord.S_pol, 0.0), xk; fill_value=0.0)
    Ta_c = vcat(max.(state.ta[chord.cells[1], chord.ix], 0.03),
                max.(state.ta[chord.cells, chord.ix], 0.03))
    Ta_c = vcat(Ta_c, fill(Ta_c[end], length(chord.x) - length(Ta_c)))
    Tak = interp_1d(chord.x, Ta_c, xk; fill_value="extrapolate")
    dv = VSpaceDifferentials(mesh.vr, mesh.vx)
    fSH = zeros(Float64, length(mesh.vr), length(mesh.vx), length(xk))
    for k in eachindex(xk)
        Spos[k] > 0.0 || continue
        M = create_shifted_maxwellian(mesh.vr, mesh.vx, [Tak[k]], [0.0], mu, 1, mesh.Tnorm)[:, :, 1]
        norm = sum(dv.dvr_vol[i] * M[i, j] * dv.dvx[j] for i in axes(M, 1), j in axes(M, 2))
        fSH[:, :, k] .= M .* (Spos[k] / norm)
    end
    return fSH
end

"""
    run_uedge_kn1d_lite_wall_launch(state, ix; poloidal_source=true, core_extension_m=0.10, ...)

Most physical UEDGE -> KN1D coupling available here, for one poloidal index:

- UEDGE provides the plasma along the whole chord, the net atom recycling
  flux and `T_a` at the outer wall, and (optionally) the poloidal atom
  source/sink in the SOL (`poloidal_source`).
- KN1D transports atoms kinetically from the wall through the SOL and LCFS
  into the core with an open inner end `core_extension_m` beyond UEDGE.
- The incident wall half-Maxwellian is normalized so KN1D's net inward flux
  at the wall equals UEDGE's.
- No UEDGE neutral quantity at or inside the LCFS is used; `n_H`, the LCFS flux
  and core fueling are predictions to compare against UEDGE.

Uses converged numerics by default (`truncate=1e-4`).
"""
function run_uedge_kn1d_lite_wall_launch(
    state::UEDGEState,
    ix::Integer;
    poloidal_source::Bool=true,
    core_extension_m::Real=0.10,
    extension::Symbol=:gradient,
    truncate::Real=1.0e-4,
    max_gen::Integer=100,
    rtol::Real=1.0e-3,
    max_iter::Integer=8,
    config_path::AbstractString=DEFAULT_CONFIG_PATH,
    jh::Union{Nothing,JohnsonHinnov}=nothing,
)::NamedTuple
    ch = uedge_wall_to_core_chord(state, ix; core_extension_m=core_extension_m, extension=extension)
    ch.wall_net_flux > 0.0 ||
        throw(ArgumentError("UEDGE net atom flux at the wall is outward at ix=$ix; cannot wall-launch"))
    common = (boundary_temperature_eV=ch.wall_temperature_eV, boundary_shift_ms=0.0,
              truncate=truncate, max_gen=max_gen, full_domain=true, config_path=config_path, jh=jh)
    fSH = nothing
    alpha = nothing
    if poloidal_source
        # The kinetic mesh depends only on the plasma and the loss rate, so build
        # it once to lay the source distribution onto it.
        alpha = _pol_loss_rate(ch)
        p = prepare_kn1d_lite(ch.x, 2, ch.Ti, ch.Te, ch.n, ch.vxi, 1.0; alpha_pol_loss=alpha, common...)
        fSH = _pol_source_fSH(state, ch, p.kh.mesh, 2)
    end
    fm = kn1d_lite_flux_matched(ch.x, 2, ch.Ti, ch.Te, ch.n, ch.vxi, ch.wall_net_flux;
                                core_boundary=:open, rtol=rtol, max_iter=max_iter,
                                fSH_source=fSH, alpha_pol_loss=alpha, common...)
    return (chord=ch, result=fm.result, incident_flux=fm.incident_flux,
            flux_ratio=fm.flux_ratio, converged=fm.converged)
end

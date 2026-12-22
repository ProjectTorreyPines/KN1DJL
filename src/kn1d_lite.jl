struct KN1DLiteResults
    xH::Vector{Float64}
    vr::Vector{Float64}
    vx::Vector{Float64}
    Tnorm::Float64
    fH::Array{Float64,3}
    nH::Vector{Float64}
    GammaxH::Vector{Float64}
    VxH::Vector{Float64}
    TH::Vector{Float64}
    qxH_total::Vector{Float64}
    Sion::Vector{Float64}
    fHBC::Matrix{Float64}
    GammaxHBC::Float64
end

mutable struct KN1DLiteProblem
    kh::KineticH
    fHBC::Matrix{Float64}
    GammaxHBC::Float64
    fH2A::Array{Float64,3}
    fSHA::Array{Float64,3}
    fH_init::Array{Float64,3}
    nHPA::Vector{Float64}
    THPA::Vector{Float64}
end

const DEFAULT_JH_CACHE = Ref{Union{Nothing,JohnsonHinnov}}(nothing)

function default_johnson_hinnov()::JohnsonHinnov
    jh = DEFAULT_JH_CACHE[]
    if jh === nothing
        jh = JohnsonHinnov()
        DEFAULT_JH_CACHE[] = jh
    end
    return jh
end

function _as_float_vector(x, name::AbstractString)::Vector{Float64}
    v = Float64.(x)
    all(isfinite, v) || throw(ArgumentError("$name must contain only finite values"))
    return Vector{Float64}(v)
end

function _validate_profile_lengths(
    x::Vector{Float64},
    Ti::Vector{Float64},
    Te::Vector{Float64},
    n::Vector{Float64},
    vxi::Vector{Float64},
)::Nothing
    nx = length(x)
    nx >= 2 || throw(ArgumentError("x must contain at least two points"))
    length(Ti) == nx || throw(DimensionMismatch("Ti length must match x"))
    length(Te) == nx || throw(DimensionMismatch("Te length must match x"))
    length(n) == nx || throw(DimensionMismatch("n length must match x"))
    length(vxi) == nx || throw(DimensionMismatch("vxi length must match x"))
    all(diff(x) .> 0.0) || throw(ArgumentError("x must be strictly increasing"))
    return nothing
end

function _component_speeds(
    mu::Int,
    energies_eV,
    velocities_ms,
    fractions,
)::Tuple{Vector{Float64},Vector{Float64},Vector{Float64}}
    if velocities_ms !== nothing && energies_eV !== nothing
        @warn "KN1D_lite => both velocities_ms and energies_eV supplied; velocities_ms takes precedence."
    end

    component_vs = if velocities_ms !== nothing
        _as_float_vector(velocities_ms, "velocities_ms")
    else
        energies = _as_float_vector(energies_eV === nothing ? [3.0] : energies_eV, "energies_eV")
        @inbounds for val in energies
            val >= 0.0 || throw(ArgumentError("energies_eV must be non-negative"))
        end
        sqrt.((2.0 * Q / (mu * H_MASS)) .* energies)
    end

    isempty(component_vs) && throw(ArgumentError("at least one incident component is required"))
    @inbounds for val in component_vs
        val >= 0.0 || throw(ArgumentError("velocities_ms must be non-negative"))
    end

    frac = fractions === nothing ? fill(1.0 / length(component_vs), length(component_vs)) :
           _as_float_vector(fractions, "fractions")
    length(frac) == length(component_vs) ||
        throw(DimensionMismatch("fractions and energies/velocities must have the same length"))
    isapprox(sum(frac), 1.0; atol=1.0e-12, rtol=1.0e-12) ||
        throw(ArgumentError("fractions must sum to 1.0; got $(sum(frac))"))

    E0 = if velocities_ms !== nothing
        @. 0.5 * mu * H_MASS * component_vs^2 / Q
    else
        _as_float_vector(energies_eV === nothing ? [3.0] : energies_eV, "energies_eV")
    end

    return component_vs, frac, E0
end

function _lite_result(problem::KN1DLiteProblem, kh_results::KHResults)::KN1DLiteResults
    kh = problem.kh
    return KN1DLiteResults(
        kh.mesh.x,
        kh.mesh.vr,
        kh.mesh.vx,
        kh.mesh.Tnorm,
        kh_results.fH,
        kh_results.nH,
        kh_results.GammaxH,
        kh_results.VxH,
        kh_results.TH,
        kh_results.qxH_total,
        kh_results.Sion,
        problem.fHBC,
        problem.GammaxHBC,
    )
end

function prepare_kn1d_lite(
    x::AbstractVector{<:Real},
    mu::Real,
    Ti::AbstractVector{<:Real},
    Te::AbstractVector{<:Real},
    n::AbstractVector{<:Real},
    vxi::AbstractVector{<:Real},
    incident_n0::Real;
    energies_eV=nothing,
    velocities_ms=nothing,
    fractions=nothing,
    fH_BC=nothing,
    boundary_temperature_eV=nothing,
    boundary_shift_ms::Real=0.0,
    incident_flux=nothing,
    alpha_pol_loss=nothing,
    alpha_pol_loss_on_mesh=nothing,
    ni=nothing,
    truncate::Real=1.0e-3,
    max_gen::Integer=50,
    full_domain::Bool=false,
    compute_errors::Bool=false,
    debrief::Bool=false,
    debug::Bool=false,
    config_path::AbstractString=DEFAULT_CONFIG_PATH,
    jh::Union{Nothing,JohnsonHinnov}=nothing,
)::KN1DLiteProblem
    prompt = "KN1D_lite => "

    x_f = _as_float_vector(x, "x")
    Ti_f = _as_float_vector(Ti, "Ti")
    Te_f = _as_float_vector(Te, "Te")
    n_f = _as_float_vector(n, "n")
    vxi_f = _as_float_vector(vxi, "vxi")
    _validate_profile_lengths(x_f, Ti_f, Te_f, n_f, vxi_f)
    alpha_pol_loss_f = alpha_pol_loss === nothing ? nothing : _as_float_vector(alpha_pol_loss, "alpha_pol_loss")
    if alpha_pol_loss_f !== nothing && length(alpha_pol_loss_f) != length(x_f)
        throw(DimensionMismatch("alpha_pol_loss must have the same length as x"))
    end

    mu_i = Int(mu)
    Float64(mu) == Float64(mu_i) || throw(ArgumentError("mu must be 1 for hydrogen or 2 for deuterium"))
    mu_i in (1, 2) || throw(ArgumentError("mu must be 1 for hydrogen or 2 for deuterium"))

    incident = Float64(incident_n0)
    incident >= 0.0 || throw(ArgumentError("incident_n0 must be non-negative"))
    flux_target = incident_flux === nothing ? nothing : Float64(incident_flux)
    if flux_target !== nothing
        flux_target >= 0.0 || throw(ArgumentError("incident_flux must be non-negative"))
        # Build the boundary distribution at unit density, then rescale it to the
        # requested one-way flux below; incident_n0 only fixes the shape here.
        incident = 1.0
    end

    advanced_mode = fH_BC !== nothing
    maxwellian_mode = !advanced_mode && boundary_temperature_eV !== nothing
    matrix_mode = advanced_mode || maxwellian_mode
    if advanced_mode && (energies_eV !== nothing || velocities_ms !== nothing || fractions !== nothing || boundary_temperature_eV !== nothing)
        @warn prompt * "fH_BC supplied; energies_eV/velocities_ms/fractions/boundary_temperature_eV are ignored."
    end
    if maxwellian_mode && (energies_eV !== nothing || velocities_ms !== nothing)
        @warn prompt * "boundary_temperature_eV supplied; energies_eV/velocities_ms are ignored."
    end

    component_vs = Float64[]
    component_fractions = Float64[]
    E0 = matrix_mode ? [0.0] : Float64[]
    if !matrix_mode
        component_vs, component_fractions, E0 = _component_speeds(mu_i, energies_eV, velocities_ms, fractions)
    end

    cfg = get_config(String(config_path))
    cfg.kinetic_h.ion_rate in ("collrad", "jh", "janev", "adas") ||
        throw(ArgumentError(prompt * "invalid kinetic_h ion_rate '$(cfg.kinetic_h.ion_rate)' in $(config_path); expected collrad, jh, janev or adas"))
    extra_bins = cfg.kinetic_h.extra_energy_bins_eV
    if !isempty(extra_bins)
        # as in kn1d: extra energies (eV) the atomic velocity mesh must resolve
        E0 = unique(sort(matrix_mode ? Float64.(extra_bins) : vcat(E0, extra_bins)))
    end
    jh_obj = jh !== nothing ? jh :
             cfg.kinetic_h.ion_rate == "jh" ? default_johnson_hinnov() :
             nothing

    kh_mesh = KineticMesh(
        "h",
        mu_i,
        x_f,
        Ti_f,
        Te_f,
        n_f,
        zeros(Float64, length(x_f));
        jh=jh_obj,
        E0=E0,
        full_domain=full_domain,
        config_path=String(config_path),
        extra_loss_rate=alpha_pol_loss_f,
    )
    # `alpha_pol_loss` (on x) sets the mesh resolution; `alpha_pol_loss_on_mesh`,
    # a function of the final mesh x, optionally replaces the values the solver
    # uses, e.g. with cell averages that do not leak across a boundary the way
    # linear interpolation does.
    if alpha_pol_loss_on_mesh !== nothing
        vals = _as_float_vector(alpha_pol_loss_on_mesh(kh_mesh.x), "alpha_pol_loss_on_mesh(x)")
        length(vals) == length(kh_mesh.x) ||
            throw(DimensionMismatch("alpha_pol_loss_on_mesh must return one value per mesh point"))
        all(>=(0.0), vals) || throw(ArgumentError("alpha_pol_loss_on_mesh must be non-negative"))
        copyto!(kh_mesh.alpha_pol_loss, vals)
    end

    vth = sqrt(2.0 * Q * kh_mesh.Tnorm / (mu_i * H_MASS))
    kh_differentials = VSpaceDifferentials(kh_mesh.vr, kh_mesh.vx)
    fHBC = zeros(Float64, length(kh_mesh.vr), length(kh_mesh.vx))
    GammaxHBC = 0.0

    if !matrix_mode
        @inbounds for m in eachindex(component_vs, component_fractions)
            v_ms = component_vs[m]
            v_norm = v_ms / vth
            ix = argmin(abs.(kh_mesh.vx .- v_norm))
            fHBC[1, ix] += (component_fractions[m] * incident) /
                            (kh_differentials.dvr_vol[1] * kh_differentials.dvx[ix])
            GammaxHBC += component_fractions[m] * incident * v_ms
        end
    else
        f_in = if advanced_mode
            Matrix{Float64}(Float64.(fH_BC))
        else
            Tb = Float64(boundary_temperature_eV)
            Tb > 0.0 || throw(ArgumentError(prompt * "boundary_temperature_eV must be positive"))
            maxwell = create_shifted_maxwellian(
                kh_mesh.vr,
                kh_mesh.vx,
                [Tb],
                [Float64(boundary_shift_ms)],
                mu_i,
                1,
                kh_mesh.Tnorm,
            )
            Matrix{Float64}(maxwell[:, :, 1])
        end
        size(f_in) == size(fHBC) ||
            throw(DimensionMismatch("fH_BC must have size ($(size(fHBC, 1)), $(size(fHBC, 2))) for the generated velocity mesh"))

        @inbounds for j in eachindex(kh_mesh.vx)
            if kh_mesh.vx[j] < 0.0
                for i in eachindex(kh_mesh.vr)
                    f_in[i, j] = 0.0
                end
            end
        end

        current_n = 0.0
        @inbounds for j in eachindex(kh_mesh.vx)
            dvxj = kh_differentials.dvx[j]
            for i in eachindex(kh_mesh.vr)
                current_n += kh_differentials.dvr_vol[i] * f_in[i, j] * dvxj
            end
        end
        current_n > 0.0 ||
            throw(ArgumentError(prompt * "fH_BC integrates to zero or negative density after zeroing negative vx."))

        scale = incident / current_n
        @inbounds for j in axes(fHBC, 2), i in axes(fHBC, 1)
            fHBC[i, j] = f_in[i, j] * scale
        end

        @inbounds for j in eachindex(kh_mesh.vx)
            pos_vx_flux = max(kh_mesh.vx[j], 0.0) * kh_differentials.dvx[j]
            for i in eachindex(kh_mesh.vr)
                GammaxHBC += kh_differentials.dvr_vol[i] * fHBC[i, j] * pos_vx_flux
            end
        end
        GammaxHBC *= vth
    end

    if flux_target !== nothing
        GammaxHBC > 0.0 ||
            throw(ArgumentError(prompt * "boundary distribution carries no inward flux; cannot normalize to incident_flux"))
        flux_scale = flux_target / GammaxHBC
        fHBC .*= flux_scale
        GammaxHBC = flux_target
    end

    vxiA = interp_1d(x_f, vxi_f, kh_mesh.x; fill_value="extrapolate")
    # `n` is the electron density (it sets the mesh and electron-impact rates);
    # an optional `ni` on the same x grid feeds charge exchange, H-P elastic
    # and recombination. Omitted, ni = n as in KN1D.
    niA = if ni === nothing
        nothing
    else
        ni_f = _as_float_vector(ni, "ni")
        length(ni_f) == length(x_f) || throw(DimensionMismatch("ni must have the same length as x"))
        # Interpolate ni/ne and scale the mesh's own ne, so ni == n gives the
        # mesh ne exactly (the mesh interpolates n via an intermediate grid).
        ratio = [n_f[k] > 0.0 ? ni_f[k] / n_f[k] : 1.0 for k in eachindex(n_f)]
        max.(interp_1d(x_f, ratio, kh_mesh.x; fill_value="extrapolate"), 0.0) .* kh_mesh.ne
    end
    kh = KineticH(
        kh_mesh,
        mu_i,
        vxiA,
        fHBC,
        GammaxHBC;
        jh=jh_obj,
        ni_correct=true,
        truncate=Float64(truncate),
        max_gen=Int(max_gen),
        compute_errors=compute_errors,
        debrief=debrief ? 1 : 0,
        debug=debug ? 1 : 0,
        config_path=String(config_path),
        initialize_static=true,
        ni=niA,
    )

    return KN1DLiteProblem(
        kh,
        fHBC,
        GammaxHBC,
        zeros(Float64, kh.nvr, kh.nvx, kh.nx),
        zeros(Float64, kh.nvr, kh.nvx, kh.nx),
        zeros(Float64, kh.nvr, kh.nvx, kh.nx),
        zeros(Float64, kh.nx),
        ones(Float64, kh.nx),
    )
end

function _reset_lite_dynamic_state!(kh::KineticH)::Nothing
    kh.collisions = KHCollisions(kh.config.collisions)
    kh.input = KineticHInput()
    kh.h2_moments = KineticHH2Moments()
    if kh.internal.MH_H_sum === nothing
        kh.internal.MH_H_sum = zeros(Float64, kh.nvr, kh.nvx, kh.nx)
    else
        fill!(kh.internal.MH_H_sum, 0.0)
    end
    kh.internal.Delta_nHs = 1.0
    return nothing
end

"""
    run_kn1d_lite(problem; fSH_source=nothing)

Solve `problem`. `fSH_source` (nvr, nvx, nx) lets a caller coupling multiple
chords (e.g. a poloidal sweep near an X-point) inject an extra velocity-space
particle source directly into this chord's internal transport solve, rather
than only correcting the diagnostic outputs after the fact. The corresponding
extra loss frequency is `problem.kh.mesh.alpha_pol_loss` — fixed at
`prepare_kn1d_lite` time via its `alpha_pol_loss` keyword, since (unlike a
source) a loss term changes the mean free path the velocity/space mesh must
resolve, so it has to be known before the mesh is built, not just before the
solve. Defaults to zero, reproducing the original single-chord behavior
exactly.
"""
function run_kn1d_lite(
    problem::KN1DLiteProblem;
    fSH_source::Union{Nothing,Array{Float64,3}}=nothing,
)::KN1DLiteResults
    kh = problem.kh
    _reset_lite_dynamic_state!(kh)

    fill!(problem.fH2A, 0.0)
    if fSH_source === nothing
        fill!(problem.fSHA, 0.0)
    else
        size(fSH_source) == size(problem.fSHA) ||
            throw(DimensionMismatch("fSH_source must have size $(size(problem.fSHA))"))
        copyto!(problem.fSHA, fSH_source)
    end
    fill!(problem.fH_init, 0.0)
    fill!(problem.nHPA, 0.0)
    fill!(problem.THPA, 1.0)

    kh_results = run_procedure(
        kh;
        fH2=problem.fH2A,
        fSH=problem.fSHA,
        fH=problem.fH_init,
        nHP=problem.nHPA,
        THP=problem.THPA,
        alpha_pol_loss=kh.mesh.alpha_pol_loss,
    )
    return _lite_result(problem, kh_results)
end

function kn1d_lite(
    args...;
    fSH_source::Union{Nothing,Array{Float64,3}}=nothing,
    kwargs...,
)::KN1DLiteResults
    return run_kn1d_lite(prepare_kn1d_lite(args...; kwargs...); fSH_source=fSH_source)
end

"""
    kn1d_lite_flux_matched(x, mu, Ti, Te, n, vxi, net_flux; rtol=1e-3, max_iter=6, kwargs...)

Run `kn1d_lite` with the incident boundary distribution *shape* taken from the
supplied boundary keywords (`boundary_temperature_eV`/`boundary_shift_ms`,
`fH_BC`, or a beam) and its *normalization* chosen so that the net inward
atomic flux at `x[1]`, `GammaxH[1]`, equals `net_flux` (m^-2 s^-1). The
one-way incident flux is iterated (capped proportional first step, then
secant, since with a volumetric `fSH_source` the net flux is affine rather
than proportional in Γ⁺); this converges in two or three solves.

Returns `(result, incident_flux, iterations, flux_ratio, converged)`.
"""
function kn1d_lite_flux_matched(
    x::AbstractVector{<:Real},
    mu::Real,
    Ti::AbstractVector{<:Real},
    Te::AbstractVector{<:Real},
    n::AbstractVector{<:Real},
    vxi::AbstractVector{<:Real},
    net_flux::Real;
    rtol::Real=1.0e-3,
    max_iter::Integer=6,
    fSH_source::Union{Nothing,Array{Float64,3}}=nothing,
    kwargs...,
)::NamedTuple
    target = Float64(net_flux)
    target > 0.0 || throw(ArgumentError("net_flux must be positive (inward)"))
    haskey(kwargs, :incident_flux) &&
        throw(ArgumentError("incident_flux is set by kn1d_lite_flux_matched; do not pass it"))

    gamma_plus = target
    g_prev = nothing
    net_prev = NaN
    result = nothing
    ratio = NaN
    iters = 0
    for it in 1:max_iter
        iters = it
        result = kn1d_lite(x, mu, Ti, Te, n, vxi, 0.0;
                           incident_flux=gamma_plus, fSH_source=fSH_source, kwargs...)
        net = result.GammaxH[1]
        ratio = net / target
        abs(ratio - 1.0) <= rtol && break
        # Net flux is affine in the incident flux (a·Γ⁺ + b, with b from any
        # volumetric source): proportional rescaling first, secant after.
        g_new = if g_prev === nothing || net == net_prev
            # A source flowing out through x[1] can make the first net flux
            # zero or negative; cap the proportional step (a huge Γ⁺ makes the
            # H-H collision iteration crawl) and let the secant finish.
            net > 0.0 ? gamma_plus * clamp(1.0 / ratio, 0.25, 4.0) : 2.0 * gamma_plus
        else
            gamma_plus + (target - net) * (gamma_plus - g_prev) / (net - net_prev)
        end
        g_prev, net_prev = gamma_plus, net
        gamma_plus = clamp(g_new, 0.1 * gamma_plus, 10.0 * gamma_plus)
    end
    converged = abs(ratio - 1.0) <= rtol
    converged || @warn "kn1d_lite_flux_matched: net flux ratio $(ratio) after $(iters) iterations"
    return (result=result, incident_flux=result.GammaxHBC, iterations=iters,
            flux_ratio=ratio, converged=converged)
end

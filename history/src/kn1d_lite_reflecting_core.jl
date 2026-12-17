# Retired from src/kn1d_lite.jl: reflecting (closed) inner boundary for
# kn1d_lite, used by the retired LCFS flux-matched UEDGE coupling.
# Not loaded by the package. See history/HISTORY.md.

"""
    mirror_kn1d_lite_profiles(x, Ti, Te, n, vxi)

Reflect a chord about its inner end `x[end]` to emulate a specularly reflecting
(closed) core boundary: neutrals leaving through `x[end]` re-enter with `vx -> -vx`.
Scalars are mirrored evenly and the ion velocity oddly. Returns
`(x, Ti, Te, n, vxi)` on the doubled domain `[x[1], 2x[end] - x[1]]`.
"""
function mirror_kn1d_lite_profiles(x, Ti, Te, n, vxi)
    x_f = _as_float_vector(x, "x")
    L = x_f[end]
    mir(v) = vcat(v, reverse(v[1:end-1]))
    return (
        vcat(x_f, 2L .- reverse(x_f[1:end-1])),
        mir(_as_float_vector(Ti, "Ti")),
        mir(_as_float_vector(Te, "Te")),
        mir(_as_float_vector(n, "n")),
        vcat(_as_float_vector(vxi, "vxi"), -reverse(_as_float_vector(vxi, "vxi")[1:end-1])),
    )
end

function _lin_weights(xs::Vector{Float64}, xq::Float64)
    j = clamp(searchsortedlast(xs, xq), 1, length(xs) - 1)
    w = clamp((xq - xs[j]) / (xs[j + 1] - xs[j]), 0.0, 1.0)
    return j, w
end

"""
    _fold_mirrored_result(r, L, mu)

Turn a left-injection solution `r` on the mirrored domain `[x0, 2L - x0]` into
the solution on `[x0, L]` with a specularly reflecting wall at `L`. For the
linear problem (fixed plasma, no H-H self-collision feedback) the reflected
solution is exactly `f(x, vx) + f(2L - x, -vx)`: the image term is the same
left-injection solution viewed from the mirrored end. Densities and sources
add, fluxes subtract, and `TH` is rebuilt from the summed energy moment.
"""
function _fold_mirrored_result(r::KN1DLiteResults, L::Float64, mu::Integer)::KN1DLiteResults
    nvx = length(r.vx)
    isapprox(r.vx, -reverse(r.vx); rtol=1e-10, atol=1e-14) ||
        throw(ErrorException("reflecting fold requires a vx mesh symmetric about 0"))
    xs = r.xH
    xo = filter(<=(L * (1.0 + 1.0e-12)), xs)
    xo[end] < L * (1.0 - 1.0e-12) && push!(xo, L)
    m_eV = mu * H_MASS / Q
    at(v, j, w) = (1.0 - w) * v[j] + w * v[j + 1]
    nx = length(xo)
    nH = similar(xo); G = similar(xo); VxH = similar(xo); TH = similar(xo)
    q = similar(xo); S = similar(xo)
    fH = zeros(Float64, length(r.vr), nvx, nx)
    for (k, xk) in enumerate(xo)
        ja, wa = _lin_weights(xs, xk)
        jb, wb = _lin_weights(xs, 2L - xk)
        na, nb = at(r.nH, ja, wa), at(r.nH, jb, wb)
        Ga, Gb = at(r.GammaxH, ja, wa), at(r.GammaxH, jb, wb)
        # energy density (eV m^-3) of each component: n (3/2 T + 1/2 m V^2)
        Ea = na * (1.5 * at(r.TH, ja, wa) + 0.5 * m_eV * at(r.VxH, ja, wa)^2)
        Eb = nb * (1.5 * at(r.TH, jb, wb) + 0.5 * m_eV * at(r.VxH, jb, wb)^2)
        nH[k] = na + nb
        G[k] = Ga - Gb
        VxH[k] = nH[k] > 0.0 ? G[k] / nH[k] : 0.0
        TH[k] = nH[k] > 0.0 ? ((Ea + Eb) / nH[k] - 0.5 * m_eV * VxH[k]^2) / 1.5 : 0.0
        q[k] = at(r.qxH_total, ja, wa) - at(r.qxH_total, jb, wb)
        S[k] = at(r.Sion, ja, wa) + at(r.Sion, jb, wb)
        @views fH[:, :, k] .= (1.0 - wa) .* r.fH[:, :, ja] .+ wa .* r.fH[:, :, ja + 1] .+
                              reverse((1.0 - wb) .* r.fH[:, :, jb] .+ wb .* r.fH[:, :, jb + 1]; dims=2)
    end
    return KN1DLiteResults(xo, r.vr, r.vx, r.Tnorm, fH, nH, G, VxH, TH, q, S, r.fHBC, r.GammaxHBC)
end

"""
    kn1d_lite_flux_matched(x, mu, Ti, Te, n, vxi, net_flux;
                           core_boundary=:open, rtol=1e-3, max_iter=6, kwargs...)

Run `kn1d_lite` with the incident boundary distribution *shape* taken from the
supplied boundary keywords (`boundary_temperature_eV`/`boundary_shift_ms`,
`fH_BC`, or a beam) and its *normalization* chosen so that the net inward
atomic flux at `x[1]`, `GammaxH[1]`, equals `net_flux` (m^-2 s^-1). The
one-way incident flux is iterated (proportional first step, then secant, since
with a volumetric `fSH_source` the net flux is affine rather than proportional
in Γ⁺); without H-H elastic collisions this converges in one or two steps.

`core_boundary=:reflect` makes `x[end]` a specularly reflecting wall: the chord
is mirrored about `x[end]` (see `mirror_kn1d_lite_profiles`), solved once with
left injection, and folded back onto `[x[1], x[end]]` as
`f(x, vx) + f(2x[end] - x, -vx)`. This is exact without H-H self-collisions and
a close approximation with them. In that
case the net flux at `x[1]` equals the total ionization on the chord, so
matching it to a fluid code's LCFS flux conserves core fueling.

Returns `(result, incident_flux, iterations, flux_ratio)`.
"""
function kn1d_lite_flux_matched(
    x::AbstractVector{<:Real},
    mu::Real,
    Ti::AbstractVector{<:Real},
    Te::AbstractVector{<:Real},
    n::AbstractVector{<:Real},
    vxi::AbstractVector{<:Real},
    net_flux::Real;
    core_boundary::Symbol=:open,
    rtol::Real=1.0e-3,
    max_iter::Integer=6,
    full_domain::Bool=false,
    fSH_source::Union{Nothing,Array{Float64,3}}=nothing,
    kwargs...,
)::NamedTuple
    target = Float64(net_flux)
    target > 0.0 || throw(ArgumentError("net_flux must be positive (inward)"))
    core_boundary in (:open, :reflect) ||
        throw(ArgumentError("core_boundary must be :open or :reflect"))
    haskey(kwargs, :incident_flux) &&
        throw(ArgumentError("incident_flux is set by kn1d_lite_flux_matched; do not pass it"))

    xmax = Float64(x[end])
    xs, Tis, Tes, ns, vxs = core_boundary == :reflect ?
        mirror_kn1d_lite_profiles(x, Ti, Te, n, vxi) :
        (x, Ti, Te, n, vxi)
    # The reflected half must be on the kinetic mesh, so never clip it.
    fd = full_domain || core_boundary == :reflect

    gamma_plus = target
    g_prev = nothing
    net_prev = NaN
    result = nothing
    ratio = NaN
    iters = 0
    for it in 1:max_iter
        iters = it
        result = kn1d_lite(xs, mu, Tis, Tes, ns, vxs, 0.0;
                           incident_flux=gamma_plus, full_domain=fd,
                           fSH_source=fSH_source, kwargs...)
        if core_boundary == :reflect
            result = _fold_mirrored_result(result, xmax, Int(mu))
        end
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

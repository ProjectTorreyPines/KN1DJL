using KN1DJl
using Statistics

include("uedge_state.jl")
include("efit_gfile.jl")

# =============================================================================
# UEDGE -> KN1D hybrid initialization (wall launch)
#
# For each core poloidal index a radial chord runs from UEDGE's outer wall,
# through the SOL and the LCFS, into the core. UEDGE supplies
#   * the plasma (n, Te, Ti, radial ion velocity) along the whole chord,
#   * the net atom recycling flux and T_a at the wall, and
#   * the poloidal atom source/sink in the SOL (atoms arriving along the
#     field-line direction, mostly from the divertor),
# and KN1D transports atoms kinetically along the chord. No UEDGE neutral
# quantity at or inside the LCFS is imposed: n_H, the LCFS flux and the core
# ionization source are KN1D predictions.
#
# Why this method: UEDGE's fluid neutrals have Knudsen number ~1-5 across the
# whole main-chamber SOL and ~30 at the LCFS, so its neutral density there is
# not a trustworthy boundary condition; its plasma and particle sources are.
# The retired alternatives are documented in history/HISTORY.md.
# =============================================================================

"""
    build_hybrid_chord(state, ix; core_extension_m=0.10, extension=:gradient,
                       extension_dx_m=0.005, min_temperature_eV=0.03)

Radial chord at UEDGE poloidal index `ix` (0-based), from the outer face of
the last real SOL cell (`x = 0`) through the LCFS to UEDGE's inner boundary,
then `core_extension_m` further into the core.

`x` is arc length along cell centres, increasing toward the core. Each UEDGE
cell occupies `[cell_edges[k], cell_edges[k+1]]` on the chord (edges halfway
between centres; `cell_edges[1] = 0` is the wall face and the LCFS is an
edge). `n` is the electron density (it sets the kinetic mesh and the
electron-impact rates) and `ni` the ion density (charge exchange, H-P
elastic, recombination). `vxi` is the radial ion velocity re-signed so
positive points inward. Beyond UEDGE's inner boundary the plasma is
extrapolated: `:gradient` continues the last 2 cm slope (capped at 1/3x-3x
the edge value), `:flat` holds it constant, `:none` stops at UEDGE's
boundary. Results converge within ~10 cm of extension; replace with measured
core profiles when available.

Returned UEDGE inputs: `wall_net_flux` (net inward atom flux through the
wall face, m^-2 s^-1), `wall_temperature_eV` (UEDGE `ta` in the wall cell),
`S_pol` (poloidal atom source per chord point, m^-3 s^-1; SOL only),
`S_pol_cell` (the same per UEDGE cell, for conservative injection) and `Ta`.

`S_pol` closes UEDGE's atom balance on the chord in KN1D's slab geometry:
`S_pol = dΓ_in/dx + S_ion - S_rec`. Because KN1D is a slab, any change of
radial face area (flux-tube convergence) is folded into `S_pol` so that
KN1D's flux reproduces UEDGE's. `S_geom_cell` is that geometric part
(slab minus true finite-volume divergence) and `core_area_ratio` is
A(LCFS)/A(UEDGE inner face): the convergence KN1D cannot represent inside
the LCFS, where there is no source.

Returned UEDGE comparison data (never used as inputs): `x_lcfs`,
`lcfs_net_flux`, `na_lcfs`, and `x_ued`/`na_ued`/`siz_ued` profiles.
`face_net_flux[k]` is UEDGE's net inward atom flux through
`cell_edges[k]` (the outer face of cell `k`); the full-KN1D hybrid matches it
at the limiter.
"""
function build_hybrid_chord(
    state::UEDGEState,
    ix::Integer;
    core_extension_m::Real=0.10,
    extension::Symbol=:gradient,
    extension_dx_m::Real=0.005,
    min_temperature_eV::Real=0.03,
)::NamedTuple
    extension in (:gradient, :flat, :none) ||
        throw(ArgumentError("extension must be :gradient, :flat or :none"))
    ny_total, nx_total = size(state.te)
    ixj = _uedge_index_to_julia(ix, nx_total, "ix")
    isep = separatrix_row(state)
    iwall = ny_total - 1                       # last real cell; row ny_total is the wall guard cell
    cells = collect(iwall:-1:2)                # wall -> core, skipping the core guard cell
    ctr(iy) = (state.rm[1, iy, ixj], state.zm[1, iy, ixj])
    face(iy, a, b) = (0.5 * (state.rm[a, iy, ixj] + state.rm[b, iy, ixj]),
                      0.5 * (state.zm[a, iy, ixj] + state.zm[b, iy, ixj]))
    d(p, q) = hypot(p[1] - q[1], p[2] - q[2])
    # Radial face area / 2π: R at the face midpoint times the face's poloidal length.
    area(iy, a, b) = face(iy, a, b)[1] * hypot(state.rm[a, iy, ixj] - state.rm[b, iy, ixj],
                                               state.zm[a, iy, ixj] - state.zm[b, iy, ixj])
    north_area(iy) = area(iy, 4, 5)
    south_area(iy) = area(iy, 2, 3)

    ncell = length(cells)
    xc = zeros(Float64, ncell)
    xc[1] = d(face(iwall, 4, 5), ctr(cells[1]))      # wall face = north face of the last cell
    for k in 2:ncell
        xc[k] = xc[k - 1] + d(ctr(cells[k - 1]), ctr(cells[k]))
    end
    edges = zeros(Float64, ncell + 1)
    for k in 1:(ncell - 1)
        edges[k + 1] = 0.5 * (xc[k] + xc[k + 1])
    end
    edges[end] = xc[end] + 0.5 * (xc[end] - xc[end - 1])
    kL = findfirst(==(isep), cells)
    x_lcfs = edges[kL]                               # north face of the last closed cell

    Tmin = Float64(min_temperature_eV)
    Ti = max.(state.ti[cells, ixj], Tmin)
    Te = max.(state.te[cells, ixj], Tmin)
    n = max.(state.ne[cells, ixj], 0.0)
    ni = max.(state.ni[cells, ixj], 0.0)
    vxi = -state.vyi[cells, ixj]                      # +y is outward; chord x points inward
    Ta = max.(state.ta[cells, ixj], Tmin)

    # UEDGE net inward atom flux through the north face of cell iy.
    Gin(iy) = -0.5 * (state.na[iy, ixj] + state.na[iy + 1, ixj]) * state.vya[iy, ixj]
    finite0(v) = isfinite(v) ? v : 0.0
    # Poloidal source = what radial transport does not supply, per unit chord
    # length: dΓ_in/dx + S_ion - S_rec. KN1D computes its own recombination
    # source, so UEDGE's must be removed here or it would be counted twice.
    S_cell = zeros(Float64, ncell)
    S_geom = zeros(Float64, ncell)
    for (k, iy) in enumerate(cells)
        iy > isep || continue
        w = edges[k + 1] - edges[k]
        Gn, Gs = Gin(iy), Gin(iy - 1)
        S_cell[k] = (Gs - Gn) / w + abs(finite0(state.siz[iy, ixj])) - abs(finite0(state.srec[iy, ixj]))
        An, As = north_area(iy), south_area(iy)
        S_geom[k] = ((Gs - Gn) - (As * Gs - An * Gn) / (0.5 * (An + As))) / w
    end

    # Prepend the wall face (x = 0) carrying wall-cell values.
    pre(v) = vcat(v[1], v)
    x = vcat(0.0, xc)
    Ti, Te, n, ni, vxi, Ta, S_pol = pre(Ti), pre(Te), pre(n), pre(ni), pre(vxi), pre(Ta), pre(S_cell)
    x_ued = copy(x)
    na_ued = pre(state.na[cells, ixj])
    siz_ued = pre(abs.(state.siz[cells, ixj]))

    if extension != :none && core_extension_m > 0
        L = x[end]
        xe = collect((L + extension_dx_m):extension_dx_m:(L + core_extension_m))
        ext(v) = if extension == :flat
            fill(v[end], length(xe))
        else
            i0 = min(something(findfirst(>=(L - 0.02), x), length(x) - 1), length(x) - 1)
            g = (v[end] - v[i0]) / (L - x[i0])
            clamp.(v[end] .+ g .* (xe .- L), v[end] / 3, 3 * v[end])
        end
        Ti, Te, n, ni = vcat(Ti, ext(Ti)), vcat(Te, ext(Te)), vcat(n, ext(n)), vcat(ni, ext(ni))
        vxi = vcat(vxi, zeros(length(xe)))
        Ta = vcat(Ta, fill(Ta[end], length(xe)))
        S_pol = vcat(S_pol, zeros(length(xe)))
        x = vcat(x, xe)
    end

    return (x=x, Ti=Ti, Te=Te, n=n, ni=ni, vxi=vxi, Ta=Ta, S_pol=S_pol, mu=2,
            cell_edges=edges, S_pol_cell=S_cell, S_geom_cell=S_geom,
            core_area_ratio=north_area(isep) / south_area(2),
            wall_net_flux=Gin(iwall), wall_temperature_eV=Ta[1], wall_Ti_eV=Ti[1],
            x_lcfs=x_lcfs, x_uedge_end=x_ued[end], lcfs_net_flux=Gin(isep), na_lcfs=state.na[isep, ixj],
            # net inward atom flux through each cell's outer face, at cell_edges[1:end-1]
            face_net_flux=[Gin(iy) for iy in cells],
            x_ued=x_ued, na_ued=na_ued, siz_ued=siz_ued,
            ix=Int(ix), ixj=ixj, cells=cells,
            r_wall=face(iwall, 4, 5)[1], z_wall=face(iwall, 4, 5)[2],
            r_cells=state.rm[1, cells, ixj], z_cells=state.zm[1, cells, ixj])
end

# Negative poloidal source -> loss frequency (1/s), per UEDGE cell.
_pol_loss_cell(chord)::Vector{Float64} =
    max.(-chord.S_pol_cell, 0.0) ./ max.(chord.na_ued[2:end], 1.0e8)

# The same on the chord points. Used only to set the kinetic mesh resolution;
# the solver gets the cell-conservative values from `_pol_loss_on_mesh`.
_pol_loss_rate(chord)::Vector{Float64} =
    vcat(max.(-chord.S_pol, 0.0)[1:length(chord.x_ued)] ./ max.(chord.na_ued, 1.0e8),
         zeros(length(chord.x) - length(chord.x_ued)))

# Loss frequency on the kinetic mesh, averaged over each node's control volume
# so it does not leak across the LCFS (see `_cell_average_on_nodes`).
_pol_loss_on_mesh(chord) = xk -> _cell_average_on_nodes(chord.cell_edges, _pol_loss_cell(chord), xk)

# Average of a piecewise-constant profile (`vals[k]` on `[edges[k], edges[k+1]]`,
# zero outside) over each node's trapezoid-rule control volume on `xk`. The
# trapezoid integral of the result over `xk` equals the exact integral of the
# profile over `[xk[1], xk[end]]`, and nothing leaks across a cell edge
# (e.g. from the last SOL cell into the core) by more than half a mesh cell.
function _cell_average_on_nodes(edges::AbstractVector{<:Real}, vals::AbstractVector{<:Real},
                                xk::AbstractVector{<:Real})::Vector{Float64}
    length(edges) == length(vals) + 1 || throw(DimensionMismatch("need one more edge than value"))
    function C(x)  # ∫_{edges[1]}^{x} profile
        acc = 0.0
        for k in eachindex(vals)
            lo, hi = edges[k], min(edges[k + 1], x)
            hi > lo && (acc += vals[k] * (hi - lo))
        end
        return acc
    end
    nk = length(xk)
    out = zeros(Float64, nk)
    for i in 1:nk
        lo = i == 1 ? xk[1] : 0.5 * (xk[i - 1] + xk[i])
        hi = i == nk ? xk[nk] : 0.5 * (xk[i] + xk[i + 1])
        out[i] = (C(hi) - C(lo)) / (hi - lo)
    end
    return out
end

# Positive poloidal source -> isotropic Maxwellian atom source on the kinetic
# mesh, normalized so ∫ fSH d³v equals the cell-conservative source density
# (see `_cell_average_on_nodes`). Its temperature is UEDGE's `ta` (atoms
# arriving from the divertor at UEDGE's closure temperature) or, with
# `temperature=:ti`, the local T_i.
function _pol_source_fSH(chord, mesh; temperature::Symbol=:uedge_ta)::Array{Float64,3}
    temperature in (:uedge_ta, :ti) || throw(ArgumentError("pol_source_temperature must be :uedge_ta or :ti"))
    xk = mesh.x
    Spos = _cell_average_on_nodes(chord.cell_edges, max.(chord.S_pol_cell, 0.0), xk)
    Tak = interp_1d(chord.x, temperature == :ti ? chord.Ti : chord.Ta, xk; fill_value="extrapolate")
    dv = VSpaceDifferentials(mesh.vr, mesh.vx)
    fSH = zeros(Float64, length(mesh.vr), length(mesh.vx), length(xk))
    for k in eachindex(xk)
        Spos[k] > 0.0 || continue
        M = create_shifted_maxwellian(mesh.vr, mesh.vx, [Tak[k]], [0.0], chord.mu, 1, mesh.Tnorm)[:, :, 1]
        norm = sum(dv.dvr_vol[i] * M[i, j] * dv.dvx[j] for i in axes(M, 1), j in axes(M, 2))
        fSH[:, :, k] .= M .* (Spos[k] / norm)
    end
    return fSH
end

# KN1D configuration for hybrid runs: the package default with a 3x finer
# spatial mesh (grid_fctr 0.1) and a finer velocity mesh (kinetic_h mesh_size
# 20, kinetic_h2 mesh_size 15; J. Dunsmore recommends >= 15 for full KN1D).
# Spatial: integrated results change by <1% on a further 3x refinement.
# Velocity (scan_velocity_mesh.jl, states 1 and 3, results/mesh_scan/): going
# from mesh_size 10 to 20 lowers core fueling by 9-18% and the LCFS flux
# ratio by 7-15% (medians over trusted chords); 15 -> 20 changes them by
# 1-4%, and 20 -> 30 on the outboard-midplane chord by <3% (peak height ~6%).
const HYBRID_CONFIG_PATH = joinpath(@__DIR__, "hybrid_config.json")

const HYBRID_WALL_LAUNCHES = (:mixed, :uedge_ta, :ti, :franck_condon)

# Default wall launch for a graphite (carbon) wall, e.g. DIII-D.
# Particle reflection of D on C from TRIM/SDTrimSP (W. Eckstein, IPP 9/132,
# 2002; EIRENE surface database, D on C): at 45 deg incidence R_N ~ 0.60,
# 0.45, 0.38, 0.33 at 10, 30, 50, 100 eV (normal incidence ~0.37-0.20). For
# main-chamber walls (T_i ~ 10-25 eV, incident energies ~20-60 eV, roughly
# isotropic) R_N ~ 0.35-0.5, consistent with the ~40% atomic fraction of
# recycling measured on DIII-D graphite between ELMs. R_E/R_N ~ 0.5: reflected
# atoms keep about half the incident energy, so charge-exchange atoms (mean
# energy 2 T_i) come back as a ~0.5 T_i Maxwellian. The rest of the flux is
# released as molecules and returns as Franck-Condon atoms (~3 eV).
const HYBRID_REFLECTION_FRACTION = 0.4
const HYBRID_REFLECTED_ENERGY_FRACTION = 0.5    # R_E / R_N
const HYBRID_FRANCK_CONDON_EV = 3.0

# Wall half-Maxwellian mix: a fraction `R` of the one-way flux at T_refl
# (reflected atoms) and 1-R at T_fc (Franck-Condon atoms from recycled
# molecules). Each component is normalized to unit one-way flux first.
function _mixed_launch_fHBC(mesh, mu::Integer, T_refl::Real, T_fc::Real, R::Real)::Matrix{Float64}
    0.0 <= R <= 1.0 || throw(ArgumentError("reflection_fraction must be in [0, 1]"))
    dv = VSpaceDifferentials(mesh.vr, mesh.vx)
    f = zeros(Float64, length(mesh.vr), length(mesh.vx))
    for (w, T) in ((R, T_refl), (1.0 - R, T_fc))
        w > 0.0 || continue
        M = create_shifted_maxwellian(mesh.vr, mesh.vx, [Float64(T)], [0.0], mu, 1, mesh.Tnorm)[:, :, 1]
        M[:, mesh.vx .< 0.0] .= 0.0
        flux = sum(dv.dvr_vol[i] * M[i, j] * mesh.vx[j] * dv.dvx[j]
                   for i in axes(M, 1), j in axes(M, 2) if mesh.vx[j] > 0.0)
        f .+= (w / flux) .* M
    end
    return f
end

"""
    run_hybrid_chord(state, ix; poloidal_source=true, pol_source_temperature=:uedge_ta,
                     wall_launch=:mixed,
                     franck_condon_eV=3.0, reflection_fraction=0.4,
                     reflected_energy_fraction=0.5,
                     core_extension_m=0.10, extension=:gradient,
                     truncate=1e-4, max_gen=100, config_path, ...)

Run KN1D_lite on one hybrid chord (see `build_hybrid_chord`). The incident
wall distribution is normalized so KN1D's *net* inward flux at the wall
equals UEDGE's; the core end is open. Returns
`(chord, result, incident_flux, converged, launch_T_eV)`.

`wall_launch` sets the shape of the incident wall half-Maxwellian:
- `:mixed` (default): a fraction `reflection_fraction` of the flux is atoms
  reflected from the wall, as a Maxwellian at `reflected_energy_fraction` x
  (incident energy 2 T_i) / 2 = 0.5 T_i(wall) by default; the rest are
  Franck-Condon atoms at `franck_condon_eV`. Defaults are for D on graphite
  (see `HYBRID_REFLECTION_FRACTION`).
- `:uedge_ta`: UEDGE's `ta` in the wall cell. UEDGE does not solve an atom
  temperature here: with `istgcon = 0` it sets `tg = rtg2ti * ti` (UEDGE
  manual Sec. 11.2), and the bundled states have `ta == 0.5 ti` exactly.
- `:ti`: the wall-cell ion temperature.
- `:franck_condon`: `franck_condon_eV`.
Comparing launches and reflection fractions gives the uncertainty from the
wall boundary condition (see `hybrid_chord_checks`).

`pol_source_temperature` is the temperature of the poloidal SOL atom source:
`:uedge_ta` (UEDGE's closure value, 0.5 T_i in the bundled states) or `:ti`.

`config_path` defaults to `HYBRID_CONFIG_PATH` (kinetic mesh `grid_fctr`
0.1). `truncate=1e-4` is required for particle balance: at 1e-2 the charge-exchange
generation series is cut short and ~20% of atoms are lost.
"""
function run_hybrid_chord(
    state::UEDGEState,
    ix::Integer;
    poloidal_source::Bool=true,
    pol_source_temperature::Symbol=:uedge_ta,
    wall_launch::Symbol=:mixed,
    franck_condon_eV::Real=HYBRID_FRANCK_CONDON_EV,
    reflection_fraction::Real=HYBRID_REFLECTION_FRACTION,
    reflected_energy_fraction::Real=HYBRID_REFLECTED_ENERGY_FRACTION,
    core_extension_m::Real=0.10,
    extension::Symbol=:gradient,
    truncate::Real=1.0e-4,
    max_gen::Integer=100,
    rtol::Real=1.0e-3,
    max_iter::Integer=8,
    config_path::AbstractString=HYBRID_CONFIG_PATH,
    jh::Union{Nothing,JohnsonHinnov}=nothing,
)::NamedTuple
    wall_launch in HYBRID_WALL_LAUNCHES ||
        throw(ArgumentError("wall_launch must be one of $(HYBRID_WALL_LAUNCHES)"))
    ch = build_hybrid_chord(state, ix; core_extension_m=core_extension_m, extension=extension)
    ch.wall_net_flux > 0.0 ||
        throw(ArgumentError("UEDGE net atom flux at the wall is outward at ix=$ix; cannot wall-launch"))
    base = (ni=ch.ni, truncate=truncate, max_gen=max_gen, full_domain=true, config_path=config_path, jh=jh)
    alpha = poloidal_source ? (alpha_pol_loss=_pol_loss_rate(ch), alpha_pol_loss_on_mesh=_pol_loss_on_mesh(ch)) : NamedTuple()
    # The kinetic mesh depends only on the plasma and the loss rate (not on the
    # boundary distribution), so build it once to lay distributions onto it.
    mesh = prepare_kn1d_lite(ch.x, ch.mu, ch.Ti, ch.Te, ch.n, ch.vxi, 1.0;
                             boundary_temperature_eV=1.0, alpha..., base...).kh.mesh
    launch, launch_T = if wall_launch == :mixed
        # Incident charge-exchange atoms carry mean energy 2 T_i; reflected ones
        # keep reflected_energy_fraction of it, i.e. a Maxwellian at half that.
        T_refl = reflected_energy_fraction * 2.0 * ch.wall_Ti_eV / 2.0
        fb = _mixed_launch_fHBC(mesh, ch.mu, T_refl, franck_condon_eV, reflection_fraction)
        # reported temperature: flux-weighted mean of the two components
        (fH_BC=fb,), reflection_fraction * T_refl + (1 - reflection_fraction) * franck_condon_eV
    else
        T = wall_launch == :uedge_ta ? ch.wall_temperature_eV :
            wall_launch == :ti ? ch.wall_Ti_eV : Float64(franck_condon_eV)
        (boundary_temperature_eV=T, boundary_shift_ms=0.0), T
    end
    fSH = poloidal_source ? _pol_source_fSH(ch, mesh; temperature=pol_source_temperature) : nothing
    fm = kn1d_lite_flux_matched(ch.x, ch.mu, ch.Ti, ch.Te, ch.n, ch.vxi, ch.wall_net_flux;
                                rtol=rtol, max_iter=max_iter, fSH_source=fSH, alpha...,
                                launch..., base...)
    return (chord=ch, result=fm.result, incident_flux=fm.incident_flux, converged=fm.converged,
            launch_T_eV=Float64(launch_T))
end

# =============================================================================
# Full KN1D (molecules + atoms) hybrid
#
# Same chord and plasma as the KN1D_lite hybrid, but solved with full `kn1d`,
# which launches D2 at the wall and follows molecules, dissociation and atoms.
# Geometry follows J. Dunsmore's recipe (DIII-D KN1D setup, Dec 2026):
#   * x = 0 is UEDGE's outer grid boundary (the same wall face as the lite
#     hybrid); xsep is the LCFS;
#   * the limiter sits `limiter_fraction` (default 2/3) of the way from the
#     separatrix to the wall;
#   * LC = pi q95 R0 in the limiter shadow (x < xlimiter) and 0 (= infinite,
#     no parallel loss) elsewhere.
# Calibration: GaugeH2 is tuned until KN1D's net inward hydrogen flux at the
# limiter (`GammaHLim` = 2 Gamma_H2 + Gamma_H) equals UEDGE's net inward atom
# flux through that same surface. UEDGE thus supplies only the source; KN1D
# predicts the LCFS flux and everything inside. (KN1D's wall recycles
# everything, so its net flux at x = 0 is zero and cannot be matched there.)
# UEDGE's poloidal SOL source and loss are applied only inward of the
# limiter: in the shadow, KN1D's limiter recycling already stands for the
# parallel-loss recycling, and adding UEDGE's poloidal source there would
# count it twice.
# =============================================================================

const HYBRID_GFILE = joinpath(@__DIR__, "g206345.03000")
const HYBRID_LIMITER_FRACTION = 2 / 3
const HYBRID_SOLVERS = (:full, :lite)

"""
    hybrid_connection_length(gfile=HYBRID_GFILE) -> Float64

Connection length in the limiter shadow, `pi * q95 * R0` (m), from an EFIT
g-file (q95 at psi_N = 0.95, R0 = RCENTR).
"""
function hybrid_connection_length(gfile::AbstractString=HYBRID_GFILE)::Float64
    g = read_gfile(gfile)
    q95 = g.qpsi[argmin(abs.(g.psin .- 0.95))]
    return pi * abs(q95) * g.rcentr
end

"""UEDGE's net inward atom flux through the chord surface at `x0` (linear between cell faces)."""
hybrid_face_flux_at(ch, x0::Real)::Float64 = interp_1d(ch.cell_edges[1:end-1], ch.face_net_flux, Float64(x0))

"""Chord limiter position: `limiter_fraction` of the way from the separatrix to the wall face (x = 0)."""
hybrid_limiter_x(ch, limiter_fraction::Real=HYBRID_LIMITER_FRACTION)::Float64 = (1 - limiter_fraction) * ch.x_lcfs

# Keep the poloidal source/loss (and its geometric part) only for x >= x0; a
# cell straddling x0 keeps the fraction of its width inside.
function _restrict_pol_source(ch, x0::Real)
    e = ch.cell_edges
    frac = [clamp((e[k + 1] - max(e[k], x0)) / (e[k + 1] - e[k]), 0.0, 1.0) for k in 1:(length(e) - 1)]
    S_pts = copy(ch.S_pol)
    S_pts[ch.x .< x0] .= 0.0
    return merge(ch, (S_pol_cell=ch.S_pol_cell .* frac, S_geom_cell=ch.S_geom_cell .* frac, S_pol=S_pts))
end

"""
    run_hybrid_chord_full(state, ix; poloidal_source=true, pol_source_temperature=:uedge_ta,
                          limiter_fraction=2/3, connection_length_m=hybrid_connection_length(),
                          core_extension_m=0.10, extension=:gradient, truncate=1e-4,
                          max_gen=100, rtol=0.01, max_iter=8, gauge_guess=nothing,
                          config_path=HYBRID_CONFIG_PATH)

Run full KN1D on one hybrid chord (see the block comment above). GaugeH2 is
found by secant iteration on `GammaHLim` until it is within `rtol` of UEDGE's
net inward atom flux at the limiter. `gauge_guess` (mTorr) seeds it; the
default scales with that target flux. Returns
`(chord, result, incident_flux, converged, launch_T_eV, solver, GaugeH2,
x_source, source_flux, calibration)` where `result` carries the atomic
profiles in the same fields as the lite hybrid (`xH, nH, GammaxH, Sion, TH`,
`GammaxHBC` = the matched source flux) plus `xH2, nH2, GammaxH2, GammaHLim`.
`chord` has the poloidal source already restricted to x >= xlimiter.
"""
function run_hybrid_chord_full(
    state::UEDGEState,
    ix::Integer;
    poloidal_source::Bool=true,
    pol_source_temperature::Symbol=:uedge_ta,
    limiter_fraction::Real=HYBRID_LIMITER_FRACTION,
    connection_length_m::Union{Nothing,Real}=nothing,
    core_extension_m::Real=0.10,
    extension::Symbol=:gradient,
    truncate::Real=1.0e-4,
    max_gen::Integer=100,
    rtol::Real=1.0e-2,
    max_iter::Integer=8,
    gauge_guess::Union{Nothing,Real}=nothing,
    config_path::AbstractString=HYBRID_CONFIG_PATH,
)::NamedTuple
    0 < limiter_fraction < 1 || throw(ArgumentError("limiter_fraction must be in (0, 1)"))
    ch0 = build_hybrid_chord(state, ix; core_extension_m=core_extension_m, extension=extension)
    xlim = hybrid_limiter_x(ch0, limiter_fraction)
    target = hybrid_face_flux_at(ch0, xlim)
    target > 0.0 ||
        throw(ArgumentError("UEDGE net atom flux at the limiter is outward at ix=$ix; cannot calibrate GaugeH2"))
    ch = poloidal_source ? _restrict_pol_source(ch0, xlim) :
         merge(ch0, (S_pol_cell=zero(ch0.S_pol_cell), S_geom_cell=zero(ch0.S_geom_cell), S_pol=zero(ch0.S_pol)))
    LC0 = connection_length_m === nothing ? hybrid_connection_length() : Float64(connection_length_m)
    x = collect(Float64, ch.x)
    LC = [xi < xlim ? LC0 : 0.0 for xi in x]
    extra = poloidal_source ?
        (alpha_pol_loss=_pol_loss_rate(ch), alpha_pol_loss_on_mesh=_pol_loss_on_mesh(ch),
         fSH_extra=mesh -> _pol_source_fSH(ch, mesh; temperature=pol_source_temperature)) : NamedTuple()
    function run_at(g)
        dir = mktempdir()
        try
            return kn1d(x, xlim, ch.x_lcfs, Float64(g), ch.mu, ch.Ti, ch.Te, ch.n, ch.vxi, LC, zeros(length(x));
                        truncate=Float64(truncate), max_gen=Int(max_gen), full_domain=true,
                        config_path=String(config_path), File=dir, ni=ch.ni, extra...)
        finally
            rm(dir; recursive=true, force=true)
        end
    end
    # GammaHLim is close to affine in GaugeH2: scale once, then secant.
    g = gauge_guess === nothing ? 1.1e-22 * target : Float64(gauge_guess)
    hist = NamedTuple{(:GaugeH2, :GammaHLim),Tuple{Float64,Float64}}[]
    r = nothing
    converged = false
    for _ in 1:max_iter
        r = run_at(g)
        push!(hist, (GaugeH2=g, GammaHLim=r.GammaHLim))
        if abs(r.GammaHLim / target - 1) <= rtol
            converged = true
            break
        end
        gnew = if length(hist) >= 2 && hist[end].GammaHLim != hist[end - 1].GammaHLim
            a, b = hist[end - 1], hist[end]
            b.GaugeH2 + (target - b.GammaHLim) * (b.GaugeH2 - a.GaugeH2) / (b.GammaHLim - a.GammaHLim)
        else
            NaN
        end
        g = isfinite(gnew) && gnew > 0 ? gnew :
            (r.GammaHLim > 0 ? g * target / r.GammaHLim : 10g)
    end
    converged || @warn "full KN1D GaugeH2 calibration did not reach rtol at ix=$ix" hist
    res = (xH=r.xH, nH=r.nH, GammaxH=r.GammaxH, Sion=r.Sion, TH=r.TH, GammaxHBC=target,
           xH2=r.xH2, nH2=r.nH2, GammaxH2=r.GammaxH2, GammaHLim=r.GammaHLim)
    return (chord=ch, result=res, incident_flux=r.GammaHLim, converged=converged, launch_T_eV=NaN,
            solver=:full, GaugeH2=hist[end].GaugeH2, x_source=xlim, source_flux=target, calibration=hist)
end

"""
    log10_rms_error(model_x, model_y, target_x, target_y; x_min=-Inf, x_max=Inf)

RMS of log10(model/target) at the target points in `[x_min, x_max]` (model
linearly interpolated). 0.1 ≈ 26% typical mismatch; 0.06 ≈ 15%.
"""
function log10_rms_error(model_x, model_y, target_x, target_y; x_min::Real=-Inf, x_max::Real=Inf)::Float64
    m = interp_1d(model_x, model_y, target_x; fill_value="extrapolate")
    ok = isfinite.(m) .& isfinite.(target_y) .& (m .> 0.0) .& (target_y .> 0.0) .&
         (target_x .>= x_min) .& (target_x .<= x_max)
    count(ok) >= 1 || return NaN
    e = log10.(m[ok] ./ target_y[ok])
    return sqrt(sum(e .^ 2) / length(e))
end

_trapz(x, y) = length(x) < 2 ? 0.0 : sum(0.5 .* (y[2:end] .+ y[1:end-1]) .* diff(x))
# ∫ y dx over [a, b] for samples (x, y), with the integrand interpolated at both
# ends so that adjacent segments sum exactly to the whole-profile integral.
function _segment_integral(x::AbstractVector, y::AbstractVector, a::Real, b::Real)::Float64
    lo, hi = max(a, x[1]), min(b, x[end])
    lo < hi || return 0.0
    inner = (x .> lo) .& (x .< hi)
    xs = vcat(lo, x[inner], hi)
    ys = vcat(interp_1d(x, y, lo), y[inner], interp_1d(x, y, hi))
    return _trapz(xs, ys)
end
_segment_integral(r, a::Real, b::Real) = _segment_integral(r.xH, r.Sion, a, b)

# Ionization-weighted mean depth inside the LCFS over [x_lcfs, b].
function _penetration_depth(x, S, x_lcfs::Real, b::Real)::Float64
    tot = _segment_integral(x, S, x_lcfs, b)
    tot > 0.0 || return NaN
    return _segment_integral(x, S .* (x .- x_lcfs), x_lcfs, b) / tot
end

# Max of S inside (x_lcfs, b] relative to S at the LCFS.
function _peak_ratio(x, S, x_lcfs::Real, b::Real)::Float64
    inside = (x .> x_lcfs) .& (x .<= b)
    any(inside) || return NaN
    return maximum(S[inside]) / interp_1d(x, S, x_lcfs)
end

# Defaults for the per-chord trust flag (see `hybrid_chord_metrics`).
const HYBRID_MAX_POL_SOURCE_SHARE = 0.5
const HYBRID_MAX_GEOM_SHARE = 0.2

"""
    hybrid_chord_metrics(run; max_pol_source_share=HYBRID_MAX_POL_SOURCE_SHARE,
                         max_geom_share=HYBRID_MAX_GEOM_SHARE) -> NamedTuple

Per-chord results of a hybrid run.

Agreement with UEDGE (for diagnosis; UEDGE's fluid neutrals are not ground
truth inside the LCFS):
- `lcfs_flux_ratio`: KN1D / UEDGE net inward atom flux through the LCFS
- `nH_lcfs_ratio`: KN1D n_H / UEDGE n_a at the LCFS
- `err_nH_sol`, `err_nH_core`, `err_Sion_core`: `log10_rms_error` in the
  SOL and inside the LCFS (UEDGE domain only)
- `core_ion_ratio`: KN1D / UEDGE ionization integrated from the LCFS to
  UEDGE's inner boundary

Core fueling (what a core transport model sees), KN1D and UEDGE side by side:
- `core_fueling`: KN1D ionization inside the LCFS, whole chord (m^-2 s^-1)
- `core_fueling_uedge`: UEDGE ionization from the LCFS to its inner boundary
- `penetration_depth_m`, `penetration_depth_uedge_m`: ionization-weighted
  mean depth inside the LCFS
- `sion_peak_ratio`, `sion_peak_ratio_uedge`: max ionization inside the LCFS
  / ionization at the LCFS
  Both shape metrics use the same window for both models: from the LCFS to
  the centre of UEDGE's second-innermost cell, excluding UEDGE's innermost
  cell, which its core boundary condition shapes.

Fate of the launched atoms: `frac_ion_sol`, `frac_ion_core`, `frac_ion_deep`,
`frac_back_to_wall`, as fractions of the matched source flux `GammaxHBC`.
For the full-KN1D solver the source is the net flux at the limiter, so
`frac_ion_sol` counts ionization between the limiter and the LCFS and
`frac_back_to_wall` is NaN (KN1D's wall recycles everything).

Full KN1D only (NaN for the lite solver): `GaugeH2` (calibrated, mTorr) and
`nH2_lcfs_ratio` (n_H2 / n_H at the LCFS).

Trust in the 1D picture:
- `pol_source_share`: poloidal source / (matched source flux + poloidal
  source; the matched flux is the wall flux for the lite solver and the
  limiter flux for the full solver). High
  near the X-point, where atoms arrive along the field and a radial chord is
  a poor model.
- `geom_share`: flux-tube convergence folded into the SOL source (|∫ S_geom|)
  / the same denominator.
- `core_area_ratio`: A(LCFS)/A(UEDGE inner face), the convergence KN1D's slab
  cannot represent inside the LCFS.
- `trusted`: converged, `pol_source_share <= max_pol_source_share` and
  `geom_share <= max_geom_share`.
"""
function hybrid_chord_metrics(run; max_pol_source_share::Real=HYBRID_MAX_POL_SOURCE_SHARE,
                              max_geom_share::Real=HYBRID_MAX_GEOM_SHARE)::NamedTuple
    ch, r = run.chord, run.result
    sol = ch.x_ued .<= ch.x_lcfs
    core = ch.x_ued .>= ch.x_lcfs
    in_ued = r.xH .<= ch.x_uedge_end
    xr, nH, S = r.xH[in_ued], r.nH[in_ued], r.Sion[in_ued]
    G0 = r.GammaxHBC
    xl, xe = ch.x_lcfs, ch.x_uedge_end
    full = get(run, :solver, :lite) == :full
    x_src = get(run, :x_source, 0.0)                    # where the matched source enters
    w = diff(ch.cell_edges)
    pol_in = sum(max.(ch.S_pol_cell, 0.0) .* w)
    denom = get(run, :source_flux, ch.wall_net_flux) + pol_in
    # Shape metrics stop at the centre of UEDGE's second-innermost cell for both
    # models: UEDGE's innermost cell is shaped by its core boundary condition.
    x_shape = ch.x_ued[end - 1]
    fuel_u = _segment_integral(ch.x_ued, ch.siz_ued, xl, xe)
    pol_share = pol_in / denom
    geom_share = abs(sum(ch.S_geom_cell .* w)) / denom
    return (
        ix=ch.ix,
        lcfs_flux_ratio=interp_1d(r.xH, r.GammaxH, xl) / ch.lcfs_net_flux,
        nH_lcfs_ratio=interp_1d(r.xH, r.nH, xl) / ch.na_lcfs,
        err_nH_sol=log10_rms_error(xr, nH, ch.x_ued[sol], ch.na_ued[sol]),
        err_nH_core=log10_rms_error(xr, nH, ch.x_ued[core], ch.na_ued[core]),
        err_Sion_core=log10_rms_error(xr, S, ch.x_ued[core], ch.siz_ued[core]),
        core_ion_ratio=_segment_integral(r, xl, xe) / fuel_u,
        core_fueling=_segment_integral(r, xl, Inf),
        core_fueling_uedge=fuel_u,
        penetration_depth_m=_penetration_depth(r.xH, r.Sion, xl, x_shape),
        penetration_depth_uedge_m=_penetration_depth(ch.x_ued, ch.siz_ued, xl, x_shape),
        sion_peak_ratio=_peak_ratio(r.xH, r.Sion, xl, x_shape),
        sion_peak_ratio_uedge=_peak_ratio(ch.x_ued, ch.siz_ued, xl, x_shape),
        frac_ion_sol=_segment_integral(r, x_src, xl) / G0,
        frac_ion_core=_segment_integral(r, xl, xe) / G0,
        frac_ion_deep=_segment_integral(r, xe, Inf) / G0,
        frac_back_to_wall=full ? NaN : (G0 - r.GammaxH[1]) / G0,
        wall_flux=ch.wall_net_flux,
        lcfs_flux_uedge=ch.lcfs_net_flux,
        launch_T_eV=run.launch_T_eV,
        pol_source_share=pol_share,
        geom_share=geom_share,
        core_area_ratio=ch.core_area_ratio,
        GaugeH2=get(run, :GaugeH2, NaN),
        nH2_lcfs_ratio=full ? interp_1d(r.xH2, r.nH2, xl) / interp_1d(r.xH, r.nH, xl) : NaN,
        converged=run.converged,
        trusted=run.converged && pol_share <= max_pol_source_share && geom_share <= max_geom_share,
    )
end

"""
    run_uedge_kn1d_hybrid(state_or_path; solver=:full, ixs=core_poloidal_indices(state),
                          mapper=map, kwargs...)

Run the hybrid on every core chord (or `ixs`, 0-based). `solver=:full` uses
`run_hybrid_chord_full` (molecules + atoms, GaugeH2 calibrated to UEDGE's net
atom flux at the limiter); `solver=:lite` uses the KN1D_lite wall launch
`run_hybrid_chord`. Chords whose UEDGE net atom flux at the source surface
(limiter for :full, wall for :lite) points outward cannot be run and are listed
in `skipped`. Keyword arguments go to the chord solver.

`mapper` runs the chords: pass `Distributed.pmap` (after loading this file on
every worker) to run them in parallel.

Returns `(state, runs, metrics, skipped, solver)`; `metrics` is a vector of
`hybrid_chord_metrics` rows in the same order as `runs`.
"""
function run_uedge_kn1d_hybrid(
    state::UEDGEState;
    solver::Symbol=:full,
    ixs::AbstractVector{<:Integer}=core_poloidal_indices(state),
    mapper=map,
    kwargs...,
)::NamedTuple
    solver in HYBRID_SOLVERS || throw(ArgumentError("solver must be one of $(HYBRID_SOLVERS)"))
    kw = values(kwargs)
    lf = get(kw, :limiter_fraction, HYBRID_LIMITER_FRACTION)
    source_flux(ix) = (ch = build_hybrid_chord(state, ix; core_extension_m=0.0);
                       solver == :full ? hybrid_face_flux_at(ch, hybrid_limiter_x(ch, lf)) : ch.wall_net_flux)
    skipped = [ix for ix in ixs if source_flux(ix) <= 0.0]
    todo = [ix for ix in ixs if !(ix in skipped)]
    isempty(skipped) || @warn "Skipped chords with outward UEDGE source flux" solver skipped
    f = solver == :full ? (ix -> run_hybrid_chord_full(state, ix; kw...)) : (ix -> run_hybrid_chord(state, ix; kw...))
    runs = collect(NamedTuple, mapper(f, todo))
    return (state=state, runs=runs, metrics=[hybrid_chord_metrics(r) for r in runs], skipped=skipped, solver=solver)
end

run_uedge_kn1d_hybrid(path::AbstractString; kwargs...) = run_uedge_kn1d_hybrid(load_uedge_state(path); kwargs...)

"""
    write_hybrid_metrics_csv(path, metrics)

Write per-chord `hybrid_chord_metrics` rows as CSV.
"""
function write_hybrid_metrics_csv(path::AbstractString, metrics)::Nothing
    isempty(metrics) && return nothing
    cols = collect(keys(first(metrics)))
    open(path, "w") do io
        println(io, join(cols, ","))
        for m in metrics
            println(io, join((string(getfield(m, c)) for c in cols), ","))
        end
    end
    return nothing
end

"""Medians of the numeric per-chord metrics."""
function summarize_hybrid_metrics(metrics)::NamedTuple
    m1 = first(metrics)
    cols = filter(c -> c != :ix && getfield(m1, c) isa Real && !(getfield(m1, c) isa Bool), collect(keys(m1)))
    med(v) = isempty(v) ? NaN : median(v)   # NaN for a column undefined for this solver
    vals = map(c -> med(filter(isfinite, [Float64(getfield(m, c)) for m in metrics])), cols)
    return NamedTuple{Tuple(cols)}(Tuple(vals))
end

"""
    representative_chords(state; ixs=core_poloidal_indices(state)) -> Vector{Int}

Up to three distinct 0-based chords for spot checks: outboard midplane (max
R at the LCFS), top (max Z at the LCFS) and the last core cell before the
X-point (`ixpt2`), restricted to `ixs`.
"""
function representative_chords(state::UEDGEState; ixs::AbstractVector{<:Integer}=core_poloidal_indices(state))::Vector{Int}
    isep = separatrix_row(state)
    R(ix) = state.rm[1, isep, ix + 1]
    Z(ix) = state.zm[1, isep, ix + 1]
    picks = Int[ixs[argmax(R.(ixs))], ixs[argmax(Z.(ixs))]]
    state.ixpt2 in ixs && push!(picks, state.ixpt2)
    return unique(picks)
end

"""
    hybrid_chord_checks(state, ix; solver=:full, grid_refine=3, truncate_refine=10,
                        mapper=map, kwargs...)

Re-run one chord with numerical and boundary-condition variations and report
each variation's relative change from the baseline (`kwargs` go to the chord
solver for every run). Both solvers:

- `:mesh`: kinetic mesh `grid_fctr / grid_refine`
- `:truncate`: `truncate / truncate_refine`
- `:pol_source_ti`: poloidal SOL source injected at T_i instead of UEDGE's `ta`

`solver=:full` (`run_hybrid_chord_full`; GaugeH2 is re-calibrated each run,
seeded with the baseline value):

- `:limiter_half`: limiter halfway between separatrix and wall (default 2/3)
- `:lc_half`, `:lc_double`: shadow connection length x0.5 and x2

`solver=:lite` (`run_hybrid_chord`):

- `:refl_low`, `:refl_high`: reflection fraction 0.25 and 0.55 (the TRIM
  range for D on carbon at 10-100 eV, see `HYBRID_REFLECTION_FRACTION`)
- `:launch_uedge_ta`, `:launch_franck_condon`, `:launch_ti`: other wall launches

Numerical checks (`:mesh`, `:truncate`) should change results by a few
percent at most; the others are the uncertainty from the boundary
condition. `mapper` runs the variants (e.g. `Distributed.pmap`). Returns a
vector of rows `(ix, check, d_core_fueling, d_lcfs_flux, d_penetration_depth,
d_sion_peak_ratio)`.
"""
function hybrid_chord_checks(state::UEDGEState, ix::Integer; solver::Symbol=:full, grid_refine::Real=3,
                             truncate_refine::Real=10, mapper=map, kwargs...)::Vector{NamedTuple}
    solver in HYBRID_SOLVERS || throw(ArgumentError("solver must be one of $(HYBRID_SOLVERS)"))
    kw = values(kwargs)
    cfg_path = get(kw, :config_path, HYBRID_CONFIG_PATH)
    cfg = KN1DJl.get_json(cfg_path)
    cfg["kinetic_h"]["grid_fctr"] = cfg["kinetic_h"]["grid_fctr"] / grid_refine
    # Next to this file, so Distributed workers on this machine can read it.
    fine_path = joinpath(@__DIR__, "results", ".check_config_$(getpid())_$(ix)_$(rand(UInt32)).json")
    mkpath(dirname(fine_path))
    open(io -> KN1DJl.JSON.print(io, cfg), fine_path, "w")

    chord = solver == :full ? run_hybrid_chord_full : run_hybrid_chord
    base = chord(state, ix; kw...)
    m0 = hybrid_chord_metrics(base)
    common = [
        :mesh => (config_path=fine_path,),
        :truncate => (truncate=get(kw, :truncate, 1.0e-4) / truncate_refine,),
        :pol_source_ti => (pol_source_temperature=:ti,),
    ]
    variants = if solver == :full
        LC0 = something(get(kw, :connection_length_m, nothing), hybrid_connection_length())
        seed = (gauge_guess=base.GaugeH2,)
        [map(v -> v.first => merge(seed, v.second), common);
         :limiter_half => (seed..., limiter_fraction=0.5);
         :lc_half => (seed..., connection_length_m=0.5LC0);
         :lc_double => (seed..., connection_length_m=2LC0)]
    else
        [common;
         :refl_low => (wall_launch=:mixed, reflection_fraction=0.25);
         :refl_high => (wall_launch=:mixed, reflection_fraction=0.55);
         :launch_uedge_ta => (wall_launch=:uedge_ta,);
         :launch_franck_condon => (wall_launch=:franck_condon,);
         :launch_ti => (wall_launch=:ti,)]
    end
    rel(a, b) = b == 0 || !isfinite(b) ? NaN : a / b - 1.0
    try
        return collect(NamedTuple, mapper(variants) do (name, over)
            m = hybrid_chord_metrics(chord(state, ix; merge(kw, over)...))
            (ix=Int(ix), check=name,
             d_core_fueling=rel(m.core_fueling, m0.core_fueling),
             d_lcfs_flux=rel(m.lcfs_flux_ratio, m0.lcfs_flux_ratio),
             d_penetration_depth=rel(m.penetration_depth_m, m0.penetration_depth_m),
             d_sion_peak_ratio=rel(m.sion_peak_ratio, m0.sion_peak_ratio))
        end)
    finally
        rm(fine_path; force=true)
    end
end

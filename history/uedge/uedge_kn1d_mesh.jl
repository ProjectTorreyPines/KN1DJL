using HDF5
using KN1DJl

"""
    UEDGEState

In-memory view of a UEDGE state file. HDF5.jl presents the file's C-order
datasets with reversed dimensions, so cell profiles are stored here as
`[y, x]` and geometry/field arrays as `[center_or_corner, y, x]`.
"""
struct UEDGEState
    nx::Int
    ny::Int
    ixpt1::Int
    ixpt2::Int
    iysptrx::Int
    ixtop::Int
    geometry::String
    rm::Array{Float64,3}
    zm::Array{Float64,3}
    bpol::Array{Float64,3}
    bphi::Array{Float64,3}
    btot::Array{Float64,3}
    te::Matrix{Float64}
    ti::Matrix{Float64}
    ta::Matrix{Float64}
    ne::Matrix{Float64}
    ni::Matrix{Float64}
    na::Matrix{Float64}
    vpi::Matrix{Float64}
    vpa::Matrix{Float64}
    vyi::Matrix{Float64}
    vya::Matrix{Float64}
    siz::Matrix{Float64}
    srec::Matrix{Float64}
    scx::Matrix{Float64}
    vol::Matrix{Float64}
end

struct UEDGEKN1DPoloidalCorrection
    S_diff::Matrix{Float64}
    S_conv::Matrix{Float64}
    S_total::Matrix{Float64}
    Sion_corrected::Matrix{Float64}
    D_pol::Float64
end

struct UEDGEKN1DInputs
    x::Vector{Float64}
    map_x::Vector{Float64}
    mu::Int
    Ti::Vector{Float64}
    Te::Vector{Float64}
    n::Vector{Float64}
    vxi::Vector{Float64}
    incident_n0::Float64
    incident_energy_eV::Float64
    # Legacy mono-energetic-equivalent characteristic energy (thermal + capped
    # flow energy). Retained for diagnostics; the boundary condition itself is
    # now built from incident_temperature_eV/incident_drift_velocity_ms as a
    # shifted half-Maxwellian rather than a single energy bin.
    incident_temperature_eV::Float64
    incident_drift_velocity_ms::Float64
    ix::Int
    iysptrx::Int
    y_indices::Vector{Int}
    rsep::Float64
    zsep::Float64
    geometry::String
end

struct FUSERhoTorProfiles
    rho_tor_norm::Vector{Float64}
    Te::Vector{Float64}
    Ti::Vector{Float64}
    n::Vector{Float64}
    profile_index::Int
    profile_time::Float64
end

struct UEDGEKN1DGridResults
    nH::Matrix{Float64}
    TH::Matrix{Float64}
    GammaxH::Matrix{Float64}
    Sion::Matrix{Float64}
    chord_ixs::Vector{Int}
    chord_y_indices::Vector{Vector{Int}}
end

struct UEDGEApproxGeometry
    rz_area::Matrix{Float64}
    toroidal_volume::Matrix{Float64}
    face_length::Array{Float64,3}
    face_mid_r::Array{Float64,3}
    face_mid_z::Array{Float64,3}
    face_normal_r::Array{Float64,3}
    face_normal_z::Array{Float64,3}
end

function _read_int(h, name::AbstractString)::Int
    value = read(h[name])
    return value isa Number ? Int(value) : Int(only(vec(value)))
end
_read_float_array(h, name::AbstractString) = Array{Float64}(read(h[name]))
function _read_optional_matrix(h, name::AbstractString, shape::Tuple{Int,Int})::Matrix{Float64}
    haskey(h, name) && return _read_float_array(h, name)
    return fill(NaN, shape)
end

function _uedge_index_to_julia(i::Integer, n::Integer, name::AbstractString)::Int
    j = Int(i) + 1
    1 <= j <= n || throw(ArgumentError("$name=$i maps to Julia index $j outside 1:$n"))
    return j
end

function load_uedge_state(path::AbstractString)::UEDGEState
    h5open(path, "r") do h
        nx = _read_int(h, "nx")
        ny = _read_int(h, "ny")
        te = _read_float_array(h, "te")
        shape = size(te)
        return UEDGEState(
            nx,
            ny,
            _read_int(h, "ixpt1"),
            _read_int(h, "ixpt2"),
            _read_int(h, "iysptrx"),
            _read_int(h, "ixtop"),
            String(read(h["geometry"])),
            _read_float_array(h, "rm"),
            _read_float_array(h, "zm"),
            _read_float_array(h, "bpol"),
            _read_float_array(h, "bphi"),
            _read_float_array(h, "btot"),
            te,
            _read_float_array(h, "ti"),
            _read_float_array(h, "ta"),
            _read_float_array(h, "ne"),
            _read_float_array(h, "ni"),
            _read_float_array(h, "na"),
            _read_float_array(h, "vpi"),
            _read_float_array(h, "vpa"),
            _read_float_array(h, "vyi"),
            _read_float_array(h, "vya"),
            _read_optional_matrix(h, "siz", shape),
            _read_optional_matrix(h, "srec", shape),
            _read_optional_matrix(h, "scx", shape),
            _read_optional_matrix(h, "vol", shape),
        )
    end
end

function _ordered_cell_corners(state::UEDGEState, iy::Int, ix::Int)::Tuple{Vector{Float64},Vector{Float64}}
    r = Float64.(state.rm[2:5, iy, ix])
    z = Float64.(state.zm[2:5, iy, ix])
    if !all(isfinite, r) || !all(isfinite, z)
        return Float64[], Float64[]
    end

    rc = sum(r) / length(r)
    zc = sum(z) / length(z)
    order = sortperm([atan(z[k] - zc, r[k] - rc) for k in eachindex(r)])
    r = r[order]
    z = z[order]
    _polygon_signed_area(r, z) < 0.0 && (reverse!(r); reverse!(z))
    return r, z
end

function _polygon_signed_area(r::AbstractVector{<:Real}, z::AbstractVector{<:Real})::Float64
    length(r) == length(z) || throw(DimensionMismatch("r and z must have the same length"))
    length(r) >= 3 || return NaN
    area2 = 0.0
    for i in eachindex(r)
        j = i == lastindex(r) ? firstindex(r) : i + 1
        area2 += Float64(r[i]) * Float64(z[j]) - Float64(r[j]) * Float64(z[i])
    end
    return 0.5 * area2
end

function approximate_uedge_geometry(state::UEDGEState)::UEDGEApproxGeometry
    grid_shape = size(state.te)
    rz_area = fill(NaN, grid_shape)
    toroidal_volume = fill(NaN, grid_shape)
    face_length = fill(NaN, 4, grid_shape...)
    face_mid_r = fill(NaN, 4, grid_shape...)
    face_mid_z = fill(NaN, 4, grid_shape...)
    face_normal_r = fill(NaN, 4, grid_shape...)
    face_normal_z = fill(NaN, 4, grid_shape...)

    for ix in axes(state.te, 2), iy in axes(state.te, 1)
        r, z = _ordered_cell_corners(state, iy, ix)
        length(r) == 4 || continue

        area = abs(_polygon_signed_area(r, z))
        isfinite(area) && area > 0.0 || continue
        rz_area[iy, ix] = area
        rcenter = state.rm[1, iy, ix]
        if isfinite(rcenter)
            toroidal_volume[iy, ix] = 2.0 * π * rcenter * area
        end

        for face in 1:4
            next_face = face == 4 ? 1 : face + 1
            dr = r[next_face] - r[face]
            dz = z[next_face] - z[face]
            length_face = hypot(dr, dz)
            isfinite(length_face) && length_face > 0.0 || continue

            face_length[face, iy, ix] = length_face
            face_mid_r[face, iy, ix] = 0.5 * (r[face] + r[next_face])
            face_mid_z[face, iy, ix] = 0.5 * (z[face] + z[next_face])
            # Corners are ordered counter-clockwise, so this is the outward normal.
            face_normal_r[face, iy, ix] = dz / length_face
            face_normal_z[face, iy, ix] = -dr / length_face
        end
    end

    return UEDGEApproxGeometry(
        rz_area,
        toroidal_volume,
        face_length,
        face_mid_r,
        face_mid_z,
        face_normal_r,
        face_normal_z,
    )
end

function approximate_uedge_geometry(path::AbstractString)::UEDGEApproxGeometry
    return approximate_uedge_geometry(load_uedge_state(path))
end

function _select_poloidal_index(state::UEDGEState; target_z::Real=1.6)::Int
    nx_total = size(state.te, 2)
    iy_sep = _uedge_index_to_julia(state.iysptrx, size(state.te, 1), "iysptrx")
    first_ix = clamp(_uedge_index_to_julia(state.ixpt1, nx_total, "ixpt1") + 1, 1, nx_total)
    last_ix = clamp(_uedge_index_to_julia(state.ixpt2, nx_total, "ixpt2") - 1, 1, nx_total)
    first_ix <= last_ix || (first_ix, last_ix = 1, nx_total)

    zcenter = @view state.zm[1, iy_sep, first_ix:last_ix]
    offset = argmin(abs.(zcenter .- Float64(target_z)))
    return first_ix + offset - 1
end

function _core_poloidal_indices(state::UEDGEState)::Vector{Int}
    nx_total = size(state.te, 2)
    first_ix = clamp(_uedge_index_to_julia(state.ixpt1, nx_total, "ixpt1") + 1, 1, nx_total)
    last_ix = clamp(_uedge_index_to_julia(state.ixpt2, nx_total, "ixpt2") - 1, 1, nx_total)
    first_ix <= last_ix || return collect(1:nx_total)
    return collect(first_ix:last_ix)
end

function _evenly_spaced_indices(values::Vector{Int}, n::Integer)::Vector{Int}
    n_i = Int(n)
    n_i >= 1 || throw(ArgumentError("nchords must be positive"))
    n_i >= length(values) && return copy(values)

    chosen = Int[]
    for k in 1:n_i
        idx = 1 + round(Int, (k - 1) * (length(values) - 1) / max(n_i - 1, 1))
        push!(chosen, values[idx])
    end
    return unique(chosen)
end

function _hotter_closed_flux_indices(state::UEDGEState, ix::Int, iy_sep::Int)::Vector{Int}
    ny_total = size(state.te, 1)
    left = max(1, iy_sep - 3):max(1, iy_sep - 1)
    right = min(ny_total, iy_sep + 1):min(ny_total, iy_sep + 3)
    left_te = isempty(left) ? -Inf : sum(@view state.te[left, ix]) / length(left)
    right_te = isempty(right) ? -Inf : sum(@view state.te[right, ix]) / length(right)
    return left_te >= right_te ? collect(iy_sep:-1:1) : collect(iy_sep:ny_total)
end

function _unique_monotonic_chord_points(x::Vector{Float64}, y_indices::Vector{Int})::Tuple{Vector{Float64},Vector{Int}}
    keep = trues(length(x))
    for i in 2:length(x)
        keep[i] = x[i] > x[i - 1]
    end
    return x[keep], y_indices[keep]
end

function _chord_x_coordinates(
    state::UEDGEState,
    y_indices::Vector{Int},
    ix::Int,
    iy_sep::Int;
    chord_distance::Symbol,
)::Tuple{Vector{Float64},Vector{Int}}
    rsep = state.rm[1, iy_sep, ix]
    zsep = state.zm[1, iy_sep, ix]

    if chord_distance == :straight_line
        x = [hypot(state.rm[1, iy, ix] - rsep, state.zm[1, iy, ix] - zsep) for iy in y_indices]
        order = sortperm(x)
        return _unique_monotonic_chord_points(x[order], y_indices[order])
    elseif chord_distance == :arc_length
        x = zeros(Float64, length(y_indices))
        for i in 2:length(y_indices)
            iy_prev = y_indices[i - 1]
            iy = y_indices[i]
            x[i] = x[i - 1] + hypot(
                state.rm[1, iy, ix] - state.rm[1, iy_prev, ix],
                state.zm[1, iy, ix] - state.zm[1, iy_prev, ix],
            )
        end
        return _unique_monotonic_chord_points(x, copy(y_indices))
    else
        throw(ArgumentError("chord_distance must be :arc_length or :straight_line"))
    end
end

function _field_matrix(state::UEDGEState, name::Symbol)::Matrix{Float64}
    name in (:te, :ti, :ta, :ne, :ni, :na, :vpi, :vpa, :vyi, :vya) ||
        throw(ArgumentError("Unsupported UEDGE cell field: $name"))
    return getfield(state, name)
end

function _half_maxwellian_flux_speed(temperature_eV::Real, mu::Integer)::Float64
    temp = max(Float64(temperature_eV), 0.0)
    return sqrt(KN1DJl.Q * temp / (2.0 * π * Int(mu) * KN1DJl.H_MASS))
end

"""
    _local_sound_speed_ms(state, iy, ix, mu)

Local ion sound speed cs = sqrt(Q*(Ti+Te)/(mu*m_H)) at a UEDGE cell. Used to
bound the neutral flow-kinetic-energy term derived from UEDGE's fluid neutral
velocity, which is a diffusive (Fickian) proxy `v = Gamma/n` rather than a
true single-particle speed and can spuriously exceed physical bounds where
density is low or gradients are steep (e.g. near the X-point).
"""
function _local_sound_speed_ms(state::UEDGEState, iy::Int, ix::Int, mu::Integer)::Float64
    ti = max(Float64(state.ti[iy, ix]), 0.0)
    te = max(Float64(state.te[iy, ix]), 0.0)
    return sqrt(KN1DJl.Q * (ti + te) / (Int(mu) * KN1DJl.H_MASS))
end

function _capped_velocity(
    v::Real,
    cap_mach::Union{Nothing,Real},
    sound_speed_ms::Real,
)::Float64
    v_f = Float64(v)
    cap_mach === nothing && return v_f
    cap = Float64(cap_mach)
    isfinite(cap) && cap > 0.0 ||
        throw(ArgumentError("flow_velocity_cap_mach must be finite and positive, or `nothing` to disable"))
    vmax = cap * Float64(sound_speed_ms)
    return clamp(v_f, -vmax, vmax)
end

function _kinetic_energy_eV(v::Real, mu::Integer)::Float64
    return 0.5 * Int(mu) * KN1DJl.H_MASS * Float64(v)^2 / KN1DJl.Q
end

function _lcfs_face_index(
    state::UEDGEState,
    geom::UEDGEApproxGeometry,
    iy_sep::Int,
    ix::Int,
    core_y_sign::Int,
)::Int
    core_iy = iy_sep + core_y_sign
    1 <= core_iy <= size(state.te, 1) ||
        throw(ArgumentError("Could not identify a core-side neighbor for the LCFS face"))

    dr = state.rm[1, core_iy, ix] - state.rm[1, iy_sep, ix]
    dz = state.zm[1, core_iy, ix] - state.zm[1, iy_sep, ix]
    distance = hypot(dr, dz)
    isfinite(distance) && distance > 0.0 ||
        throw(ArgumentError("Could not infer an R-Z direction from the separatrix cell to the core cell"))

    ur = dr / distance
    uz = dz / distance
    best_face = 0
    best_alignment = -Inf
    for face in 1:4
        length_face = geom.face_length[face, iy_sep, ix]
        nr = geom.face_normal_r[face, iy_sep, ix]
        nz = geom.face_normal_z[face, iy_sep, ix]
        all(isfinite, (length_face, nr, nz)) || continue
        length_face > 0.0 || continue

        alignment = abs(nr * ur + nz * uz)
        if alignment > best_alignment
            best_alignment = alignment
            best_face = face
        end
    end

    best_face > 0 ||
        throw(ArgumentError("Could not identify a finite LCFS face from the approximate UEDGE geometry"))
    return best_face
end

function _face_reconstructed_field(
    field::AbstractMatrix{<:Real},
    iy_sep::Int,
    ix::Int,
    core_y_sign::Int;
    face_flux_average::Symbol,
)::Float64
    sep_value = Float64(field[iy_sep, ix])
    neighbor_iy = if face_flux_average == :separatrix
        iy_sep
    elseif face_flux_average == :core_face
        iy_sep + core_y_sign
    elseif face_flux_average == :sol_face
        iy_sep - core_y_sign
    else
        throw(ArgumentError("face_flux_average must be :separatrix, :core_face, or :sol_face"))
    end

    if neighbor_iy == iy_sep || !(1 <= neighbor_iy <= size(field, 1))
        return sep_value
    end

    neighbor_value = Float64(field[neighbor_iy, ix])
    if isfinite(sep_value) && isfinite(neighbor_value)
        return 0.5 * (sep_value + neighbor_value)
    elseif isfinite(sep_value)
        return sep_value
    else
        return neighbor_value
    end
end

function _incident_n0_from_uedge_boundary(
    state::UEDGEState,
    iy_sep::Int,
    ix::Int,
    y_indices::Vector{Int};
    mu::Integer,
    neutral_density_field::Symbol,
    neutral_temperature_field::Symbol,
    neutral_flux_velocity_field::Symbol,
    neutral_parallel_velocity_field::Symbol,
    incident_boundary::Symbol,
    incident_flux_fallback::Symbol,
    face_flux_average::Symbol,
    uedge_geometry::Union{Nothing,UEDGEApproxGeometry},
    include_parallel_neutral_flow_energy::Bool,
    min_incident_energy_eV::Real,
    min_temperature_eV::Real,
    min_density::Real,
    flow_velocity_cap_mach::Union{Nothing,Real},
)::Tuple{Float64,Float64,Float64,Float64}
    n0_cell = max(_field_matrix(state, neutral_density_field)[iy_sep, ix], Float64(min_density))
    neutral_temperature = max(
        _field_matrix(state, neutral_temperature_field)[iy_sep, ix],
        Float64(min_temperature_eV),
    )

    if incident_boundary == :density
        return n0_cell, neutral_temperature, neutral_temperature, 0.0
    elseif incident_boundary == :flux
        length(y_indices) >= 2 ||
            throw(ArgumentError("Flux boundary requires at least two radial points to infer inward direction"))
        core_y_sign = sign(y_indices[2] - iy_sep)
        core_y_sign != 0 ||
            throw(ArgumentError("Could not infer UEDGE inward y direction for flux boundary"))

        vy = _field_matrix(state, neutral_flux_velocity_field)[iy_sep, ix]
        inward_flux = n0_cell * max(core_y_sign * vy, 0.0)
        half_speed = _half_maxwellian_flux_speed(neutral_temperature, mu)

        if inward_flux > 0.0 && half_speed > 0.0
            return inward_flux / half_speed, neutral_temperature, neutral_temperature, 0.0
        elseif incident_flux_fallback == :density
            return n0_cell, neutral_temperature, neutral_temperature, 0.0
        elseif incident_flux_fallback == :zero
            return 0.0, neutral_temperature, neutral_temperature, 0.0
        else
            throw(ArgumentError("incident_flux_fallback must be :density or :zero"))
        end
    elseif incident_boundary == :moment_flux
        length(y_indices) >= 2 ||
            throw(ArgumentError("Moment-flux boundary requires at least two radial points to infer inward direction"))
        core_y_sign = sign(y_indices[2] - iy_sep)
        core_y_sign != 0 ||
            throw(ArgumentError("Could not infer UEDGE inward y direction for moment-flux boundary"))

        vy = _field_matrix(state, neutral_flux_velocity_field)[iy_sep, ix]
        v_in = max(core_y_sign * vy, 0.0)
        v_parallel = include_parallel_neutral_flow_energy ?
                     _field_matrix(state, neutral_parallel_velocity_field)[iy_sep, ix] :
                     0.0
        inward_flux = n0_cell * v_in
        cs = _local_sound_speed_ms(state, iy_sep, ix, mu)
        # v_in is chord-aligned (radial), so it becomes a real directed shift
        # of the boundary Maxwellian. v_parallel (poloidal) is not aligned
        # with the 1D chord and instead folds into an isotropic thermal
        # broadening of that Maxwellian rather than a directed shift.
        v_in_capped = _capped_velocity(v_in, flow_velocity_cap_mach, cs)
        v_parallel_capped = _capped_velocity(v_parallel, flow_velocity_cap_mach, cs)
        parallel_energy_eV = _kinetic_energy_eV(v_parallel_capped, mu)
        flow_energy_eV = _kinetic_energy_eV(v_in_capped, mu) + parallel_energy_eV
        incident_energy_eV = max(neutral_temperature + flow_energy_eV, Float64(min_incident_energy_eV))
        incident_temperature_eV = max(neutral_temperature + parallel_energy_eV, Float64(min_incident_energy_eV))
        half_speed = _half_maxwellian_flux_speed(incident_energy_eV, mu)

        if inward_flux > 0.0 && half_speed > 0.0
            return inward_flux / half_speed, incident_energy_eV, incident_temperature_eV, v_in_capped
        elseif incident_flux_fallback == :density
            return n0_cell, incident_energy_eV, incident_temperature_eV, v_in_capped
        elseif incident_flux_fallback == :zero
            return 0.0, incident_energy_eV, incident_temperature_eV, v_in_capped
        else
            throw(ArgumentError("incident_flux_fallback must be :density or :zero"))
        end
    elseif incident_boundary == :face_flux
        length(y_indices) >= 2 ||
            throw(ArgumentError("Face-flux boundary requires at least two radial points to infer inward direction"))
        core_y_sign = sign(y_indices[2] - iy_sep)
        core_y_sign != 0 ||
            throw(ArgumentError("Could not infer UEDGE inward y direction for face-flux boundary"))

        geom = uedge_geometry === nothing ? approximate_uedge_geometry(state) : uedge_geometry
        _lcfs_face_index(state, geom, iy_sep, ix, core_y_sign)

        n0_face = max(
            _face_reconstructed_field(
                _field_matrix(state, neutral_density_field),
                iy_sep,
                ix,
                core_y_sign;
                face_flux_average=face_flux_average,
            ),
            Float64(min_density),
        )
        neutral_temperature_face = max(
            _face_reconstructed_field(
                _field_matrix(state, neutral_temperature_field),
                iy_sep,
                ix,
                core_y_sign;
                face_flux_average=face_flux_average,
            ),
            Float64(min_temperature_eV),
        )
        vy_face = _face_reconstructed_field(
            _field_matrix(state, neutral_flux_velocity_field),
            iy_sep,
            ix,
            core_y_sign;
            face_flux_average=face_flux_average,
        )
        v_in = max(core_y_sign * vy_face, 0.0)
        inward_flux = n0_face * v_in
        half_speed = _half_maxwellian_flux_speed(neutral_temperature_face, mu)
        cs = _local_sound_speed_ms(state, iy_sep, ix, mu)
        v_in_capped = _capped_velocity(v_in, flow_velocity_cap_mach, cs)

        if inward_flux > 0.0 && half_speed > 0.0
            return inward_flux / half_speed, neutral_temperature_face, neutral_temperature_face, v_in_capped
        elseif incident_flux_fallback == :density
            return n0_face, neutral_temperature_face, neutral_temperature_face, v_in_capped
        elseif incident_flux_fallback == :zero
            return 0.0, neutral_temperature_face, neutral_temperature_face, v_in_capped
        else
            throw(ArgumentError("incident_flux_fallback must be :density or :zero"))
        end
    else
        throw(ArgumentError("incident_boundary must be :density, :flux, :moment_flux, or :face_flux"))
    end
end

function uedge_to_kn1d_lite_inputs(
    state::UEDGEState;
    ix::Union{Nothing,Integer}=nothing,
    target_z::Real=1.6,
    mu::Integer=2,
    density_field::Symbol=:ni,
    velocity_field::Symbol=:vyi,
    neutral_density_field::Symbol=:na,
    neutral_temperature_field::Symbol=:ta,
    neutral_flux_velocity_field::Symbol=:vya,
    neutral_parallel_velocity_field::Symbol=:vpa,
    incident_boundary::Symbol=:flux,
    incident_flux_fallback::Symbol=:density,
    face_flux_average::Symbol=:sol_face,
    uedge_geometry::Union{Nothing,UEDGEApproxGeometry}=nothing,
    incident_n0_scale::Real=1.0,
    min_temperature_eV::Real=0.03,
    min_density::Real=0.0,
    include_parallel_neutral_flow_energy::Bool=false,
    min_incident_energy_eV::Real=min_temperature_eV,
    chord_distance::Symbol=:straight_line,
    flow_velocity_cap_mach::Union{Nothing,Real}=1.0,
)::UEDGEKN1DInputs
    scale = Float64(incident_n0_scale)
    isfinite(scale) && scale >= 0.0 ||
        throw(ArgumentError("incident_n0_scale must be finite and non-negative"))
    ny_total, nx_total = size(state.te)
    ix_j = ix === nothing ? _select_poloidal_index(state; target_z=target_z) :
           _uedge_index_to_julia(ix, nx_total, "ix")
    iy_sep = _uedge_index_to_julia(state.iysptrx, ny_total, "iysptrx")

    y_indices = _hotter_closed_flux_indices(state, ix_j, iy_sep)
    rsep = state.rm[1, iy_sep, ix_j]
    zsep = state.zm[1, iy_sep, ix_j]
    x, y_indices = _chord_x_coordinates(
        state,
        y_indices,
        ix_j,
        iy_sep;
        chord_distance=chord_distance,
    )
    length(x) >= 2 || throw(ArgumentError("UEDGE closed-flux profile produced fewer than two unique KN1D x points"))

    Ti = max.(state.ti[y_indices, ix_j], Float64(min_temperature_eV))
    Te = max.(state.te[y_indices, ix_j], Float64(min_temperature_eV))
    n = max.(_field_matrix(state, density_field)[y_indices, ix_j], Float64(min_density))
    vxi = _field_matrix(state, velocity_field)[y_indices, ix_j]

    incident_n0, incident_energy_eV, incident_temperature_eV, incident_drift_velocity_ms = _incident_n0_from_uedge_boundary(
        state,
        iy_sep,
        ix_j,
        y_indices;
        mu=Int(mu),
        neutral_density_field=neutral_density_field,
        neutral_temperature_field=neutral_temperature_field,
        neutral_flux_velocity_field=neutral_flux_velocity_field,
        neutral_parallel_velocity_field=neutral_parallel_velocity_field,
        incident_boundary=incident_boundary,
        incident_flux_fallback=incident_flux_fallback,
        face_flux_average=face_flux_average,
        uedge_geometry=uedge_geometry,
        include_parallel_neutral_flow_energy=include_parallel_neutral_flow_energy,
        min_incident_energy_eV=min_incident_energy_eV,
        flow_velocity_cap_mach=flow_velocity_cap_mach,
        min_temperature_eV=min_temperature_eV,
        min_density=min_density,
    )
    incident_n0 *= scale

    return UEDGEKN1DInputs(
        x,
        copy(x),
        Int(mu),
        Vector{Float64}(Ti),
        Vector{Float64}(Te),
        Vector{Float64}(n),
        Vector{Float64}(vxi),
        Float64(incident_n0),
        Float64(incident_energy_eV),
        Float64(incident_temperature_eV),
        Float64(incident_drift_velocity_ms),
        ix_j,
        iy_sep,
        y_indices,
        rsep,
        zsep,
        state.geometry,
    )
end

function _main_ion_index(prof; ion_label::AbstractString="D")::Int
    ions = prof.ion
    isempty(ions) && throw(ArgumentError("FUSE/IMAS profiles_1d entry has no ion species"))
    for i in eachindex(ions)
        label = hasproperty(ions[i], :label) ? string(ions[i].label) : ""
        lowercase(label) == lowercase(ion_label) && return i
    end
    return firstindex(ions)
end

function _profile_radial_grid(prof, radial_coordinate::Symbol)::Vector{Float64}
    if hasproperty(prof, radial_coordinate)
        rho = Float64.(getproperty(prof, radial_coordinate))
        length(rho) > 1 && return rho
    end
    if hasproperty(prof, :grid) && hasproperty(prof.grid, radial_coordinate)
        rho = Float64.(getproperty(prof.grid, radial_coordinate))
        length(rho) > 1 && return rho
    end
    throw(ArgumentError("FUSE/IMAS profile has no radial coordinate `$radial_coordinate`"))
end

function fuse_rho_tor_profiles(
    rho_tor_norm::AbstractVector{<:Real},
    Te::AbstractVector{<:Real},
    Ti::AbstractVector{<:Real},
    n::AbstractVector{<:Real};
    profile_index::Integer=0,
    profile_time::Real=NaN,
)::FUSERhoTorProfiles
    rho = Float64.(rho_tor_norm)
    Te_f = Float64.(Te)
    Ti_f = Float64.(Ti)
    n_f = Float64.(n)
    length(rho) == length(Te_f) == length(Ti_f) == length(n_f) ||
        throw(DimensionMismatch("FUSE rho, Te, Ti, and n profiles must have matching lengths"))
    length(rho) >= 2 || throw(ArgumentError("FUSE rho profile needs at least two points"))
    all(isfinite, rho) || throw(ArgumentError("FUSE rho_tor_norm must be finite"))
    all(isfinite, Te_f) || throw(ArgumentError("FUSE Te must be finite"))
    all(isfinite, Ti_f) || throw(ArgumentError("FUSE Ti must be finite"))
    all(isfinite, n_f) || throw(ArgumentError("FUSE density must be finite"))
    return FUSERhoTorProfiles(rho, Te_f, Ti_f, n_f, Int(profile_index), Float64(profile_time))
end

function fuse_rho_tor_profiles(
    dd_or_profile;
    time::Union{Nothing,Real}=nothing,
    profile_index::Union{Nothing,Integer}=nothing,
    radial_coordinate::Symbol=:rho_tor_norm,
    ion_label::AbstractString="D",
)::FUSERhoTorProfiles
    prof, idx = if hasproperty(dd_or_profile, :core_profiles)
        profiles = dd_or_profile.core_profiles.profiles_1d
        isempty(profiles) && throw(ArgumentError("dd.core_profiles.profiles_1d is empty"))
        if profile_index !== nothing
            i = Int(profile_index)
            profiles[i], i
        else
            if time !== nothing && hasproperty(dd_or_profile, :global_time)
                dd_or_profile.global_time = Float64(time)
            end
            try
                profiles[], 0
            catch
                profiles[firstindex(profiles)], firstindex(profiles)
            end
        end
    else
        dd_or_profile, profile_index === nothing ? 0 : Int(profile_index)
    end

    rho = _profile_radial_grid(prof, radial_coordinate)
    Te = Float64.(prof.electrons.temperature)
    n = Float64.(prof.electrons.density)
    ion_i = _main_ion_index(prof; ion_label)
    Ti = Float64.(prof.ion[ion_i].temperature)
    profile_time = hasproperty(prof, :time) ? Float64(prof.time) : NaN
    return fuse_rho_tor_profiles(rho, Te, Ti, n; profile_index=idx, profile_time=profile_time)
end

function _unique_sorted_profile(rho::Vector{Float64}, y::Vector{Float64})::Tuple{Vector{Float64},Vector{Float64}}
    order = sortperm(rho)
    xs = Float64[]
    ys = Float64[]
    for idx in order
        x = rho[idx]
        v = y[idx]
        (!isfinite(x) || !isfinite(v)) && continue
        if isempty(xs) || x > xs[end]
            push!(xs, x)
            push!(ys, v)
        else
            ys[end] = 0.5 * (ys[end] + v)
        end
    end
    length(xs) >= 2 || throw(ArgumentError("FUSE profile needs at least two unique finite rho values"))
    return xs, ys
end

function _interp_profile_clamped(rho::Vector{Float64}, y::Vector{Float64}, rhoq::Vector{Float64})::Vector{Float64}
    xs, ys = _unique_sorted_profile(rho, y)
    return [interp_1d(xs, ys, clamp(r, xs[1], xs[end])) for r in rhoq]
end

"""
    _separatrix_centroid(state)

Proxy magnetic-axis position, used as the "center" that FUSE core-region
chord extensions are measured toward. Uses the midpoint of the separatrix's
extreme R and Z values over the core poloidal range -- (Rmax+Rmin)/2,
(Zmax+Zmin)/2 -- rather than an unweighted average of R,Z over the sampled
poloidal indices.

The unweighted average is sensitive to how densely UEDGE's poloidal grid
happens to be spaced (it silently over-weights wherever more ix cells are
packed, which need not correspond to anything physical), and empirically
gives a major radius R0 further from DIII-D's known ~1.67 m major radius
than the min/max midpoint does. This is still a coarse approximation (no
Shafranov shift, no true flux-surface tracing -- UEDGE's own grid never
reaches the actual magnetic axis, so any estimate here is necessarily a
proxy), just a better-grounded one than a plain index average.
"""
function _separatrix_centroid(state::UEDGEState)::Tuple{Float64,Float64}
    iy_sep = _uedge_index_to_julia(state.iysptrx, size(state.te, 1), "iysptrx")
    ixs = _core_poloidal_indices(state)
    r = @view state.rm[1, iy_sep, ixs]
    z = @view state.zm[1, iy_sep, ixs]
    rmin, rmax = extrema(r)
    zmin, zmax = extrema(z)
    return 0.5 * (rmin + rmax), 0.5 * (zmin + zmax)
end

function _fuse_core_depth(state::UEDGEState, base::UEDGEKN1DInputs, core_depth_m, core_center)
    core_depth_m !== nothing && return Float64(core_depth_m)
    r0, z0 = core_center === nothing ? _separatrix_centroid(state) : core_center
    depth = hypot(base.rsep - r0, base.zsep - z0)
    isfinite(depth) && depth > 0.0 ||
        throw(ArgumentError("Could not infer a positive FUSE core depth for ix=$(base.ix - 1); pass core_depth_m explicitly"))
    return depth
end

function _fuse_rho_query(fuse::FUSERhoTorProfiles; include_axis::Bool=true)::Vector{Float64}
    rho = clamp.(Float64.(fuse.rho_tor_norm), 0.0, 1.0)
    push!(rho, 1.0)
    include_axis && push!(rho, 0.0)
    sort!(unique!(rho); rev=true)
    return rho
end

function uedge_fuse_to_kn1d_lite_inputs(
    state::UEDGEState,
    fuse::FUSERhoTorProfiles;
    core_depth_m=nothing,
    core_center=nothing,
    vxi_source::Symbol=:zero,
    include_axis::Bool=true,
    min_temperature_eV::Real=0.03,
    min_density::Real=0.0,
    kwargs...,
)::UEDGEKN1DInputs
    base = uedge_to_kn1d_lite_inputs(state; kwargs...)
    rhoq = _fuse_rho_query(fuse; include_axis=include_axis)
    depth = _fuse_core_depth(state, base, core_depth_m, core_center)
    x = @. (1.0 - rhoq) * depth
    order = sortperm(x)
    x = x[order]
    rhoq = rhoq[order]

    Te = max.(_interp_profile_clamped(fuse.rho_tor_norm, fuse.Te, rhoq), Float64(min_temperature_eV))
    Ti = max.(_interp_profile_clamped(fuse.rho_tor_norm, fuse.Ti, rhoq), Float64(min_temperature_eV))
    n = max.(_interp_profile_clamped(fuse.rho_tor_norm, fuse.n, rhoq), Float64(min_density))

    vxi = if vxi_source == :zero
        zeros(Float64, length(x))
    elseif vxi_source == :uedge
        interp_1d(base.map_x, base.vxi, x; fill_value="extrapolate")
    else
        throw(ArgumentError("vxi_source must be :zero or :uedge"))
    end

    return UEDGEKN1DInputs(
        x,
        base.map_x,
        base.mu,
        Vector{Float64}(Ti),
        Vector{Float64}(Te),
        Vector{Float64}(n),
        Vector{Float64}(vxi),
        base.incident_n0,
        base.incident_energy_eV,
        base.incident_temperature_eV,
        base.incident_drift_velocity_ms,
        base.ix,
        base.iysptrx,
        base.y_indices,
        base.rsep,
        base.zsep,
        base.geometry,
    )
end

function uedge_fuse_to_kn1d_lite_chords(
    state::UEDGEState,
    fuse::FUSERhoTorProfiles;
    ixs::Union{Nothing,AbstractVector{<:Integer}}=nothing,
    nchords::Union{Nothing,Integer}=nothing,
    ix_stride::Integer=1,
    kwargs...,
)::Vector{UEDGEKN1DInputs}
    stride = Int(ix_stride)
    stride >= 1 || throw(ArgumentError("ix_stride must be positive"))
    julia_ixs = if ixs === nothing
        _core_poloidal_indices(state)[1:stride:end]
    else
        nx_total = size(state.te, 2)
        [_uedge_index_to_julia(ix, nx_total, "ix") for ix in ixs]
    end
    if nchords !== nothing
        julia_ixs = _evenly_spaced_indices(julia_ixs, nchords)
    end
    return [
        uedge_fuse_to_kn1d_lite_inputs(state, fuse; ix=ix_j - 1, kwargs...)
        for ix_j in julia_ixs
    ]
end

function uedge_fuse_to_kn1d_lite_chords(
    path::AbstractString,
    fuse::FUSERhoTorProfiles;
    kwargs...,
)::Vector{UEDGEKN1DInputs}
    return uedge_fuse_to_kn1d_lite_chords(load_uedge_state(path), fuse; kwargs...)
end

"""
    _fuse_reference_boundary_rho(state; ref_ix=nothing, core_depth_m=nothing, core_center=nothing, kwargs...)

UEDGE's radial (y) grid index is shared across the whole poloidal range --
every chord's innermost simulated row is the same absolute UEDGE row (`1` in
this codebase's convention), which is the same flux surface regardless of
poloidal position, since the mesh is field-aligned. That means UEDGE's own
core boundary corresponds to the *same* FUSE `rho_tor_norm` value for every
chord, even though the physical distance to reach it varies a lot poloidally
(a straight-line-distance depth estimate alone doesn't know this and
introduces artificial chord-to-chord inconsistency as a result).

Estimates that shared rho once, from a single reference chord's best-effort
geometric depth (`_fuse_core_depth`), so it only has to be right once rather
than separately, and differently, for every chord.
"""
function _fuse_reference_boundary_rho(
    state::UEDGEState;
    ref_ix::Union{Nothing,Integer}=nothing,
    core_depth_m=nothing,
    core_center=nothing,
    kwargs...,
)::Float64
    ref_base = ref_ix === nothing ? uedge_to_kn1d_lite_inputs(state; kwargs...) :
               uedge_to_kn1d_lite_inputs(state; ix=ref_ix, kwargs...)
    depth = _fuse_core_depth(state, ref_base, core_depth_m, core_center)
    return clamp(1.0 - ref_base.x[end] / depth, 0.0, 1.0)
end

"""
    uedge_fuse_extend_kn1d_lite_inputs(state, fuse; core_depth_m=nothing, core_center=nothing,
                                        boundary_rho=nothing, vxi_source=:zero, include_axis=true, kwargs...)

Unlike `uedge_fuse_to_kn1d_lite_inputs` (which replaces the whole confined-region
profile with FUSE data end to end), this keeps UEDGE's own chord exactly as-is out
to its last simulated cell, and appends FUSE data only for the region UEDGE never
covers, out to the plasma center. The two datasets are not blended -- if UEDGE's
last value and FUSE's interpolated value at that same physical location disagree,
that disagreement is preserved as a visible jump in the returned profile rather
than smoothed away, since it's real signal about where the two models disagree
(not sensor noise to be filtered out).

Pass `boundary_rho` explicitly (or call via `uedge_fuse_extend_kn1d_lite_chords`,
which derives and shares it automatically) to place the splice at a specific,
consistent FUSE rho_tor_norm rather than re-deriving a per-chord straight-line
depth from `core_depth_m`/`core_center` -- see `_fuse_reference_boundary_rho`.
"""
function uedge_fuse_extend_kn1d_lite_inputs(
    state::UEDGEState,
    fuse::FUSERhoTorProfiles;
    core_depth_m=nothing,
    core_center=nothing,
    boundary_rho::Union{Nothing,Real}=nothing,
    vxi_source::Symbol=:zero,
    include_axis::Bool=true,
    min_temperature_eV::Real=0.03,
    min_density::Real=0.0,
    kwargs...,
)::UEDGEKN1DInputs
    base = uedge_to_kn1d_lite_inputs(state; kwargs...)
    x_splice = base.x[end]
    depth = if boundary_rho !== nothing
        rho = clamp(Float64(boundary_rho), 0.0, 1.0 - 1.0e-9)
        x_splice / (1.0 - rho)
    else
        _fuse_core_depth(state, base, core_depth_m, core_center)
    end

    x_splice >= depth && return base  # UEDGE's own domain already reaches the FUSE core depth; nothing to append

    rho_splice = clamp(1.0 - x_splice / depth, 0.0, 1.0)
    rho_beyond = Float64[r for r in clamp.(Float64.(fuse.rho_tor_norm), 0.0, 1.0) if r < rho_splice]
    push!(rho_beyond, rho_splice)
    include_axis && push!(rho_beyond, 0.0)
    sort!(unique!(rho_beyond); rev=true)

    eps_x = max(1.0e-9 * depth, 1.0e-9)
    x_beyond = max.((1.0 .- rho_beyond) .* depth, x_splice + eps_x)
    order = sortperm(x_beyond)
    x_beyond = x_beyond[order]
    rho_beyond = rho_beyond[order]
    keep = trues(length(x_beyond))
    @inbounds for i in 2:length(x_beyond)
        keep[i] = x_beyond[i] > x_beyond[i - 1]
    end
    x_beyond = x_beyond[keep]
    rho_beyond = rho_beyond[keep]

    Te_beyond = max.(_interp_profile_clamped(fuse.rho_tor_norm, fuse.Te, rho_beyond), Float64(min_temperature_eV))
    Ti_beyond = max.(_interp_profile_clamped(fuse.rho_tor_norm, fuse.Ti, rho_beyond), Float64(min_temperature_eV))
    n_beyond = max.(_interp_profile_clamped(fuse.rho_tor_norm, fuse.n, rho_beyond), Float64(min_density))

    vxi_beyond = if vxi_source == :zero
        zeros(Float64, length(x_beyond))
    elseif vxi_source == :uedge
        fill(base.vxi[end], length(x_beyond))
    else
        throw(ArgumentError("vxi_source must be :zero or :uedge"))
    end

    return UEDGEKN1DInputs(
        vcat(base.x, x_beyond),
        base.map_x,
        base.mu,
        vcat(base.Ti, Ti_beyond),
        vcat(base.Te, Te_beyond),
        vcat(base.n, n_beyond),
        vcat(base.vxi, vxi_beyond),
        base.incident_n0,
        base.incident_energy_eV,
        base.incident_temperature_eV,
        base.incident_drift_velocity_ms,
        base.ix,
        base.iysptrx,
        base.y_indices,
        base.rsep,
        base.zsep,
        base.geometry,
    )
end

function uedge_fuse_extend_kn1d_lite_chords(
    state::UEDGEState,
    fuse::FUSERhoTorProfiles;
    ixs::Union{Nothing,AbstractVector{<:Integer}}=nothing,
    nchords::Union{Nothing,Integer}=nothing,
    ix_stride::Integer=1,
    boundary_rho::Union{Nothing,Real}=nothing,
    core_depth_m=nothing,
    core_center=nothing,
    kwargs...,
)::Vector{UEDGEKN1DInputs}
    stride = Int(ix_stride)
    stride >= 1 || throw(ArgumentError("ix_stride must be positive"))
    julia_ixs = if ixs === nothing
        _core_poloidal_indices(state)[1:stride:end]
    else
        nx_total = size(state.te, 2)
        [_uedge_index_to_julia(ix, nx_total, "ix") for ix in ixs]
    end
    if nchords !== nothing
        julia_ixs = _evenly_spaced_indices(julia_ixs, nchords)
    end

    # Share one reference-chord-derived boundary rho across every chord by
    # default (see `_fuse_reference_boundary_rho`) rather than letting each
    # chord independently guess a straight-line depth -- that independence is
    # exactly what caused chord-to-chord splice inconsistency in practice.
    # An explicit `core_depth_m`/`core_center` still opts back into the
    # per-chord geometric estimate everywhere.
    shared_rho = if boundary_rho !== nothing || core_depth_m !== nothing || core_center !== nothing
        boundary_rho
    else
        _fuse_reference_boundary_rho(state; core_depth_m=core_depth_m, core_center=core_center, kwargs...)
    end

    return [
        uedge_fuse_extend_kn1d_lite_inputs(
            state, fuse;
            ix=ix_j - 1, boundary_rho=shared_rho, core_depth_m=core_depth_m, core_center=core_center, kwargs...,
        )
        for ix_j in julia_ixs
    ]
end

function uedge_fuse_extend_kn1d_lite_chords(
    path::AbstractString,
    fuse::FUSERhoTorProfiles;
    kwargs...,
)::Vector{UEDGEKN1DInputs}
    return uedge_fuse_extend_kn1d_lite_chords(load_uedge_state(path), fuse; kwargs...)
end

function uedge_to_kn1d_lite_inputs(path::AbstractString; kwargs...)::UEDGEKN1DInputs
    return uedge_to_kn1d_lite_inputs(load_uedge_state(path); kwargs...)
end

function uedge_to_kn1d_lite_chords(
    state::UEDGEState;
    ixs::Union{Nothing,AbstractVector{<:Integer}}=nothing,
    nchords::Union{Nothing,Integer}=nothing,
    ix_stride::Integer=1,
    kwargs...,
)::Vector{UEDGEKN1DInputs}
    stride = Int(ix_stride)
    stride >= 1 || throw(ArgumentError("ix_stride must be positive"))

    julia_ixs = if ixs === nothing
        _core_poloidal_indices(state)[1:stride:end]
    else
        nx_total = size(state.te, 2)
        [_uedge_index_to_julia(ix, nx_total, "ix") for ix in ixs]
    end
    if nchords !== nothing
        julia_ixs = _evenly_spaced_indices(julia_ixs, nchords)
    end

    local_kwargs = NamedTuple(kwargs)
    if get(local_kwargs, :incident_boundary, :flux) == :face_flux &&
       get(local_kwargs, :uedge_geometry, nothing) === nothing
        local_kwargs = (; local_kwargs..., uedge_geometry=approximate_uedge_geometry(state))
    end

    return [
        uedge_to_kn1d_lite_inputs(state; ix=ix_j - 1, local_kwargs...)
        for ix_j in julia_ixs
    ]
end

function uedge_to_kn1d_lite_chords(path::AbstractString; kwargs...)::Vector{UEDGEKN1DInputs}
    return uedge_to_kn1d_lite_chords(load_uedge_state(path); kwargs...)
end

function map_uedge_kn1d_results_to_grid(
    state::UEDGEState,
    chord_results::AbstractVector,
)::UEDGEKN1DGridResults
    grid_shape = size(state.te)
    nH = fill(NaN, grid_shape)
    TH = fill(NaN, grid_shape)
    GammaxH = fill(NaN, grid_shape)
    Sion = fill(NaN, grid_shape)
    chord_ixs = Int[]
    chord_y_indices = Vector{Int}[]

    for item in chord_results
        inputs = item.inputs
        result = item.result
        y = inputs.y_indices
        ix = inputs.ix

        nH[y, ix] = interp_1d(result.xH, result.nH, inputs.map_x; fill_value="extrapolate")
        TH[y, ix] = interp_1d(result.xH, result.TH, inputs.map_x; fill_value="extrapolate")
        GammaxH[y, ix] = interp_1d(result.xH, result.GammaxH, inputs.map_x; fill_value="extrapolate")
        Sion[y, ix] = interp_1d(result.xH, result.Sion, inputs.map_x; fill_value="extrapolate")
        push!(chord_ixs, ix)
        push!(chord_y_indices, y)
    end

    return UEDGEKN1DGridResults(nH, TH, GammaxH, Sion, chord_ixs, chord_y_indices)
end

function _interpolate_field_across_chords(
    field::Matrix{Float64},
    target_ixs::Vector{Int},
    y_indices::Vector{Int},
)::Matrix{Float64}
    filled = fill(NaN, size(field))
    x_targets = Float64.(target_ixs)

    for iy in y_indices
        source_ixs = Int[]
        source_vals = Float64[]
        for ix in axes(field, 2)
            value = field[iy, ix]
            if isfinite(value)
                push!(source_ixs, ix)
                push!(source_vals, value)
            end
        end

        if length(source_ixs) >= 2
            filled[iy, target_ixs] = interp_1d(
                Float64.(source_ixs),
                source_vals,
                x_targets;
                fill_value="extrapolate",
            )
        elseif length(source_ixs) == 1
            filled[iy, only(source_ixs)] = only(source_vals)
        end
    end

    return filled
end

function interpolate_uedge_kn1d_grid_across_chords(
    state::UEDGEState,
    sparse_grid::UEDGEKN1DGridResults;
    target_ixs::Union{Nothing,AbstractVector{<:Integer}}=nothing,
)::UEDGEKN1DGridResults
    target_ixs_j = target_ixs === nothing ? _core_poloidal_indices(state) : Int.(target_ixs)
    y_indices = sort(unique(reduce(vcat, sparse_grid.chord_y_indices)))

    nH = _interpolate_field_across_chords(sparse_grid.nH, target_ixs_j, y_indices)
    TH = _interpolate_field_across_chords(sparse_grid.TH, target_ixs_j, y_indices)
    GammaxH = _interpolate_field_across_chords(sparse_grid.GammaxH, target_ixs_j, y_indices)
    Sion = _interpolate_field_across_chords(sparse_grid.Sion, target_ixs_j, y_indices)
    filled_y_indices = [copy(y_indices) for _ in target_ixs_j]

    return UEDGEKN1DGridResults(nH, TH, GammaxH, Sion, copy(target_ixs_j), filled_y_indices)
end

function _cell_center_distance(state::UEDGEState, iy::Int, ix1::Int, ix2::Int)::Float64
    r1 = state.rm[1, iy, ix1]
    z1 = state.zm[1, iy, ix1]
    r2 = state.rm[1, iy, ix2]
    z2 = state.zm[1, iy, ix2]
    return hypot(r2 - r1, z2 - z1)
end

function _chord_index_lookup(grid::UEDGEKN1DGridResults)
    return Dict(ix => k for (k, ix) in enumerate(grid.chord_ixs))
end

function finite_volume_poloidal_correction(
    state::UEDGEState,
    grid::UEDGEKN1DGridResults;
    D_pol::Real=1.0
)::UEDGEKN1DPoloidalCorrection
    D = Float64(D_pol)
    isfinite(D) && D >= 0.0 || throw(ArgumentError("D_pol must be finite and non-negative"))

    S_diff = fill(NaN, size(grid.nH))
    S_conv = fill(NaN, size(grid.nH))
    S_total = fill(NaN, size(grid.nH))
    corrected = copy(grid.Sion)

    chord_ixs = grid.chord_ixs

    for k in 2:(length(chord_ixs)-1)
        ix_left = chord_ixs[k-1]
        ix_center = chord_ixs[k]
        ix_right = chord_ixs[k+1]
        
        for iy in grid.chord_y_indices[k]
            v_l = _effective_poloidal_neutral_velocity(state, iy, ix_left)
            v_m = _effective_poloidal_neutral_velocity(state, iy, ix_center)
            v_r = _effective_poloidal_neutral_velocity(state, iy, ix_right)
            v_face_l = 0.5 * (v_l + v_m)
            v_face_r = 0.5 * (v_m + v_r)

            n_left = grid.nH[iy, ix_left]
            n_center = grid.nH[iy, ix_center]
            n_right = grid.nH[iy, ix_right]
            isfinite(n_left) && isfinite(n_center) && isfinite(n_right) || continue
            n_left > 0.0 && n_center > 0.0 && n_right > 0.0 || continue
            ds_left = _cell_center_distance(state, iy, ix_left, ix_center)
            ds_right = _cell_center_distance(state, iy, ix_center, ix_right)
            ds_left > 0.0 && ds_right > 0.0 || continue
            F_l = _upwind_flux(v_face_l, n_left, n_center)
            F_r = _upwind_flux(v_face_r, n_center, n_right)

            ds_center = 0.5 * (ds_left + ds_right)

            grad_left = (n_center - n_left) / ds_left
            grad_right = (n_right - n_center) / ds_right
            S_diff[iy, ix_center] = D * 2.0 * (grad_right - grad_left) / (ds_left + ds_right)
            S_conv[iy, ix_center] = -(F_r - F_l) / ds_center
            S_total[iy, ix_center] = S_diff[iy, ix_center] + S_conv[iy, ix_center]
            if isfinite(corrected[iy, ix_center]) && isfinite(S_total[iy, ix_center])
                corrected[iy, ix_center] = max(corrected[iy, ix_center] - S_total[iy, ix_center], 0.0)
            end
        end
    end
    return UEDGEKN1DPoloidalCorrection(S_diff, S_conv, S_total, corrected, D)
end

function _effective_poloidal_neutral_velocity(state::UEDGEState, iy::Int, ix::Int)::Float64
    vpa = state.vpa[iy, ix]
    bpol = state.bpol[1, iy, ix]
    btot = state.btot[1, iy, ix]

    if isfinite(vpa) && isfinite(bpol) && isfinite(btot) && btot > 0.0
        return vpa * bpol / btot
    end

    return NaN
end

function _upwind_flux(v_face::Float64, n_left::Float64, n_right::Float64)::Float64
    if !isfinite(v_face) || !isfinite(n_left) || !isfinite(n_right)
        return NaN
    end

    if v_face >= 0.0
        return v_face * n_left
    else
        return v_face * n_right
    end
end

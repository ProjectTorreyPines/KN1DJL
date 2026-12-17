using HDF5
using KN1DJl

"""
    UEDGEState

In-memory view of a UEDGE state file. HDF5.jl presents the file's C-order
datasets with reversed dimensions, so cell fields are `[iy, ix]` and
geometry arrays are `[corner, iy, ix]`. Julia indices are UEDGE's 0-based
indices + 1 and include the guard cells: `iy = 1` is the core-boundary guard
cell and `iy = ny + 2` the outer-wall guard cell.

Corner index 1 is the cell centre; 2..5 are the sw, se, nw, ne corners
("north" = increasing iy = outward). `vya`/`vyi` are north-face velocities.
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
        te = _read_float_array(h, "te")
        shape = size(te)
        return UEDGEState(
            _read_int(h, "nx"),
            _read_int(h, "ny"),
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

"""
    core_poloidal_indices(state) -> Vector{Int}

UEDGE 0-based poloidal indices of every closed-flux-surface (core) cell,
`ixpt1+1 : ixpt2`. These are the chords of a hybrid run.
"""
core_poloidal_indices(state::UEDGEState)::Vector{Int} = collect((state.ixpt1 + 1):state.ixpt2)

"""Julia row index of the last closed cell; its north face is the separatrix."""
separatrix_row(state::UEDGEState)::Int = _uedge_index_to_julia(state.iysptrx, size(state.te, 1), "iysptrx")

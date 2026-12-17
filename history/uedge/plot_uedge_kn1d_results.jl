using Plots
using Statistics

include("kn1d_uedge_solver.jl")

const UEDGE_KN1D_FIELD_COLORMAP = :inferno
const UEDGE_KN1D_LINE_COLORMAP = :inferno
const UEDGE_KN1D_RATIO_COLORMAP = :balance

function _line_color_gradient()
    base = cgrad(UEDGE_KN1D_LINE_COLORMAP)
    return cgrad([get(base, t) for t in range(0.18, 0.96; length=32)])
end

function save_uedge_kn1d_plot(out; outfile::AbstractString, use_filled_grid::Bool=true)
    state = out.state
    grid = use_filled_grid && out.filled_grid !== nothing ? out.filled_grid : out.grid
    R = state.rm[1, :, :]
    Z = state.zm[1, :, :]
    sep = state.iysptrx + 1

    p1 = plot(
        R[sep, :],
        Z[sep, :];
        label="separatrix",
        lw=2,
        xlabel="R [m]",
        ylabel="Z [m]",
        title="KN1D_lite chords",
        aspect_ratio=:equal,
        legend=:bottomright,
    )
    for (k, item) in enumerate(out.chords)
        plot!(
            p1,
            R[item.inputs.y_indices, item.inputs.ix],
            Z[item.inputs.y_indices, item.inputs.ix];
            label=k == 1 ? "chords" : "",
            lw=1.5,
        )
    end

    positive_nH = isfinite.(grid.nH) .& (grid.nH .> 0.0)
    p2 = scatter(
        R[positive_nH],
        Z[positive_nH];
        marker_z=log10.(grid.nH[positive_nH]),
        ms=4,
        label="",
        xlabel="R [m]",
        ylabel="Z [m]",
        title=use_filled_grid ? "Interpolated log10 nH" : "Solved-chord log10 nH",
        colorbar_title="log10 nH",
        aspect_ratio=:equal,
    )

    p3 = plot(
        title="Per-chord nH",
        xlabel="x inward from separatrix [m]",
        ylabel="nH [m^-3]",
        yscale=:log10,
        legend=false,
    )
    for item in out.chords
        mask = isfinite.(item.result.nH) .& (item.result.nH .> 0.0)
        plot!(p3, item.result.xH[mask], item.result.nH[mask]; label="ix=$(item.inputs.ix - 1)")
    end

    positive_Sion = isfinite.(grid.Sion) .& (grid.Sion .> 0.0)
    p4 = scatter(
        R[positive_Sion],
        Z[positive_Sion];
        marker_z=log10.(grid.Sion[positive_Sion]),
        ms=4,
        label="",
        xlabel="R [m]",
        ylabel="Z [m]",
        title=use_filled_grid ? "Interpolated log10 Sion" : "Solved-chord log10 Sion",
        colorbar_title="log10 Sion",
        aspect_ratio=:equal,
    )

    fig = plot(
        p1,
        p2,
        p3,
        p4;
        layout=(2, 2),
        size=(1650, 1120),
        left_margin=8 * Plots.mm,
        right_margin=12 * Plots.mm,
        top_margin=6 * Plots.mm,
        bottom_margin=8 * Plots.mm,
    )
    savefig(fig, outfile)
    return outfile
end

function _positive_log10_field(field::AbstractMatrix{<:Real})::Matrix{Float64}
    out = fill(NaN, size(field))
    mask = isfinite.(field) .& (field .> 0.0)
    out[mask] = log10.(field[mask])
    return out
end

function _plot_chord_guides!(p, grid)
    for ix in grid.chord_ixs
        vline!(p, [ix - 1]; color=:white, alpha=0.25, lw=1, label="")
    end
    return p
end

function save_uedge_kn1d_contours(out; outfile::AbstractString, use_filled_grid::Bool=true)
    state = out.state
    grid = use_filled_grid && out.filled_grid !== nothing ? out.filled_grid : out.grid
    ix_axis = collect(0:(size(state.te, 2) - 1))
    iy_axis = collect(0:(size(state.te, 1) - 1))
    sep_y = state.iysptrx

    p1 = contourf(
        ix_axis,
        iy_axis,
        _positive_log10_field(grid.nH);
        xlabel="UEDGE ix",
        ylabel="UEDGE iy",
        title=use_filled_grid ? "Interpolated log10 nH" : "Solved-chord log10 nH",
        colorbar_title="log10 nH",
        fill=true,
        legend=:bottomright,
    )
    hline!(p1, [sep_y]; color=:cyan, lw=2, label="separatrix")
    _plot_chord_guides!(p1, grid)

    p2 = contourf(
        ix_axis,
        iy_axis,
        _positive_log10_field(state.na);
        xlabel="UEDGE ix",
        ylabel="UEDGE iy",
        title="UEDGE log10 na",
        colorbar_title="log10 na",
        fill=true,
        legend=:bottomright,
    )
    hline!(p2, [sep_y]; color=:cyan, lw=2, label="separatrix")

    p3 = contourf(
        ix_axis,
        iy_axis,
        _positive_log10_field(grid.Sion);
        xlabel="UEDGE ix",
        ylabel="UEDGE iy",
        title=use_filled_grid ? "Interpolated log10 Sion" : "Solved-chord log10 Sion",
        colorbar_title="log10 Sion",
        fill=true,
        legend=:bottomright,
    )
    hline!(p3, [sep_y]; color=:cyan, lw=2, label="separatrix")
    _plot_chord_guides!(p3, grid)

    p4 = contourf(
        ix_axis,
        iy_axis,
        _positive_log10_field(state.ne);
        xlabel="UEDGE ix",
        ylabel="UEDGE iy",
        title="UEDGE log10 ne",
        colorbar_title="log10 ne",
        fill=true,
        legend=:bottomright,
    )
    hline!(p4, [sep_y]; color=:cyan, lw=2, label="separatrix")

    fig = plot(
        p1,
        p2,
        p3,
        p4;
        layout=(2, 2),
        size=(1650, 1120),
        left_margin=8 * Plots.mm,
        right_margin=12 * Plots.mm,
        top_margin=6 * Plots.mm,
        bottom_margin=8 * Plots.mm,
    )
    savefig(fig, outfile)
    return outfile
end

function _poloidal_angle_degrees(out; center=nothing)::Vector{Float64}
    state = out.state
    R = state.rm[1, :, :]
    Z = state.zm[1, :, :]
    sep = state.iysptrx + 1
    chord_ixs = [item.inputs.ix for item in out.chords]

    r0, z0 = if center === nothing
        (sum(R[sep, chord_ixs]) / length(chord_ixs), sum(Z[sep, chord_ixs]) / length(chord_ixs))
    else
        center
    end

    return [
        mod(rad2deg(atan(Z[sep, ix] - z0, R[sep, ix] - r0)), 360.0)
        for ix in chord_ixs
    ]
end

function _circular_angle_distance(angle::Real, reference::Real)::Float64
    return abs(mod(Float64(angle) - Float64(reference) + 180.0, 360.0) - 180.0)
end

function _line_color_values_and_labels(
    out,
    angles::AbstractVector{<:Real};
    line_color_by::Symbol=:angle,
    reference_angle_deg::Real=0.0,
)::Tuple{Vector{Float64},String,String}
    state = out.state
    Z = state.zm[1, :, :]
    sep = state.iysptrx + 1

    if line_color_by == :angle
        return Float64.(angles), "theta", "deg"
    elseif line_color_by == :angle_distance
        values = [_circular_angle_distance(angle, reference_angle_deg) for angle in angles]
        return values, "|theta-$(round(Float64(reference_angle_deg); digits=1))|", "deg"
    elseif line_color_by == :height
        values = [Float64(Z[sep, item.inputs.ix]) for item in out.chords]
        return values, "Zsep", "m"
    else
        throw(ArgumentError("line_color_by must be :angle, :angle_distance, or :height"))
    end
end

function _mapped_colors(values::AbstractVector{<:Real}; color=_line_color_gradient())
    isempty(values) && return Any[]
    vals = Float64.(values)
    lo, hi = extrema(vals)
    span = hi > lo ? hi - lo : 1.0
    grad = cgrad(color)
    return [get(grad, clamp((value - lo) / span, 0.0, 1.0)) for value in vals]
end

function _legend_indices(values::AbstractVector{<:Real}, max_entries::Integer)::Set{Int}
    n = length(values)
    max_i = Int(max_entries)
    max_i <= 0 && return Set{Int}()
    max_i >= n && return Set(1:n)

    order = sortperm(collect(values))
    selected = Int[]
    for k in 1:max_i
        idx = 1 + round(Int, (k - 1) * (n - 1) / max(max_i - 1, 1))
        push!(selected, order[idx])
    end
    return Set(unique(selected))
end

function _sample_indices_by_value(values::AbstractVector{<:Real}, max_entries)::Set{Int}
    n = length(values)
    max_entries === nothing && return Set(1:n)
    max_i = Int(max_entries)
    max_i <= 0 && return Set{Int}()
    max_i >= n && return Set(1:n)

    order = sortperm(collect(values))
    selected = Int[]
    for k in 1:max_i
        idx = 1 + round(Int, (k - 1) * (n - 1) / max(max_i - 1, 1))
        push!(selected, order[idx])
    end
    return Set(unique(selected))
end

function _sample_suffix(n_plotted::Integer, n_total::Integer)
    n_plotted >= n_total && return ""
    return " ($(n_plotted) of $(n_total) chords shown)"
end

function _combined_uedge_kn1d_density(state::UEDGEState, grid::UEDGEKN1DGridResults)
    combined = copy(state.na)
    inside = isfinite.(grid.nH) .& (grid.nH .> 0.0)
    combined[inside] = grid.nH[inside]
    source = fill(0.0, size(state.na))
    source[inside] .= 1.0
    return combined, source
end

function _plot_cell_field!(
    p,
    state::UEDGEState,
    field::AbstractMatrix{<:Real};
    colorbar_title::AbstractString,
    color=UEDGE_KN1D_FIELD_COLORMAP,
    clims=nothing,
)
    vals = log10.(Float64.(field[isfinite.(field) .& (field .> 0.0)]))
    isempty(vals) && return p
    lo, hi = clims === nothing ? (minimum(vals), maximum(vals)) : clims
    grad = cgrad(color)
    span = hi > lo ? hi - lo : 1.0

    for ix in axes(field, 2), iy in axes(field, 1)
        value = field[iy, ix]
        isfinite(value) && value > 0.0 || continue
        log_value = log10(value)
        fill_color = get(grad, clamp((log_value - lo) / span, 0.0, 1.0))

        rc = Float64.(state.rm[2:5, iy, ix])
        zc = Float64.(state.zm[2:5, iy, ix])
        all(isfinite, rc) && all(isfinite, zc) || continue
        center_r = sum(rc) / length(rc)
        center_z = sum(zc) / length(zc)
        order = sortperm([atan(zc[k] - center_z, rc[k] - center_r) for k in eachindex(rc)])
        rc = rc[order]
        zc = zc[order]

        plot!(
            p,
            Shape(rc, zc);
            fillcolor=fill_color,
            linecolor=fill_color,
            linewidth=0.5,
            label="",
        )
    end
    scatter!(
        p,
        [NaN, NaN],
        [NaN, NaN];
        marker_z=[lo, hi],
        color=grad,
        clims=(lo, hi),
        label="",
        colorbar_title=colorbar_title,
    )

    return p
end

function _cell_field_plot(
    state::UEDGEState,
    field::AbstractMatrix{<:Real};
    title::AbstractString,
    colorbar_title::AbstractString,
    color=UEDGE_KN1D_FIELD_COLORMAP,
    clims=nothing,
)
    p = plot(
        xlabel="R [m]",
        ylabel="Z [m]",
        title=title,
        aspect_ratio=:equal,
        legend=:bottomright,
    )
    _plot_cell_field!(
        p,
        state,
        field;
        colorbar_title=colorbar_title,
        color=color,
        clims=clims,
    )
    return p
end

"""
    _chord_rz_bounding_box(state, out; margin_frac=0.15)

R/Z bounding box spanning every chord's solved points (from the separatrix
out to each chord's deepest core point), padded by `margin_frac` of the box
size. Used to zoom cross-section plots into the near-LCFS region actually
covered by KN1D, rather than the whole vessel cross-section (mostly empty
outside that thin annulus).
"""
function _chord_rz_bounding_box(state::UEDGEState, out; margin_frac::Real=0.15)
    R = state.rm[1, :, :]
    Z = state.zm[1, :, :]
    r_pts = Float64[]
    z_pts = Float64[]
    for item in out.chords
        append!(r_pts, R[item.inputs.y_indices, item.inputs.ix])
        append!(z_pts, Z[item.inputs.y_indices, item.inputs.ix])
    end
    rmin, rmax = extrema(r_pts)
    zmin, zmax = extrema(z_pts)
    r_margin = (rmax - rmin) * margin_frac
    z_margin = (zmax - zmin) * margin_frac
    return (rmin - r_margin, rmax + r_margin), (zmin - z_margin, zmax + z_margin)
end

function save_uedge_kn1d_cross_section(
    out;
    outfile::AbstractString,
    use_filled_grid::Bool=true,
    angle_center=nothing,
    interpolate_cross_section::Bool=true,
    line_color_by::Symbol=:angle,
    reference_angle_deg::Real=0.0,
    max_line_legend_entries::Integer=6,
    line_colorbar::Bool=true,
    max_plotted_chords=nothing,
    zoom_near_lcfs::Bool=false,
    zoom_margin_frac::Real=0.15,
)
    state = out.state
    grid = use_filled_grid && out.filled_grid !== nothing ? out.filled_grid : out.grid
    R = state.rm[1, :, :]
    Z = state.zm[1, :, :]
    sep = state.iysptrx + 1
    angles = _poloidal_angle_degrees(out; center=angle_center)
    line_values, line_label, line_unit = _line_color_values_and_labels(
        out,
        angles;
        line_color_by=line_color_by,
        reference_angle_deg=reference_angle_deg,
    )
    colors = _mapped_colors(line_values)
    labeled_line_indices = _legend_indices(line_values, max_line_legend_entries)
    plotted_line_indices = _sample_indices_by_value(line_values, max_plotted_chords)
    sample_suffix = _sample_suffix(length(plotted_line_indices), length(out.chords))
    line_clims = (minimum(line_values), maximum(line_values))
    line_colorbar_title = isempty(line_unit) ? line_label : "$(line_label) [$line_unit]"

    combined_density, density_source = _combined_uedge_kn1d_density(state, grid)
    density_clims = _robust_log_clims(combined_density, state.na)
    positive_density = isfinite.(combined_density) .& (combined_density .> 0.0)
    kn1d_cells = positive_density .& (density_source .== 1.0)
    uedge_cells = positive_density .& (density_source .== 0.0)

    p1 = if interpolate_cross_section
        _cell_field_plot(
            state,
            combined_density;
            title="Combined neutral density",
            colorbar_title="log10 density",
            clims=density_clims,
        )
    else
        scatter(
            R[uedge_cells],
            Z[uedge_cells];
            marker_z=log10.(combined_density[uedge_cells]),
            ms=4,
            markerstrokewidth=0,
            label="UEDGE na outside KN1D-filled core",
            xlabel="R [m]",
            ylabel="Z [m]",
            title="Combined neutral density",
            colorbar_title="log10 density",
            aspect_ratio=:equal,
            legend=:bottomright,
        )
    end
    if !interpolate_cross_section
        scatter!(
            p1,
            R[kn1d_cells],
            Z[kn1d_cells];
            marker_z=log10.(combined_density[kn1d_cells]),
            ms=5,
            markerstrokewidth=0.3,
            markerstrokecolor=:black,
            label="KN1D_lite nH inside separatrix",
        )
    end
    plot!(p1, R[sep, :], Z[sep, :]; color=:cyan, lw=2, label="separatrix")
    for (k, item) in enumerate(out.chords)
        k in plotted_line_indices || continue
        plot!(
            p1,
            R[item.inputs.y_indices, item.inputs.ix],
            Z[item.inputs.y_indices, item.inputs.ix];
            color=:white,
            lw=0.8,
            alpha=0.35,
            label="",
        )
    end

    p2 = plot(
        title="Per-chord nH$(sample_suffix)",
        xlabel="x inward from separatrix [m]",
        ylabel="nH [m^-3]",
        yscale=:log10,
        colorbar=line_colorbar,
        colorbar_title=line_colorbar_title,
        clims=line_clims,
        legend=line_colorbar ? :bottomleft : true,
    )
    if line_colorbar
        scatter!(
            p2,
            fill(NaN, length(line_values)),
            fill(NaN, length(line_values));
            marker_z=line_values,
            color=_line_color_gradient(),
            clims=line_clims,
            label="",
        )
    end
    for (k, item) in enumerate(out.chords)
        k in plotted_line_indices || continue
        mask = isfinite.(item.result.nH) .& (item.result.nH .> 0.0)
        plot!(
            p2,
            item.result.xH[mask],
            item.result.nH[mask];
            color=colors[k],
            label=(!line_colorbar && k in labeled_line_indices) ? "$(line_label)=$(round(line_values[k]; digits=2)) $(line_unit)" : "",
        )

        uedge_na = state.na[item.inputs.y_indices, item.inputs.ix]
        mask_uedge = isfinite.(uedge_na) .& (uedge_na .> 0.0)
        plot!(
            p2,
            item.inputs.map_x[mask_uedge],
            uedge_na[mask_uedge];
            color=colors[k],
            lw=1.2,
            ls=:dash,
            alpha=0.85,
            label="",
        )
    end
    if line_colorbar
        plot!(p2, [NaN], [NaN]; color=:black, lw=1.6, label="KN1D_lite")
        plot!(p2, [NaN], [NaN]; color=:black, lw=1.6, ls=:dash, label="UEDGE na")
    end

    p3 = plot(
        title="Per-chord Sion$(sample_suffix)",
        xlabel="x inward from separatrix [m]",
        ylabel="Sion [m^-3 s^-1]",
        yscale=:log10,
        colorbar=line_colorbar,
        colorbar_title=line_colorbar_title,
        clims=line_clims,
        legend=!line_colorbar,
    )
    if line_colorbar
        scatter!(
            p3,
            fill(NaN, length(line_values)),
            fill(NaN, length(line_values));
            marker_z=line_values,
            color=_line_color_gradient(),
            clims=line_clims,
            label="",
        )
    end
    for (k, item) in enumerate(out.chords)
        k in plotted_line_indices || continue
        mask = isfinite.(item.result.Sion) .& (item.result.Sion .> 0.0)
        plot!(
            p3,
            item.result.xH[mask],
            item.result.Sion[mask];
            color=colors[k],
            label=(!line_colorbar && k in labeled_line_indices) ? "$(line_label)=$(round(line_values[k]; digits=2)) $(line_unit)" : "",
        )
    end

    p4 = if interpolate_cross_section
        _cell_field_plot(
            state,
            state.na;
            title="UEDGE neutral density",
            colorbar_title="log10 na",
            clims=density_clims,
        )
    else
        positive_na = isfinite.(state.na) .& (state.na .> 0.0)
        scatter(
            R[positive_na],
            Z[positive_na];
            marker_z=log10.(state.na[positive_na]),
            ms=4,
            markerstrokewidth=0,
            label="",
            xlabel="R [m]",
            ylabel="Z [m]",
            title="UEDGE neutral density",
            colorbar_title="log10 na",
            aspect_ratio=:equal,
        )
    end
    plot!(p4, R[sep, :], Z[sep, :]; color=:cyan, lw=2, label="separatrix")

    if zoom_near_lcfs
        rlims, zlims = _chord_rz_bounding_box(state, out; margin_frac=zoom_margin_frac)
        plot!(p1, xlims=rlims, ylims=zlims)
        plot!(p4, xlims=rlims, ylims=zlims)
    end

    fig = plot(
        p1,
        p2,
        p3,
        p4;
        layout=(2, 2),
        size=(1700, 1150),
        left_margin=9 * Plots.mm,
        right_margin=14 * Plots.mm,
        top_margin=7 * Plots.mm,
        bottom_margin=9 * Plots.mm,
    )
    savefig(fig, outfile)
    return outfile
end

function _positive_values(field::AbstractMatrix{<:Real})::Vector{Float64}
    return Float64.(field[isfinite.(field) .& (field .> 0.0)])
end

function _log_clims(fields::AbstractMatrix{<:Real}...)::Tuple{Float64,Float64}
    vals = reduce(vcat, [_positive_values(field) for field in fields])
    isempty(vals) && return (0.0, 1.0)
    return minimum(log10.(vals)), maximum(log10.(vals))
end

function _robust_log_clims(fields::AbstractMatrix{<:Real}...; lo_frac::Real=0.02, hi_frac::Real=0.98)::Tuple{Float64,Float64}
    vals = sort(log10.(reduce(vcat, [_positive_values(field) for field in fields])))
    isempty(vals) && return (0.0, 1.0)
    lo_i = clamp(1 + floor(Int, Float64(lo_frac) * (length(vals) - 1)), 1, length(vals))
    hi_i = clamp(1 + ceil(Int, Float64(hi_frac) * (length(vals) - 1)), 1, length(vals))
    vals[lo_i] < vals[hi_i] && return vals[lo_i], vals[hi_i]
    return vals[1], vals[end]
end

function _ratio_field(numerator::AbstractMatrix{<:Real}, denominator::AbstractMatrix{<:Real})::Matrix{Float64}
    ratio = fill(NaN, size(numerator))
    mask = isfinite.(numerator) .& isfinite.(denominator) .& (numerator .> 0.0) .& (denominator .> 0.0)
    ratio[mask] = numerator[mask] ./ denominator[mask]
    return ratio
end

function _comparison_fields(state::UEDGEState, grid::UEDGEKN1DGridResults, field::Symbol)
    if field == :source
        return grid.Sion, _uedge_ionization_magnitude(state), "ionization source", "Sion", "-siz", "m^-3 s^-1"
    elseif field == :density
        return grid.nH, state.na, "neutral density", "nH", "na", "m^-3"
    else
        throw(ArgumentError("field must be :source or :density"))
    end
end

function _chord_difference_scores(out; field::Symbol=:source)
    state = out.state
    grid = out.grid
    grid === nothing && throw(ArgumentError("Chord-difference ranking requires map_to_uedge_grid=true"))
    kn1d_field, uedge_field, _, _, _, _ = _comparison_fields(state, grid, field)

    scores = NamedTuple[]
    for (k, item) in enumerate(out.chords)
        ix = item.inputs.ix
        y = item.inputs.y_indices
        kn1d = kn1d_field[y, ix]
        uedge = uedge_field[y, ix]
        mask = isfinite.(kn1d) .& isfinite.(uedge) .& (kn1d .> 0.0) .& (uedge .> 0.0)
        if !any(mask)
            push!(
                scores,
                (
                    chord_index=k,
                    ix=ix,
                    rms_log10_ratio=NaN,
                    mean_abs_log10_ratio=NaN,
                    max_abs_log10_ratio=NaN,
                    compared_cells=0,
                ),
            )
            continue
        end

        log_ratio = log10.(kn1d[mask] ./ uedge[mask])
        vol = state.vol[y, ix][mask]
        valid_vol = isfinite.(vol) .& (vol .> 0.0)
        weights = all(valid_vol) ? Float64.(vol) : ones(length(log_ratio))
        weight_sum = sum(weights)
        rms = sqrt(sum(weights .* log_ratio .^ 2) / weight_sum)
        mean_abs = sum(weights .* abs.(log_ratio)) / weight_sum
        push!(
            scores,
            (
                chord_index=k,
                ix=ix,
                rms_log10_ratio=rms,
                mean_abs_log10_ratio=mean_abs,
                max_abs_log10_ratio=maximum(abs.(log_ratio)),
                compared_cells=count(mask),
            ),
        )
    end
    return scores
end

function _top_chord_difference_scores(out; field::Symbol=:source, n_chords::Integer=8)
    scores = _chord_difference_scores(out; field=field)
    finite_scores = filter(score -> isfinite(score.rms_log10_ratio), scores)
    order = sortperm([score.rms_log10_ratio for score in finite_scores]; rev=true)
    return finite_scores[order[1:min(Int(n_chords), length(order))]]
end

function _uedge_ionization_magnitude(state::UEDGEState)::Matrix{Float64}
    negative = count(isfinite.(state.siz) .& (state.siz .< 0.0))
    positive = count(isfinite.(state.siz) .& (state.siz .> 0.0))
    return negative > positive ? -state.siz : copy(state.siz)
end

function _reconstructed_uedge_ionization(state::UEDGEState)::Matrix{Float64}
    reconstructed = fill(NaN, size(state.na))
    for ix in axes(reconstructed, 2), iy in axes(reconstructed, 1)
        na = state.na[iy, ix]
        ne = state.ne[iy, ix]
        te = state.te[iy, ix]
        if isfinite(na) && isfinite(ne) && isfinite(te) && na > 0.0 && ne > 0.0 && te > 0.0
            reconstructed[iy, ix] = na * ne * KN1DJl.collrad_sigmav_ion_h0(ne, te)
        end
    end
    return reconstructed
end

function _finite_positive_volume_mask(field::AbstractMatrix{<:Real}, vol::AbstractMatrix{<:Real})
    return isfinite.(field) .& isfinite.(vol) .& (field .> 0.0) .& (vol .> 0.0)
end

function _volume_integral(field::AbstractMatrix{<:Real}, vol::AbstractMatrix{<:Real})::Float64
    mask = _finite_positive_volume_mask(field, vol)
    any(mask) || return NaN
    return sum(field[mask] .* vol[mask])
end

function uedge_kn1d_volume_integrals(out; use_filled_grid::Bool=true)
    state = out.state
    grid = use_filled_grid && out.filled_grid !== nothing ? out.filled_grid : out.grid
    uedge_sion = _uedge_ionization_magnitude(state)
    reconstructed = _reconstructed_uedge_ionization(state)
    density_mask = isfinite.(grid.nH) .& (grid.nH .> 0.0) .&
                   isfinite.(state.na) .& (state.na .> 0.0) .&
                   isfinite.(state.vol) .& (state.vol .> 0.0)
    source_mask = isfinite.(grid.Sion) .& (grid.Sion .> 0.0) .&
                  isfinite.(uedge_sion) .& (uedge_sion .> 0.0) .&
                  isfinite.(state.vol) .& (state.vol .> 0.0)
    return (
        kn1d_sion=_volume_integral(grid.Sion, state.vol),
        uedge_siz=_volume_integral(uedge_sion, state.vol),
        uedge_reconstructed=_volume_integral(reconstructed, state.vol),
        uedge_srec=_volume_integral(state.srec, state.vol),
        uedge_scx=_volume_integral(state.scx, state.vol),
        kn1d_nH_inventory=_volume_integral(grid.nH, state.vol),
        uedge_na_inventory=_volume_integral(state.na, state.vol),
        same_mask_kn1d_sion=sum(grid.Sion[source_mask] .* state.vol[source_mask]),
        same_mask_uedge_siz=sum(uedge_sion[source_mask] .* state.vol[source_mask]),
        same_mask_kn1d_nH_inventory=sum(grid.nH[density_mask] .* state.vol[density_mask]),
        same_mask_uedge_na_inventory=sum(state.na[density_mask] .* state.vol[density_mask]),
        same_mask_source_cells=count(source_mask),
        same_mask_density_cells=count(density_mask),
    )
end

function _write_volume_integrals(path::AbstractString, integrals)
    open(path, "w") do io
        println(io, "Volume-integrated diagnostics")
        println(io, "kn1d_sion [part/s] = ", integrals.kn1d_sion)
        println(io, "uedge_siz_magnitude [part/s] = ", integrals.uedge_siz)
        println(io, "uedge_reconstructed_na_ne_collrad [part/s] = ", integrals.uedge_reconstructed)
        println(io, "uedge_srec [part/s] = ", integrals.uedge_srec)
        println(io, "uedge_scx [reactions/s] = ", integrals.uedge_scx)
        println(io, "kn1d_nH_inventory [part] = ", integrals.kn1d_nH_inventory)
        println(io, "uedge_na_inventory [part] = ", integrals.uedge_na_inventory)
        println(io, "kn1d_sion / uedge_siz = ", integrals.kn1d_sion / integrals.uedge_siz)
        println(io, "uedge_reconstructed / uedge_siz = ", integrals.uedge_reconstructed / integrals.uedge_siz)
        println(io, "kn1d_nH_inventory / uedge_na_inventory = ", integrals.kn1d_nH_inventory / integrals.uedge_na_inventory)
        println(io)
        println(io, "Same-mask diagnostics over cells where KN1D and UEDGE are both defined")
        println(io, "same_mask_source_cells = ", integrals.same_mask_source_cells)
        println(io, "same_mask_density_cells = ", integrals.same_mask_density_cells)
        println(io, "same_mask_kn1d_sion [part/s] = ", integrals.same_mask_kn1d_sion)
        println(io, "same_mask_uedge_siz_magnitude [part/s] = ", integrals.same_mask_uedge_siz)
        println(io, "same_mask_kn1d_sion / same_mask_uedge_siz = ", integrals.same_mask_kn1d_sion / integrals.same_mask_uedge_siz)
        println(io, "same_mask_kn1d_nH_inventory [part] = ", integrals.same_mask_kn1d_nH_inventory)
        println(io, "same_mask_uedge_na_inventory [part] = ", integrals.same_mask_uedge_na_inventory)
        println(io, "same_mask_kn1d_nH_inventory / same_mask_uedge_na_inventory = ", integrals.same_mask_kn1d_nH_inventory / integrals.same_mask_uedge_na_inventory)
    end
    return path
end

function _source_matching_incident_n0_scale(out; use_filled_grid::Bool=true)::Float64
    integrals = uedge_kn1d_volume_integrals(out; use_filled_grid=use_filled_grid)
    isfinite(integrals.same_mask_kn1d_sion) && integrals.same_mask_kn1d_sion > 0.0 ||
        throw(ArgumentError("Cannot calibrate incident_n0_scale because same-mask KN1D Sion is not positive"))
    isfinite(integrals.same_mask_uedge_siz) && integrals.same_mask_uedge_siz > 0.0 ||
        throw(ArgumentError("Cannot calibrate incident_n0_scale because same-mask UEDGE -siz is not positive"))
    return integrals.same_mask_uedge_siz / integrals.same_mask_kn1d_sion
end

function run_source_calibrated_uedge_kn1d_lite_chords(
    uedge_state_path::AbstractString;
    use_filled_grid::Bool=true,
    kwargs...,
)::NamedTuple
    uncalibrated = run_uedge_kn1d_lite_chords(uedge_state_path; kwargs...)
    scale = _source_matching_incident_n0_scale(uncalibrated; use_filled_grid=use_filled_grid)
    calibrated = run_uedge_kn1d_lite_chords(
        uedge_state_path;
        kwargs...,
        incident_n0_scale=scale,
    )
    return (uncalibrated=uncalibrated, calibrated=calibrated, incident_n0_scale=scale)
end

function save_uedge_kn1d_diagnostic(
    out;
    outfile::AbstractString,
    summary_outfile::Union{Nothing,AbstractString}=nothing,
    use_filled_grid::Bool=true,
)
    state = out.state
    grid = use_filled_grid && out.filled_grid !== nothing ? out.filled_grid : out.grid
    R = state.rm[1, :, :]
    Z = state.zm[1, :, :]
    sep = state.iysptrx + 1

    uedge_sion = _uedge_ionization_magnitude(state)
    reconstructed = _reconstructed_uedge_ionization(state)
    source_ratio = _ratio_field(grid.Sion, uedge_sion)
    reconstructed_ratio = _ratio_field(reconstructed, uedge_sion)

    source_clims = _robust_log_clims(uedge_sion, reconstructed, grid.Sion)
    density_clims = _robust_log_clims(state.na, grid.nH)

    p1 = _cell_field_plot(
        state,
        uedge_sion;
        title="UEDGE -siz",
        colorbar_title="log10 source",
        clims=source_clims,
    )
    plot!(p1, R[sep, :], Z[sep, :]; color=:cyan, lw=2, label="separatrix")

    p2 = _cell_field_plot(
        state,
        state.na;
        title="UEDGE neutral density",
        colorbar_title="log10 na",
        clims=density_clims,
    )
    plot!(p2, R[sep, :], Z[sep, :]; color=:cyan, lw=2, label="separatrix")

    p3 = _cell_field_plot(
        state,
        reconstructed;
        title="na * ne * collrad",
        colorbar_title="log10 source",
        clims=source_clims,
    )
    plot!(p3, R[sep, :], Z[sep, :]; color=:cyan, lw=2, label="separatrix")

    p4 = _cell_field_plot(
        state,
        grid.Sion;
        title="KN1D_lite Sion",
        colorbar_title="log10 source",
        clims=source_clims,
    )
    plot!(p4, R[sep, :], Z[sep, :]; color=:cyan, lw=2, label="separatrix")

    p5 = _cell_field_plot(
        state,
        grid.nH;
        title="KN1D_lite nH",
        colorbar_title="log10 nH",
        clims=density_clims,
    )
    plot!(p5, R[sep, :], Z[sep, :]; color=:cyan, lw=2, label="separatrix")

    p6 = _cell_field_plot(
        state,
        source_ratio;
        title="KN1D / UEDGE source",
        colorbar_title="log10 ratio",
        color=UEDGE_KN1D_RATIO_COLORMAP,
        clims=(-2.0, 2.0),
    )
    plot!(p6, R[sep, :], Z[sep, :]; color=:cyan, lw=2, label="separatrix")

    fig = plot(
        p1,
        p2,
        p3,
        p4,
        p5,
        p6;
        layout=(2, 3),
        size=(2200, 1350),
        left_margin=8 * Plots.mm,
        right_margin=14 * Plots.mm,
        top_margin=7 * Plots.mm,
        bottom_margin=9 * Plots.mm,
    )
    savefig(fig, outfile)

    integrals = uedge_kn1d_volume_integrals(out; use_filled_grid=use_filled_grid)
    if summary_outfile !== nothing
        _write_volume_integrals(summary_outfile, integrals)
    end

    reconstructed_ratio_vals = reconstructed_ratio[isfinite.(reconstructed_ratio) .& (reconstructed_ratio .> 0.0)]
    if !isempty(reconstructed_ratio_vals)
        println("median reconstructed/UEDGE source ratio = ", median(reconstructed_ratio_vals))
    end
    println("volume integrals = ", integrals)
    return outfile
end

function _write_chord_difference_scores(path::AbstractString, scores; field::Symbol)
    open(path, "w") do io
        println(io, "Worst chord diagnostics for field = ", field)
        println(io, "score = volume-weighted RMS log10(KN1D/UEDGE) along solved chord")
        println(io, "chord_index, ix_julia, ix_uedge, rms_log10_ratio, mean_abs_log10_ratio, max_abs_log10_ratio, compared_cells")
        for score in scores
            println(
                io,
                join(
                    (
                        score.chord_index,
                        score.ix,
                        score.ix - 1,
                        score.rms_log10_ratio,
                        score.mean_abs_log10_ratio,
                        score.max_abs_log10_ratio,
                        score.compared_cells,
                    ),
                    ", ",
                ),
            )
        end
    end
    return path
end

function save_uedge_kn1d_worst_chords(
    out;
    outfile::AbstractString,
    field::Symbol=:source,
    n_chords::Integer=8,
    summary_outfile::Union{Nothing,AbstractString}=nothing,
)
    state = out.state
    grid = out.grid
    grid === nothing && throw(ArgumentError("Worst-chord plot requires map_to_uedge_grid=true"))

    R = state.rm[1, :, :]
    Z = state.zm[1, :, :]
    sep = state.iysptrx + 1
    scores = _top_chord_difference_scores(out; field=field, n_chords=n_chords)
    isempty(scores) && throw(ArgumentError("No finite chord differences were available to plot"))
    selected = Set(score.chord_index for score in scores)
    score_values = [score.rms_log10_ratio for score in scores]
    colors = _mapped_colors(score_values)

    kn1d_field, uedge_field, field_label, kn1d_label, uedge_label, units = _comparison_fields(state, grid, field)
    field_clims = _robust_log_clims(kn1d_field, uedge_field)
    ratio = _ratio_field(kn1d_field, uedge_field)

    p1 = _cell_field_plot(
        state,
        uedge_field;
        title="UEDGE $(field_label)",
        colorbar_title="log10 $(uedge_label)",
        clims=field_clims,
    )
    plot!(p1, R[sep, :], Z[sep, :]; color=:cyan, lw=2, label="separatrix")
    for (k, item) in enumerate(out.chords)
        plot!(
            p1,
            R[item.inputs.y_indices, item.inputs.ix],
            Z[item.inputs.y_indices, item.inputs.ix];
            color=k in selected ? :white : :gray,
            lw=k in selected ? 2.0 : 0.5,
            alpha=k in selected ? 0.95 : 0.2,
            label="",
        )
    end
    plot!(p1, [NaN], [NaN]; color=:white, lw=2, label="selected worst chords")

    p2 = _cell_field_plot(
        state,
        ratio;
        title="KN1D/UEDGE $(field_label) ratio",
        colorbar_title="log10 ratio",
        color=UEDGE_KN1D_RATIO_COLORMAP,
        clims=(-2.0, 2.0),
    )
    plot!(p2, R[sep, :], Z[sep, :]; color=:cyan, lw=2, label="separatrix")
    for score in scores
        item = out.chords[score.chord_index]
        plot!(
            p2,
            R[item.inputs.y_indices, item.inputs.ix],
            Z[item.inputs.y_indices, item.inputs.ix];
            color=:black,
            lw=1.4,
            alpha=0.75,
            label="",
        )
    end

    p3 = plot(
        title="Worst-chord $(field_label) comparisons",
        xlabel="x inward from separatrix [m]",
        ylabel="$(field_label) [$(units)]",
        yscale=:log10,
        legend=:outerright,
    )
    for (j, score) in enumerate(scores)
        item = out.chords[score.chord_index]
        y = item.inputs.y_indices
        ix = item.inputs.ix
        color = colors[j]

        kn1d = kn1d_field[y, ix]
        uedge = uedge_field[y, ix]
        mask_kn1d = isfinite.(kn1d) .& (kn1d .> 0.0)
        mask_uedge = isfinite.(uedge) .& (uedge .> 0.0)
        label = "ix=$(ix - 1), rms=$(round(score.rms_log10_ratio; digits=2))"

        plot!(
            p3,
            item.inputs.map_x[mask_kn1d],
            kn1d[mask_kn1d];
            color=color,
            lw=1.7,
            label=label,
        )
        plot!(
            p3,
            item.inputs.map_x[mask_uedge],
            uedge[mask_uedge];
            color=color,
            lw=1.3,
            ls=:dash,
            alpha=0.85,
            label="",
        )
    end
    plot!(p3, [NaN], [NaN]; color=:black, lw=1.6, label="KN1D $(kn1d_label)")
    plot!(p3, [NaN], [NaN]; color=:black, lw=1.6, ls=:dash, label="UEDGE $(uedge_label)")

    p4 = bar(
        string.([score.ix - 1 for score in scores]),
        score_values;
        title="Worst-chord ranking",
        xlabel="UEDGE ix",
        ylabel="RMS log10(KN1D/UEDGE)",
        legend=false,
        color=colors,
        xrotation=35,
    )

    fig = plot(
        p1,
        p2,
        p3,
        p4;
        layout=(2, 2),
        size=(1900, 1250),
        left_margin=9 * Plots.mm,
        right_margin=18 * Plots.mm,
        top_margin=7 * Plots.mm,
        bottom_margin=10 * Plots.mm,
    )
    savefig(fig, outfile)

    if summary_outfile !== nothing
        _write_chord_difference_scores(summary_outfile, scores; field=field)
    end
    return outfile
end

function _collrad_sigmav_profile(ne::AbstractVector{<:Real}, te::AbstractVector{<:Real})::Vector{Float64}
    sigmav = fill(NaN, length(ne))
    for i in eachindex(sigmav)
        if isfinite(ne[i]) && isfinite(te[i]) && ne[i] > 0.0 && te[i] > 0.0
            sigmav[i] = KN1DJl.collrad_sigmav_ion_h0(ne[i], te[i])
        end
    end
    return sigmav
end

function save_uedge_kn1d_source_factor_diagnostic(
    out;
    outfile::AbstractString,
    n_chords::Integer=4,
    summary_outfile::Union{Nothing,AbstractString}=nothing,
)
    state = out.state
    grid = out.grid
    grid === nothing && throw(ArgumentError("Source-factor diagnostic requires map_to_uedge_grid=true"))

    scores = _top_chord_difference_scores(out; field=:source, n_chords=n_chords)
    isempty(scores) && throw(ArgumentError("No finite source-difference chords were available to plot"))
    score_values = [score.rms_log10_ratio for score in scores]
    colors = _mapped_colors(score_values)
    uedge_sion = _uedge_ionization_magnitude(state)

    p1 = plot(
        title="Neutral density on worst source chords",
        xlabel="x inward from separatrix [m]",
        ylabel="neutral density [m^-3]",
        yscale=:log10,
        legend=:outerright,
    )
    p2 = plot(
        title="Electron density",
        xlabel="x inward from separatrix [m]",
        ylabel="ne [m^-3]",
        yscale=:log10,
        legend=false,
    )
    p3 = plot(
        title="Electron temperature",
        xlabel="x inward from separatrix [m]",
        ylabel="Te [eV]",
        legend=false,
    )
    p4 = plot(
        title="collrad <sigma v>",
        xlabel="x inward from separatrix [m]",
        ylabel="<sigma v> [m^3/s]",
        yscale=:log10,
        legend=false,
    )
    p5 = plot(
        title="Source reconstruction",
        xlabel="x inward from separatrix [m]",
        ylabel="source [m^-3 s^-1]",
        yscale=:log10,
        legend=:outerright,
    )
    p6 = plot(
        title="Source ratios",
        xlabel="x inward from separatrix [m]",
        ylabel="ratio",
        yscale=:log10,
        legend=false,
    )

    for (j, score) in enumerate(scores)
        item = out.chords[score.chord_index]
        y = item.inputs.y_indices
        ix = item.inputs.ix
        x = item.inputs.map_x
        color = colors[j]
        label = "ix=$(ix - 1), rms=$(round(score.rms_log10_ratio; digits=2))"

        nH = grid.nH[y, ix]
        na = state.na[y, ix]
        ne = state.ne[y, ix]
        te = state.te[y, ix]
        sigmav = _collrad_sigmav_profile(ne, te)
        reconstructed = nH .* ne .* sigmav
        kn1d_sion = grid.Sion[y, ix]
        uedge = uedge_sion[y, ix]
        source_ratio = kn1d_sion ./ uedge
        recon_ratio = reconstructed ./ uedge

        mask_nH = isfinite.(nH) .& (nH .> 0.0)
        mask_na = isfinite.(na) .& (na .> 0.0)
        mask_ne = isfinite.(ne) .& (ne .> 0.0)
        mask_te = isfinite.(te) .& (te .> 0.0)
        mask_sigmav = isfinite.(sigmav) .& (sigmav .> 0.0)
        mask_kn1d_sion = isfinite.(kn1d_sion) .& (kn1d_sion .> 0.0)
        mask_reconstructed = isfinite.(reconstructed) .& (reconstructed .> 0.0)
        mask_uedge = isfinite.(uedge) .& (uedge .> 0.0)
        mask_source_ratio = isfinite.(source_ratio) .& (source_ratio .> 0.0)
        mask_recon_ratio = isfinite.(recon_ratio) .& (recon_ratio .> 0.0)

        plot!(p1, x[mask_nH], nH[mask_nH]; color=color, lw=1.7, label=label)
        plot!(p1, x[mask_na], na[mask_na]; color=color, lw=1.2, ls=:dash, alpha=0.85, label="")
        plot!(p2, x[mask_ne], ne[mask_ne]; color=color, lw=1.5, label="")
        plot!(p3, x[mask_te], te[mask_te]; color=color, lw=1.5, label="")
        plot!(p4, x[mask_sigmav], sigmav[mask_sigmav]; color=color, lw=1.5, label="")
        plot!(p5, x[mask_kn1d_sion], kn1d_sion[mask_kn1d_sion]; color=color, lw=1.7, label=label)
        plot!(p5, x[mask_reconstructed], reconstructed[mask_reconstructed]; color=color, lw=1.2, ls=:dot, alpha=0.9, label="")
        plot!(p5, x[mask_uedge], uedge[mask_uedge]; color=color, lw=1.2, ls=:dash, alpha=0.85, label="")
        plot!(p6, x[mask_source_ratio], source_ratio[mask_source_ratio]; color=color, lw=1.5, label="")
        plot!(p6, x[mask_recon_ratio], recon_ratio[mask_recon_ratio]; color=color, lw=1.2, ls=:dot, alpha=0.9, label="")
    end

    plot!(p1, [NaN], [NaN]; color=:black, lw=1.6, label="KN1D nH")
    plot!(p1, [NaN], [NaN]; color=:black, lw=1.6, ls=:dash, label="UEDGE na")
    plot!(p5, [NaN], [NaN]; color=:black, lw=1.6, label="KN1D Sion")
    plot!(p5, [NaN], [NaN]; color=:black, lw=1.4, ls=:dot, label="nH*ne*collrad")
    plot!(p5, [NaN], [NaN]; color=:black, lw=1.4, ls=:dash, label="UEDGE -siz")

    fig = plot(
        p1, p2, p3, p4, p5, p6;
        layout=(2, 3),
        size=(2250, 1350),
        left_margin=9 * Plots.mm,
        right_margin=18 * Plots.mm,
        top_margin=7 * Plots.mm,
        bottom_margin=9 * Plots.mm,
    )
    savefig(fig, outfile)

    if summary_outfile !== nothing
        _write_chord_difference_scores(summary_outfile, scores; field=:source)
    end
    return outfile
end

function save_uedge_kn1d_source_comparison(
    out;
    outfile::AbstractString,
    use_filled_grid::Bool=true,
    line_color_by::Symbol=:height,
    reference_angle_deg::Real=0.0,
    line_colorbar::Bool=true,
    max_plotted_chords=nothing,
)
    state = out.state
    grid = use_filled_grid && out.filled_grid !== nothing ? out.filled_grid : out.grid
    R = state.rm[1, :, :]
    Z = state.zm[1, :, :]
    sep = state.iysptrx + 1
    angles = _poloidal_angle_degrees(out)
    line_values, line_label, line_unit = _line_color_values_and_labels(
        out,
        angles;
        line_color_by=line_color_by,
        reference_angle_deg=reference_angle_deg,
    )
    colors = _mapped_colors(line_values)
    plotted_line_indices = _sample_indices_by_value(line_values, max_plotted_chords)
    sample_suffix = _sample_suffix(length(plotted_line_indices), length(out.chords))
    line_clims = (minimum(line_values), maximum(line_values))
    line_colorbar_title = isempty(line_unit) ? line_label : "$(line_label) [$line_unit]"
    uedge_sion = _uedge_ionization_magnitude(state)
    source_clims = _robust_log_clims(grid.Sion, uedge_sion)

    p1 = _cell_field_plot(
        state,
        grid.Sion;
        title="KN1D_lite ionization source",
        colorbar_title="log10 Sion",
        clims=source_clims,
    )
    plot!(p1, R[sep, :], Z[sep, :]; color=:cyan, lw=2, label="separatrix")

    p2 = _cell_field_plot(
        state,
        uedge_sion;
        title="UEDGE ionization source",
        colorbar_title="log10 -siz",
        clims=source_clims,
    )
    plot!(p2, R[sep, :], Z[sep, :]; color=:cyan, lw=2, label="separatrix")

    ratio = _ratio_field(grid.Sion, uedge_sion)
    p3 = _cell_field_plot(
        state,
        ratio;
        title="Source ratio",
        colorbar_title="log10 KN1D/UEDGE",
        color=UEDGE_KN1D_RATIO_COLORMAP,
        clims=(-2.0, 2.0),
    )
    plot!(p3, R[sep, :], Z[sep, :]; color=:cyan, lw=2, label="separatrix")

    p4 = plot(
        title="Per-chord source comparison$(sample_suffix)",
        xlabel="x inward from separatrix [m]",
        ylabel="ionization source [m^-3 s^-1]",
        yscale=:log10,
        colorbar=line_colorbar,
        colorbar_title=line_colorbar_title,
        clims=line_clims,
        legend=:bottomleft,
    )
    if line_colorbar
        scatter!(
            p4,
            fill(NaN, length(line_values)),
            fill(NaN, length(line_values));
            marker_z=line_values,
            color=_line_color_gradient(),
            clims=line_clims,
            label="",
        )
    end
    for (k, item) in enumerate(out.chords)
        k in plotted_line_indices || continue
        color = colors[k]

        mask_kn1d = isfinite.(item.result.Sion) .& (item.result.Sion .> 0.0)
        plot!(
            p4,
            item.result.xH[mask_kn1d],
            item.result.Sion[mask_kn1d];
            color=color,
            lw=1.4,
            label="",
        )

        uedge_x = item.inputs.map_x
        uedge_siz = uedge_sion[item.inputs.y_indices, item.inputs.ix]
        mask_uedge = isfinite.(uedge_siz) .& (uedge_siz .> 0.0)
        plot!(
            p4,
            uedge_x[mask_uedge],
            uedge_siz[mask_uedge];
            color=color,
            lw=1.2,
            ls=:dash,
            alpha=0.85,
            label="",
        )
    end
    plot!(p4, [NaN], [NaN]; color=:black, lw=1.6, label="KN1D_lite")
    plot!(p4, [NaN], [NaN]; color=:black, lw=1.6, ls=:dash, label="UEDGE -siz")

    fig = plot(
        p1,
        p2,
        p3,
        p4;
        layout=(2, 2),
        size=(1700, 1150),
        left_margin=9 * Plots.mm,
        right_margin=14 * Plots.mm,
        top_margin=7 * Plots.mm,
        bottom_margin=9 * Plots.mm,
    )
    savefig(fig, outfile)
    return outfile
end

function save_uedge_kn1d_poloidal_correction(
    out;
    outfile::AbstractString,
    D_pol::Real=1.0,
    use_filled_grid::Bool=true,
)
    state = out.state
    grid = use_filled_grid && out.filled_grid !== nothing ? out.filled_grid : out.grid
    corr = finite_volume_poloidal_correction(state, grid; D_pol=D_pol)

    R = state.rm[1, :, :]
    Z = state.zm[1, :, :]
    sep = state.iysptrx + 1
    uedge_sion = _uedge_ionization_magnitude(state)

    source_clims = _robust_log_clims(grid.Sion, uedge_sion, corr.Sion_corrected)
    correction_clims = _robust_log_clims(abs.(corr.S_diff), abs.(corr.S_conv), abs.(corr.S_total))

    p1 = _cell_field_plot(
        state,
        grid.Sion;
        title="KN1D Sion",
        colorbar_title="log10 Sion",
        clims=source_clims,
    )

    p2 = _cell_field_plot(
        state,
        uedge_sion;
        title="UEDGE -siz",
        colorbar_title="log10 -siz",
        clims=source_clims,
    )

    p3 = _cell_field_plot(
        state,
        abs.(corr.S_diff);
        title="|diffusive correction|, D=$(D_pol)",
        colorbar_title="log10 |S_diff|",
        clims=correction_clims,
    )

    p4 = _cell_field_plot(
        state,
        abs.(corr.S_conv);
        title="|convective correction|",
        colorbar_title="log10 |S_conv|",
        clims=correction_clims,
    )

    p5 = _cell_field_plot(
        state,
        abs.(corr.S_total);
        title="|total FV correction|",
        colorbar_title="log10 |S_total|",
        clims=correction_clims,
    )

    p6 = _cell_field_plot(
        state,
        corr.Sion_corrected;
        title="KN1D Sion corrected",
        colorbar_title="log10 corrected",
        clims=source_clims,
    )

    for p in (p1, p2, p3, p4, p5, p6)
        plot!(p, R[sep, :], Z[sep, :]; color=:cyan, lw=2, label="separatrix")
    end

    fig = plot(
        p1, p2, p3, p4, p5, p6;
        layout=(2, 3),
        size=(2200, 1350),
        left_margin=9 * Plots.mm,
        right_margin=14 * Plots.mm,
        top_margin=7 * Plots.mm,
        bottom_margin=9 * Plots.mm,
    )
    savefig(fig, outfile)
    return outfile
end

function save_uedge_kn1d_geometry_diagnostic(
    state::UEDGEState;
    outfile::AbstractString,
    nchords::Integer=32,
)
    straight = uedge_to_kn1d_lite_chords(state; nchords=nchords, chord_distance=:straight_line)
    arc = uedge_to_kn1d_lite_chords(state; nchords=nchords, chord_distance=:arc_length)
    length(straight) == length(arc) ||
        throw(ArgumentError("Straight-line and arc-length chord selections produced different chord counts"))

    R = state.rm[1, :, :]
    Z = state.zm[1, :, :]
    sep = state.iysptrx + 1
    endpoint_ratio = Float64[]
    endpoint_delta = Float64[]
    ix_axis = Int[]

    p1 = plot(
        R[sep, :],
        Z[sep, :];
        color=:cyan,
        lw=2,
        label="separatrix",
        xlabel="R [m]",
        ylabel="Z [m]",
        title="UEDGE chord geometry",
        aspect_ratio=:equal,
        legend=:bottomright,
    )
    for item in arc
        plot!(
            p1,
            R[item.y_indices, item.ix],
            Z[item.y_indices, item.ix];
            color=:white,
            lw=1.0,
            alpha=0.55,
            label="",
        )
    end
    plot!(p1, [NaN], [NaN]; color=:white, lw=1, label="sampled radial columns")

    p2 = plot(
        title="Arc length minus straight-line distance",
        xlabel="straight-line x [m]",
        ylabel="x_arc - x_straight [m]",
        legend=false,
    )
    p3 = plot(
        title="Relative coordinate difference",
        xlabel="straight-line x [m]",
        ylabel="x_arc / x_straight - 1",
        legend=false,
    )

    for (s, a) in zip(straight, arc)
        n = min(length(s.x), length(a.x))
        n >= 2 || continue
        sx = s.x[1:n]
        ax = a.x[1:n]
        delta = ax .- sx
        rel = fill(NaN, n)
        mask = sx .> 0.0
        rel[mask] = ax[mask] ./ sx[mask] .- 1.0
        push!(endpoint_ratio, ax[end] / sx[end])
        push!(endpoint_delta, delta[end])
        push!(ix_axis, s.ix - 1)
        plot!(p2, sx, delta; color=:gray, alpha=0.45, lw=1, label="")
        plot!(p3, sx[mask], rel[mask]; color=:gray, alpha=0.45, lw=1, label="")
    end

    p4 = plot(
        ix_axis,
        endpoint_ratio .- 1.0;
        seriestype=:bar,
        title="Endpoint coordinate change",
        xlabel="UEDGE ix",
        ylabel="x_arc / x_straight - 1",
        legend=false,
    )

    fig = plot(
        p1, p2, p3, p4;
        layout=(2, 2),
        size=(1700, 1150),
        left_margin=9 * Plots.mm,
        right_margin=14 * Plots.mm,
        top_margin=7 * Plots.mm,
        bottom_margin=9 * Plots.mm,
    )
    savefig(fig, outfile)
    return outfile
end

function _face_extrema(field::Array{Float64,3}, reducer)::Matrix{Float64}
    out = fill(NaN, size(field, 2), size(field, 3))
    for ix in axes(field, 3), iy in axes(field, 2)
        vals = Float64[]
        for face in axes(field, 1)
            value = field[face, iy, ix]
            isfinite(value) && value > 0.0 && push!(vals, value)
        end
        !isempty(vals) && (out[iy, ix] = reducer(vals))
    end
    return out
end

function _write_approx_geometry_summary(path::AbstractString, state::UEDGEState, geom::UEDGEApproxGeometry)
    volume_mask = isfinite.(geom.toroidal_volume) .&
                  isfinite.(state.vol) .&
                  (geom.toroidal_volume .> 0.0) .&
                  (state.vol .> 0.0)
    volume_ratio = geom.toroidal_volume[volume_mask] ./ state.vol[volume_mask]
    rz_vals = geom.rz_area[isfinite.(geom.rz_area) .& (geom.rz_area .> 0.0)]
    face_vals = geom.face_length[isfinite.(geom.face_length) .& (geom.face_length .> 0.0)]

    open(path, "w") do io
        println(io, "Approximate UEDGE geometry diagnostics")
        println(io, "finite volume-comparison cells = ", count(volume_mask))
        if !isempty(volume_ratio)
            println(io, "approx_toroidal_volume / exported_vol min = ", minimum(volume_ratio))
            println(io, "approx_toroidal_volume / exported_vol median = ", median(volume_ratio))
            println(io, "approx_toroidal_volume / exported_vol max = ", maximum(volume_ratio))
        end
        if !isempty(rz_vals)
            println(io, "R-Z cell area min [m^2] = ", minimum(rz_vals))
            println(io, "R-Z cell area median [m^2] = ", median(rz_vals))
            println(io, "R-Z cell area max [m^2] = ", maximum(rz_vals))
        end
        if !isempty(face_vals)
            println(io, "face length min [m] = ", minimum(face_vals))
            println(io, "face length median [m] = ", median(face_vals))
            println(io, "face length max [m] = ", maximum(face_vals))
        end
    end
    return path
end

function save_uedge_approx_geometry_diagnostic(
    state::UEDGEState;
    outfile::AbstractString,
    summary_outfile::Union{Nothing,AbstractString}=nothing,
)
    geom = approximate_uedge_geometry(state)
    R = state.rm[1, :, :]
    Z = state.zm[1, :, :]
    sep = state.iysptrx + 1

    volume_ratio = fill(NaN, size(state.te))
    volume_mask = isfinite.(geom.toroidal_volume) .&
                  isfinite.(state.vol) .&
                  (geom.toroidal_volume .> 0.0) .&
                  (state.vol .> 0.0)
    volume_ratio[volume_mask] = geom.toroidal_volume[volume_mask] ./ state.vol[volume_mask]
    min_face_length = _face_extrema(geom.face_length, minimum)
    max_face_length = _face_extrema(geom.face_length, maximum)

    p1 = _cell_field_plot(
        state,
        geom.rz_area;
        title="Approximate R-Z cell area",
        colorbar_title="log10 area [m^2]",
    )
    p2 = _cell_field_plot(
        state,
        volume_ratio;
        title="Approx/exported toroidal volume",
        colorbar_title="log10 volume ratio",
        clims=(-0.1, 0.1),
    )
    p3 = _cell_field_plot(
        state,
        min_face_length;
        title="Minimum face length",
        colorbar_title="log10 length [m]",
    )
    p4 = _cell_field_plot(
        state,
        max_face_length;
        title="Maximum face length",
        colorbar_title="log10 length [m]",
    )

    for p in (p1, p2, p3, p4)
        plot!(p, R[sep, :], Z[sep, :]; color=:cyan, lw=2, label="separatrix")
    end

    fig = plot(
        p1, p2, p3, p4;
        layout=(2, 2),
        size=(1700, 1150),
        left_margin=9 * Plots.mm,
        right_margin=14 * Plots.mm,
        top_margin=7 * Plots.mm,
        bottom_margin=9 * Plots.mm,
    )
    savefig(fig, outfile)

    summary_outfile !== nothing && _write_approx_geometry_summary(summary_outfile, state, geom)
    return outfile
end

if abspath(PROGRAM_FILE) == @__FILE__
    state_path = get(ARGS, 1, joinpath(@__DIR__, "uedge_state.h5"))
    outfile = get(ARGS, 2, joinpath(@__DIR__, "uedge_kn1d_filled_grid.png"))
    nchords = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 16
    config_path = get(ARGS, 4, joinpath(@__DIR__, "..", "..", "config.json"))
    plot_kind = get(ARGS, 5, "scatter")
    line_color_by = Symbol(get(ARGS, 6, "angle"))
    reference_angle_deg = length(ARGS) >= 7 ? parse(Float64, ARGS[7]) : 0.0
    max_plotted_chords = length(ARGS) >= 8 ? parse(Int, ARGS[8]) : nothing
    incident_boundary = length(ARGS) >= 9 ? Symbol(ARGS[9]) : :flux

    if plot_kind in ("calibrated_diagnostic", "source_calibrated_diagnostic")
        run = run_source_calibrated_uedge_kn1d_lite_chords(
            state_path;
            nchords=nchords,
            config_path=config_path,
            incident_boundary=incident_boundary,
        )
        summary_outfile = replace(outfile, r"\.[^.]*$" => "_summary.txt")
        println("incident_n0_scale = ", run.incident_n0_scale)
        saved = save_uedge_kn1d_diagnostic(
            run.calibrated;
            outfile=outfile,
            summary_outfile=summary_outfile,
            use_filled_grid=true,
        )
        println(saved)
        exit()
    end

    if plot_kind in ("geometry", "geometry_diagnostic")
        saved = save_uedge_kn1d_geometry_diagnostic(
            load_uedge_state(state_path);
            outfile=outfile,
            nchords=nchords,
        )
        println(saved)
        exit()
    elseif plot_kind in ("approx_geometry", "geometry_metrics")
        summary_outfile = replace(outfile, r"\.[^.]*$" => "_summary.txt")
        saved = save_uedge_approx_geometry_diagnostic(
            load_uedge_state(state_path);
            outfile=outfile,
            summary_outfile=summary_outfile,
        )
        println(saved)
        exit()
    end

    out = run_uedge_kn1d_lite_chords(
        state_path;
        nchords=nchords,
        config_path=config_path,
        incident_boundary=incident_boundary,
    )
    saved = if plot_kind == "contour"
        save_uedge_kn1d_contours(out; outfile=outfile, use_filled_grid=true)
    elseif plot_kind == "cross_section"
        save_uedge_kn1d_cross_section(
            out;
            outfile=outfile,
            use_filled_grid=true,
            line_color_by=line_color_by,
            reference_angle_deg=reference_angle_deg,
            max_line_legend_entries=6,
            line_colorbar=true,
            max_plotted_chords=max_plotted_chords,
        )
    elseif plot_kind in ("sources", "source_comparison")
        save_uedge_kn1d_source_comparison(
            out;
            outfile=outfile,
            use_filled_grid=true,
            line_color_by=line_color_by,
            reference_angle_deg=reference_angle_deg,
            line_colorbar=true,
            max_plotted_chords=max_plotted_chords,
        )
    elseif plot_kind in ("worst_chords", "chord_differences")
        field = Symbol(get(ARGS, 6, "source"))
        n_worst = length(ARGS) >= 7 ? parse(Int, ARGS[7]) : 8
        summary_outfile = replace(outfile, r"\.[^.]*$" => "_summary.txt")
        save_uedge_kn1d_worst_chords(
            out;
            outfile=outfile,
            field=field,
            n_chords=n_worst,
            summary_outfile=summary_outfile,
        )
    elseif plot_kind in ("source_factors", "source_factor_diagnostic")
        n_worst = length(ARGS) >= 10 ? parse(Int, ARGS[10]) : 4
        summary_outfile = replace(outfile, r"\.[^.]*$" => "_summary.txt")
        save_uedge_kn1d_source_factor_diagnostic(
            out;
            outfile=outfile,
            n_chords=n_worst,
            summary_outfile=summary_outfile,
        )
    elseif plot_kind in ("diagnostic", "source_diagnostic")
        summary_outfile = replace(outfile, r"\.[^.]*$" => "_summary.txt")
        save_uedge_kn1d_diagnostic(
            out;
            outfile=outfile,
            summary_outfile=summary_outfile,
            use_filled_grid=true,
        )
    elseif plot_kind in ("poloidal_correction", "fv_poloidal")
        D_pol = length(ARGS) >= 10 ? parse(Float64, ARGS[10]) : 1.0
        save_uedge_kn1d_poloidal_correction(
            out;
            outfile=outfile,
            D_pol=D_pol,
            use_filled_grid=true,
        )
    else
        save_uedge_kn1d_plot(out; outfile=outfile, use_filled_grid=true)
    end
    println(saved)
end

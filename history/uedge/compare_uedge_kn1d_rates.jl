using KN1DJl
using Plots

function _parse_fortran_float_token(token::AbstractString)::Float64
    fixed = replace(strip(token), "D" => "E")
    if !occursin('E', fixed) && !occursin('e', fixed)
        m = match(r"^([+-]?\d+(?:\.\d*)?|\.\d+)([+-]\d+)$", fixed)
        m !== nothing && (fixed = m.captures[1] * "E" * m.captures[2])
    end
    return parse(Float64, fixed)
end

function read_ehr2_ionization_table(path::AbstractString)
    values = Float64[]
    in_ionization = false
    token_re = r"[+-]?\d+(?:\.\d*)?(?:[EeDd][+-]?\d+|[+-]\d+)?|[+-]?\.\d+(?:[EeDd][+-]?\d+|[+-]\d+)?"

    for line in readlines(path)
        if occursin("Ionization Rate", line)
            in_ionization = true
            continue
        elseif occursin("Recombination Rate", line)
            break
        end
        in_ionization || continue
        occursin("jn =", line) && continue
        isempty(strip(line)) && continue

        append!(values, [_parse_fortran_float_token(m.match) for m in eachmatch(token_re, line)])
    end

    length(values) == 15 * 60 ||
        throw(ArgumentError("Expected 900 ionization entries in ehr2.dat, found $(length(values))"))
    table_cm3_s = reshape(values, 60, 15)'
    ne_cm3 = [10.0^(10.0 + 0.5 * (jn - 1)) for jn in 1:15]
    Te_eV = [10.0^(-1.2 + (jt - 1) / 10.0) for jt in 1:60]
    return Te_eV, ne_cm3, table_cm3_s
end

function _positive_table_for_logs(table::AbstractMatrix{<:Real})
    cleaned = Float64.(table)
    cleaned[.!isfinite.(cleaned) .| (cleaned .<= 0.0)] .= 1.0e-99
    return cleaned
end

function save_uedge_kn1d_rate_comparison(;
    ehr2_path::AbstractString=joinpath(@__DIR__, "ehr2.dat"),
    outfile::AbstractString=joinpath(@__DIR__, "ehr2_kn1d_rate_comparison.png"),
)
    Te_eV, ne_cm3, ehr2_cm3_s_raw = read_ehr2_ionization_table(ehr2_path)
    ehr2_cm3_s = _positive_table_for_logs(ehr2_cm3_s_raw)
    ne_m3 = ne_cm3 .* 1.0e6

    collrad_m3_s = [
        KN1DJl.collrad_sigmav_ion_h0(ne, Te)
        for ne in ne_m3, Te in Te_eV
    ]
    janev_m3_s = [KN1DJl.sigmav_ion_h0(Te) for _ in ne_m3, Te in Te_eV]
    adas_m3_s = [
        KN1DJl.scd_adas(ne, Te)
        for ne in ne_m3, Te in Te_eV
    ]

    # ehr2.dat is labeled cm^3/s; KN1D's source calculation uses SI m^3/s.
    ehr2_m3_s = ehr2_cm3_s .* 1.0e-6

    logTe = log10.(Te_eV)
    logne = log10.(ne_m3)
    jn_ref = argmin(abs.(ne_m3 .- 1.0e19))

    p1 = plot(
        Te_eV,
        ehr2_m3_s[jn_ref, :];
        xscale=:log10,
        yscale=:log10,
        lw=2,
        label="UEDGE ehr2",
        xlabel="Te [eV]",
        ylabel="<sigma v> [m^3/s]",
        title="Ionization rate at ne=$(round(ne_m3[jn_ref]; sigdigits=2)) m^-3",
        legend=:bottomright,
    )
    plot!(p1, Te_eV, collrad_m3_s[jn_ref, :]; lw=2, ls=:dash, label="KN1D collrad")
    plot!(p1, Te_eV, janev_m3_s[jn_ref, :]; lw=2, label="KN1D Janev")
    plot!(p1, Te_eV, adas_m3_s[jn_ref, :]; lw=2, label="KN1D ADAS")

    p2 = heatmap(
        logTe,
        logne,
        log10.(ehr2_m3_s);
        xlabel="log10 Te [eV]",
        ylabel="log10 ne [m^-3]",
        title="UEDGE ehr2 table",
        colorbar_title="log10 m^3/s",
    )

    p3 = heatmap(
        logTe,
        logne,
        log10.(collrad_m3_s ./ ehr2_m3_s);
        xlabel="log10 Te [eV]",
        ylabel="log10 ne [m^-3]",
        title="KN1D collrad / UEDGE ehr2",
        colorbar_title="log10 ratio",
        clims=(-1.0e-12, 1.0e-12),
    )

    p4 = heatmap(
        logTe,
        logne,
        log10.(janev_m3_s ./ ehr2_m3_s);
        xlabel="log10 Te [eV]",
        ylabel="log10 ne [m^-3]",
        title="KN1D Janev / UEDGE ehr2",
        colorbar_title="log10 ratio",
        clims=(-4.0, 4.0),
    )

    fig = plot(
        p1,
        p2,
        p3,
        p4;
        layout=(2, 2),
        size=(1650, 1150),
        left_margin=9 * Plots.mm,
        right_margin=14 * Plots.mm,
        top_margin=7 * Plots.mm,
        bottom_margin=9 * Plots.mm,
    )
    savefig(fig, outfile)

    positive = isfinite.(ehr2_cm3_s_raw) .& (ehr2_cm3_s_raw .> 0.0)
    rel_collrad = abs.(collrad_m3_s[positive] .- ehr2_m3_s[positive]) ./ ehr2_m3_s[positive]
    rel_ported = abs.(KN1DJl.SIGMAV_H0[positive] .- ehr2_cm3_s[positive]) ./ ehr2_cm3_s[positive]
    relevant = positive .& (ehr2_cm3_s_raw .> 1.0e-40)
    rel_collrad_relevant = abs.(collrad_m3_s[relevant] .- ehr2_m3_s[relevant]) ./ ehr2_m3_s[relevant]
    rel_ported_relevant = abs.(KN1DJl.SIGMAV_H0[relevant] .- ehr2_cm3_s[relevant]) ./ ehr2_cm3_s[relevant]

    println(outfile)
    println("ehr2 non-positive entries sanitized for log plots: ", count(.!positive))
    println("max rel diff KN1D.SIGMAV_H0 vs positive ehr2 entries: ", maximum(rel_ported))
    println("max rel diff collrad_sigmav_ion_h0 grid eval vs ehr2 converted to m^3/s: ", maximum(rel_collrad))
    println("max rel diff KN1D.SIGMAV_H0 for ehr2 > 1e-40 cm^3/s: ", maximum(rel_ported_relevant))
    println("max rel diff collrad grid eval for ehr2 > 1e-40 cm^3/s: ", maximum(rel_collrad_relevant))
    println("NOTE: collrad_sigmav_ion_h0 returns SI m^3/s; ehr2.dat is converted from cm^3/s by 1e-6 here.")
    return outfile
end

if abspath(PROGRAM_FILE) == @__FILE__
    ehr2_path = get(ARGS, 1, joinpath(@__DIR__, "ehr2.dat"))
    outfile = get(ARGS, 2, joinpath(@__DIR__, "ehr2_kn1d_rate_comparison.png"))
    save_uedge_kn1d_rate_comparison(; ehr2_path=ehr2_path, outfile=outfile)
end

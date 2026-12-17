# UEDGE outboard-midplane electron and neutral-atom temperature and density
# profiles (electrons solid, atoms dashed).
#
#   julia --project=. test/UEDGE/plot_uedge_profiles.jl [outdir] [state ...]
#
# Defaults: outdir = test/UEDGE/results, states = uedge_state uedge_state_3.
# The outboard midplane is the core poloidal cell whose centre has the largest
# R on the separatrix row. Guard cells are dropped. x = R - R_sep, where R_sep
# is the mean R of the separatrix row's north-face corners in that column.

using Plots
include(joinpath(@__DIR__, "uedge_state.jl"))

const PROFILE_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]   # Okabe-Ito

_state_label(name) = name == "uedge_state" ? "state 1" : replace(name, "uedge_state_" => "state ")

function omp_profile(st::UEDGEState)
    isep = separatrix_row(st)
    ixs = core_poloidal_indices(st) .+ 1
    ix = ixs[argmax(st.rm[1, isep, ixs])]
    rows = 2:(size(st.te, 1) - 1)
    rsep = (st.rm[4, isep, ix] + st.rm[5, isep, ix]) / 2
    return (; ix, dr=100 .* (st.rm[1, rows, ix] .- rsep), te=st.te[rows, ix], ne=st.ne[rows, ix],
            ta=st.ta[rows, ix], na=st.na[rows, ix])
end

function main(args)
    outdir = length(args) >= 1 ? args[1] : joinpath(@__DIR__, "results")
    names = length(args) >= 2 ? args[2:end] : ["uedge_state", "uedge_state_3"]
    mkpath(outdir)
    pte = plot(; xlabel="R − R_sep at outboard midplane (cm)", ylabel="T (eV)", ylims=(0, Inf),
               title="Temperature: electrons Tₑ, atoms T_a", legend=:topright, framestyle=:box)
    pne = plot(; xlabel="R − R_sep at outboard midplane (cm)", ylabel="n (m⁻³)", yscale=:log10, yticks=10.0 .^ (14:21), minorgrid=true,
               title="Density: electrons nₑ, atoms n_a", legend=:bottomleft, framestyle=:box)
    for (k, name) in enumerate(names)
        st = load_uedge_state(joinpath(@__DIR__, "$name.h5"))
        p = omp_profile(st)
        c = PROFILE_COLORS[k]
        plot!(pte, p.dr, p.te; color=c, lw=2, marker=:circle, ms=2.5, markerstrokewidth=0, label=_state_label(name))
        plot!(pne, p.dr, p.ne; color=c, lw=2, marker=:circle, ms=2.5, markerstrokewidth=0, label=_state_label(name))
        plot!(pte, p.dr, p.ta; color=c, lw=2, ls=:dash, label="")
        plot!(pne, p.dr, p.na; color=c, lw=2, ls=:dash, label="")
        @info "$name: omp column ix=$(p.ix)  Te_sep≈$(round(p.te[findfirst(>(0), p.dr)], digits=1)) eV"
    end
    for p in (pte, pne)
        vline!(p, [0]; color=:gray, ls=:dot, label="LCFS")
        plot!(p, [NaN], [NaN]; color=:black, lw=2, label="electrons")
        plot!(p, [NaN], [NaN]; color=:black, lw=2, ls=:dash, label="atoms")
    end
    fig = plot(pte, pne; layout=(1, 2), size=(1200, 480), left_margin=6Plots.mm, bottom_margin=6Plots.mm,
               plot_title="UEDGE outboard-midplane profiles", plot_titlefontsize=12)
    path = joinpath(outdir, "uedge_omp_electron_atom_" * join(replace.(_state_label.(names), "state " => "s"), "_") * ".png")
    savefig(fig, path)
    println(path)
end

main(ARGS)

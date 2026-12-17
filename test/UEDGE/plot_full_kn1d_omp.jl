# Plot the full-KN1D vs KN1D_lite vs UEDGE comparison written by full_kn1d_omp.jl.
#
#   julia --project=. test/UEDGE/plot_full_kn1d_omp.jl [dir] [state ...]

using Plots, DelimitedFiles

_label(n) = n == "uedge_state" ? "state 1" : replace(n, "uedge_state_" => "state ")
const STYLE = Dict("UEDGE" => ("#000000", :solid), "KN1D_lite hybrid" => ("#0072B2", :solid),
                   "full KN1D (xlim 2/3)" => ("#E69F00", :solid), "full KN1D (xlim 1/2)" => ("#E69F00", :dot))

function main(args)
    dir = length(args) >= 1 ? args[1] : joinpath(@__DIR__, "results", "full_kn1d")
    names = length(args) >= 2 ? args[2:end] : ["uedge_state", "uedge_state_3"]
    panels = Plots.Plot[]
    for name in names
        d, _ = readdlm(joinpath(dir, "$(name)_full_kn1d_profiles.csv"), ','; header=true)
        model, species = string.(d[:, 1]), string.(d[:, 2])
        depth, n, S = 100 .* Float64.(d[:, 3]), Float64.(d[:, 4]), Float64.(d[:, 5])
        pn = plot(; yscale=:log10, ylabel="density (m⁻³)", title="$(_label(name)): atoms (H₂ dashed)",
                  legend=:bottomleft, framestyle=:box, xlims=(-3.6, 10), xlabel="depth inside LCFS (cm)")
        pS = plot(; yscale=:log10, ylabel="S_ion (m⁻³ s⁻¹)", title="$(_label(name)): ionization source",
                  legend=false, framestyle=:box, xlims=(-3.6, 10), xlabel="depth inside LCFS (cm)")
        for m in ["UEDGE", "KN1D_lite hybrid", "full KN1D (xlim 2/3)", "full KN1D (xlim 1/2)"]
            c, ls = STYLE[m]
            s = (model .== m) .& (species .== "H")
            ok = s .& (n .> 0)
            plot!(pn, depth[ok], n[ok]; color=c, ls=ls, lw=2, label=m)
            ok = s .& (S .> 0)
            plot!(pS, depth[ok], S[ok]; color=c, ls=ls, lw=2)
        end
        s = (model .== "full KN1D (xlim 2/3)") .& (species .== "H2") .& (n .> 0)
        plot!(pn, depth[s], n[s]; color="#E69F00", ls=:dash, lw=1.5, label="full KN1D H₂")
        for p in (pn, pS); vline!(p, [0]; color=:gray, ls=:dot, label=""); end
        push!(panels, pn, pS)
    end
    fig = plot(panels...; layout=(length(names), 2), size=(1250, 430 * length(names)), left_margin=6Plots.mm,
               bottom_margin=4Plots.mm, plot_title="Outboard midplane: UEDGE vs KN1D_lite hybrid vs full KN1D (Γ_LCFS matched to UEDGE)",
               plot_titlefontsize=11)
    out = joinpath(dir, "full_kn1d_omp.png")
    savefig(fig, out); println(out)
end

main(ARGS)

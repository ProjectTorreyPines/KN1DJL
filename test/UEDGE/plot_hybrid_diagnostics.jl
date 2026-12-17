# Two diagnostic figures for the UEDGE -> KN1D hybrid:
#
#   peak_mechanism.png      Outboard-midplane chord of each state: KN1D vs UEDGE
#                           atom density and ionization against depth from the
#                           LCFS, and the KN1D/UEDGE ratios of atom density and of
#                           ionization rate per atom. The rates agree (ratio ~1);
#                           the atom density does not, which is what makes the
#                           ionization peak inside the LCFS.
#   uncertainty_budget.png  Change in core fueling for every spot check
#                           (numerics, reflection fraction, wall launch,
#                           poloidal-source temperature) on each representative
#                           chord, read from a batch's batch_checks.csv.
#
#   julia --project=. test/UEDGE/plot_hybrid_diagnostics.jl [results_dir] [state ...]
#
# Defaults: results_dir = test/UEDGE/results, states = uedge_state uedge_state_3.

include("plot_uedge_kn1d_hybrid.jl")

const DIAG_CHECK_LABELS = [
    "mesh" => "mesh ÷3",
    "truncate" => "truncate ÷10",
    "refl_low" => "reflection 0.25",
    "refl_high" => "reflection 0.55",
    "launch_uedge_ta" => "launch at UEDGE ta",
    "launch_franck_condon" => "launch 3 eV only",
    "launch_ti" => "launch at T_i",
    "pol_source_ti" => "pol. source at T_i",
]
const DIAG_CHORD_COLORS = ["#0072B2", "#E69F00", "#009E73"]   # Okabe-Ito, fixed order
const DIAG_CHORD_SHAPES = [:circle, :diamond, :utriangle]

_state_label(name) = name == "uedge_state" ? "state 1" : replace(name, "uedge_state_" => "state ")

function _omp_ix(st::UEDGEState)::Int
    isep = separatrix_row(st)
    core = core_poloidal_indices(st)
    return core[argmax([st.rm[1, isep, ix + 1] for ix in core])]
end

function save_peak_mechanism(states::Vector{String}, path::AbstractString)
    cols = Plots.Plot[]
    for name in states
        st = load_uedge_state(joinpath(@__DIR__, name * ".h5"))
        ix = _omp_ix(st)
        run = run_hybrid_chord(st, ix)
        ch, r = run.chord, run.result
        xl = ch.x_lcfs
        dK = 100 .* (r.xH .- xl)
        dU = 100 .* (ch.x_ued .- xl)
        win = (-2.0, 100 * (ch.x_uedge_end - xl))
        inK = (dK .>= win[1]) .& (dK .<= win[2])
        inU = (dU .>= win[1]) .& (dU .<= win[2])
        # ratios at UEDGE cell centres inside the window
        nHK = interp_1d(r.xH, r.nH, ch.x_ued)
        rateK = interp_1d(r.xH, r.Sion ./ max.(r.nH, 1.0), ch.x_ued)   # ionizations per atom per second
        rateU = ch.siz_ued ./ max.(ch.na_ued, 1.0)
        title = "$(_state_label(name)), outboard midplane (ix $ix)"

        p1 = plot(dK[inK], r.nH[inK]; lw=2, color=HYBRID_KN1D_COLOR, label="KN1D n_H", yscale=:log10,
                  title=title, ylabel="atom density (m⁻³)", legend=:bottomleft)
        plot!(p1, dU[inU], ch.na_ued[inU]; lw=2, color=HYBRID_UEDGE_COLOR, marker=:circle, ms=3,
              markerstrokewidth=0, label="UEDGE n_a")
        p2 = plot(dK[inK], r.Sion[inK]; lw=2, color=HYBRID_KN1D_COLOR, label="KN1D", yscale=:log10,
                  ylabel="ionization (m⁻³ s⁻¹)", legend=:bottomleft)
        plot!(p2, dU[inU], ch.siz_ued[inU]; lw=2, color=HYBRID_UEDGE_COLOR, marker=:circle, ms=3,
              markerstrokewidth=0, label="UEDGE")
        p3 = plot(dU[inU], (nHK ./ ch.na_ued)[inU]; lw=2, color="#009E73", marker=:circle, ms=3,
                  markerstrokewidth=0, label="atom density", ylabel="KN1D / UEDGE",
                  xlabel="depth inside LCFS (cm)", legend=:topleft)
        plot!(p3, dU[inU], (rateK ./ rateU)[inU]; lw=2, color="#CC79A7", marker=:diamond, ms=3,
              markerstrokewidth=0, label="ionization rate per atom")
        hline!(p3, [1.0]; color=:gray50, lw=1, ls=:dot, label="")
        for p in (p1, p2, p3)
            vline!(p, [0.0]; color=:gray30, ls=:dash, lw=1, label=p === p1 ? "LCFS" : "")
            xlims!(p, win)
        end
        push!(cols, plot(p1, p2, p3; layout=(3, 1), link=:x))
    end
    fig = plot(cols...; layout=(1, length(cols)), size=(560 * length(cols), 900),
               left_margin=6Plots.mm, bottom_margin=4Plots.mm, titlefontsize=11,
               guidefontsize=10, legendfontsize=8, plot_title="Why KN1D's ionization peaks inside the LCFS",
               plot_titlefontsize=13)
    savefig(fig, path)
    return path
end

function _read_csv(path::AbstractString)
    lines = readlines(path)
    hdr = split(lines[1], ",")
    return [Dict(zip(hdr, split(l, ","))) for l in lines[2:end] if !isempty(l)]
end

function save_uncertainty_budget(states::Vector{String}, results_dir::AbstractString, path::AbstractString)
    rows = _read_csv(joinpath(results_dir, "batch_checks.csv"))
    labels = [l for (_, l) in DIAG_CHECK_LABELS]
    ypos = Dict(k => length(DIAG_CHECK_LABELS) + 1 - i for (i, (k, _)) in enumerate(DIAG_CHECK_LABELS))
    st0 = load_uedge_state(joinpath(@__DIR__, states[1] * ".h5"))
    omp = _omp_ix(st0)
    chord_name(ix) = ix == omp ? "outboard midplane" : ix == st0.ixpt2 ? "next to X-point" : "top"
    panels = Plots.Plot[]
    for (k, name) in enumerate(states)
        rs = filter(r -> r["discharge"] == name, rows)
        p = plot(; title=_state_label(name), xlabel="change in core fueling (%)",
                 yticks=(length(labels):-1:1, labels), ylims=(0.4, length(labels) + 0.6),
                 legend=false, grid=:x, gridalpha=0.25)
        vspan!(p, [-5, 5]; color=:gray90, alpha=0.6, label="±5% numerics tolerance")
        vline!(p, [0.0]; color=:gray40, lw=1, label="")
        ixs = sort(unique(parse(Int, r["ix"]) for r in rs))
        for (j, ix) in enumerate(ixs)
            sel = filter(r -> parse(Int, r["ix"]) == ix, rs)
            xs = [100 * parse(Float64, r["d_core_fueling"]) for r in sel]
            ys = [ypos[r["check"]] + 0.18 * (j - 2) for r in sel]
            scatter!(p, xs, ys; color=DIAG_CHORD_COLORS[j], marker=DIAG_CHORD_SHAPES[j], ms=6,
                     markerstrokecolor=:white, markerstrokewidth=1, label="ix $ix ($(chord_name(ix)))")
        end
        push!(panels, p)
    end
    # shared x range covering every point, and the legend below the panels
    allx = [100 * parse(Float64, r["d_core_fueling"]) for r in rows if r["discharge"] in states]
    xl = (min(-7.0, minimum(allx) - 2), max(7.0, maximum(allx) + 2))
    foreach(p -> xlims!(p, xl), panels)
    plot!(panels[end]; legend=:outerright)
    fig = plot(panels...; layout=(1, length(panels)), size=(600 * length(panels) + 120, 500),
               left_margin=6Plots.mm, bottom_margin=5Plots.mm, top_margin=6Plots.mm, legendfontsize=8, titlefontsize=11,
               plot_title="Sensitivity of core fueling (default: mixed wall launch, R = 0.4)",
               plot_titlefontsize=13)
    savefig(fig, path)
    return path
end

if abspath(PROGRAM_FILE) == @__FILE__
    results_dir = length(ARGS) >= 1 ? ARGS[1] : joinpath(@__DIR__, "results")
    states = length(ARGS) >= 2 ? String.(ARGS[2:end]) : ["uedge_state", "uedge_state_3"]
    println("wrote ", save_uncertainty_budget(states, results_dir, joinpath(results_dir, "uncertainty_budget.png")))
    println("wrote ", save_peak_mechanism(states, joinpath(results_dir, "peak_mechanism.png")))
end

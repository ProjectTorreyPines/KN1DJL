# Run the UEDGE -> KN1D hybrid on every core chord of a UEDGE state and write
# per-chord metrics, spot checks (numerical convergence and boundary-condition
# sensitivity on representative chords), a summary and the standard figures.
#
#   julia --project=. test/UEDGE/run_uedge_kn1d_hybrid.jl uedge_state_3.h5 [outdir] [--lite] [--workers N]
#
# The default solver is full KN1D (molecules + atoms, GaugeH2 calibrated to
# UEDGE's net atom flux at the limiter); --lite uses the KN1D_lite wall launch.
# --workers N runs chords and checks on N Distributed worker processes.
#
# A bare file name is looked up next to this script. Output goes to
# test/UEDGE/results/<state name>/ unless `outdir` is given. For many
# discharges at once, use run_uedge_kn1d_batch.jl.

using Printf
using Distributed

include("plot_uedge_kn1d_hybrid.jl")

const HYBRID_NUMERICS_TOL = 0.05   # flag a discharge whose numerics checks move results by more than this

"""
    run_hybrid_state(path, outdir; solver=:full, mapper=map, figures=true, verbose=true) -> (out, checks, row)

Run the hybrid on every core chord of the UEDGE state at `path`, run the spot
checks on `representative_chords`, and write `<name>_chords.csv`,
`<name>_checks.csv`, `<name>_summary.txt` and (if `figures`) the standard
figures to `outdir`. `mapper` (e.g. `Distributed.pmap`) runs the chords and
the checks. `row` is a one-line summary of the discharge for a
cross-discharge table: medians over trusted chords, plus the check results.
"""
function run_hybrid_state(path::AbstractString, outdir::AbstractString; solver::Symbol=:full, mapper=map,
                          figures::Bool=true, verbose::Bool=true)
    name = splitext(basename(path))[1]
    mkpath(outdir)
    full = solver == :full

    t = @elapsed out = run_uedge_kn1d_hybrid(path; solver=solver, mapper=mapper)
    write_hybrid_metrics_csv(joinpath(outdir, "$(name)_chords.csv"), out.metrics)
    s = summarize_hybrid_metrics(out.metrics)
    trusted = filter(m -> m.trusted, out.metrics)
    st_ = isempty(trusted) ? nothing : summarize_hybrid_metrics(trusted)

    # Spot checks on representative chords: numerical convergence and the
    # spread from the boundary conditions.
    ran = [m.ix for m in out.metrics]
    tc = @elapsed checks = reduce(vcat, [hybrid_chord_checks(out.state, ix; solver=solver, mapper=mapper)
                                         for ix in representative_chords(out.state; ixs=ran)]; init=NamedTuple[])
    write_hybrid_metrics_csv(joinpath(outdir, "$(name)_checks.csv"), checks)
    worst(c, f) = maximum((abs(getfield(r, f)) for r in checks if r.check in c); init=0.0)
    span(c, f) = (v = [getfield(r, f) for r in checks if r.check in c]; isempty(v) ? (NaN, NaN) : extrema(v))
    num = (:mesh, :truncate)
    refl = (:refl_low, :refl_high)
    lau = (:launch_uedge_ta, :launch_franck_condon, :launch_ti)
    pst = (:pol_source_ti,)
    lim = (:limiter_half,)
    lcs = (:lc_half, :lc_double)
    num_worst = maximum(worst(num, f) for f in (:d_core_fueling, :d_lcfs_flux, :d_penetration_depth))
    numerics_ok = num_worst <= HYBRID_NUMERICS_TOL

    lines = [
        full ? "UEDGE -> KN1D hybrid (full KN1D, GaugeH2 matched to UEDGE's net atom flux at the limiter): $(basename(path))" :
               "UEDGE -> KN1D hybrid (KN1D_lite wall launch): $(basename(path))",
        @sprintf("chords run %d, skipped %s (outward source flux), all converged %s, %.0f s",
                 length(out.runs), string(out.skipped), all(m.converged for m in out.metrics), t),
        @sprintf("trusted chords %d/%d (poloidal source share <= %.2f, geometric share <= %.2f); untrusted ix %s",
                 length(trusted), length(out.metrics), HYBRID_MAX_POL_SOURCE_SHARE, HYBRID_MAX_GEOM_SHARE,
                 string([m.ix for m in out.metrics if !m.trusted])),
        "medians over all chords:",
        @sprintf("  LCFS net atom flux  KN1D/UEDGE  %.2f", s.lcfs_flux_ratio),
        @sprintf("  LCFS atom density   KN1D/UEDGE  %.2f", s.nH_lcfs_ratio),
        @sprintf("  ionization inside LCFS (UEDGE region) KN1D/UEDGE  %.2f", s.core_ion_ratio),
        @sprintf("  log10 RMS error: n_H SOL %.3f, n_H core %.3f, S_ion core %.3f", s.err_nH_sol, s.err_nH_core, s.err_Sion_core),
        full ? @sprintf("  source atoms (net flux at limiter): ionized limiter->LCFS %.2f, inside LCFS %.2f, deeper %.2f",
                        s.frac_ion_sol, s.frac_ion_core, s.frac_ion_deep) :
               @sprintf("  launched atoms: back to wall %.2f, ionized SOL %.2f, inside LCFS %.2f, deeper %.2f",
                        s.frac_back_to_wall, s.frac_ion_sol, s.frac_ion_core, s.frac_ion_deep),
        @sprintf("  core fueling (m^-2 s^-1): KN1D %.3g (whole chord), UEDGE %.3g", s.core_fueling, s.core_fueling_uedge),
        @sprintf("  ionization penetration depth: KN1D %.2f cm, UEDGE %.2f cm", 100s.penetration_depth_m, 100s.penetration_depth_uedge_m),
        @sprintf("  ionization peak / LCFS value: KN1D %.2f, UEDGE %.2f", s.sion_peak_ratio, s.sion_peak_ratio_uedge),
        @sprintf("  poloidal source share %.2f, geometric share %.3f, core area ratio A(LCFS)/A(inner) %.3f",
                 s.pol_source_share, s.geom_share, s.core_area_ratio),
        full ? @sprintf("  full KN1D: limiter at %.2f of separatrix->wall, LC = %.1f m in the shadow, GaugeH2 median %.3g mTorr, n_H2/n_H at LCFS %.4f",
                        HYBRID_LIMITER_FRACTION, hybrid_connection_length(), s.GaugeH2, s.nH2_lcfs_ratio) :
               @sprintf("  wall launch: mixed, reflection %.2f at %.2f T_i + Franck-Condon %.1f eV (mean T %.1f eV)",
                        HYBRID_REFLECTION_FRACTION, HYBRID_REFLECTED_ENERGY_FRACTION, HYBRID_FRANCK_CONDON_EV, s.launch_T_eV),
    ]
    if st_ !== nothing
        push!(lines, @sprintf("medians over trusted chords: core fueling KN1D/UEDGE %.2f, depth KN1D %.2f / UEDGE %.2f cm, peak ratio KN1D %.2f / UEDGE %.2f",
                              st_.core_ion_ratio, 100st_.penetration_depth_m, 100st_.penetration_depth_uedge_m,
                              st_.sion_peak_ratio, st_.sion_peak_ratio_uedge))
    end
    append!(lines, [
        @sprintf("spot checks on ix %s (%.0f s):", string(unique(r.ix for r in checks)), tc),
        @sprintf("  numerics (mesh /3, truncate /10): worst change %.1f%%%s", 100num_worst,
                 numerics_ok ? "" : "  ** NOT CONVERGED: refine before using this discharge **"),
        @sprintf("  ionization peak/LCFS ratio under mesh refinement: worst change %.0f%% (node-sampled; use a finer grid_fctr when quoting peak height)",
                 100worst((:mesh,), :d_sion_peak_ratio)),
    ])
    if full
        append!(lines, [
        @sprintf("  limiter halfway instead of 2/3: core fueling %+.0f%% .. %+.0f%%, LCFS flux %+.0f%% .. %+.0f%%, depth %+.0f%% .. %+.0f%%",
                 (100 .* span(lim, :d_core_fueling))..., (100 .* span(lim, :d_lcfs_flux))...,
                 (100 .* span(lim, :d_penetration_depth))...),
        @sprintf("  shadow LC x0.5 / x2: core fueling %+.0f%% .. %+.0f%%, LCFS flux %+.0f%% .. %+.0f%%",
                 (100 .* span(lcs, :d_core_fueling))..., (100 .* span(lcs, :d_lcfs_flux))...),
        ])
    else
        append!(lines, [
        @sprintf("  reflection fraction 0.25-0.55: core fueling %+.0f%% .. %+.0f%%, LCFS flux %+.0f%% .. %+.0f%%, depth %+.0f%% .. %+.0f%%",
                 (100 .* span(refl, :d_core_fueling))..., (100 .* span(refl, :d_lcfs_flux))...,
                 (100 .* span(refl, :d_penetration_depth))...),
        @sprintf("  other launches (UEDGE ta, 3 eV, T_i): core fueling %+.0f%% .. %+.0f%%, LCFS flux %+.0f%% .. %+.0f%%",
                 (100 .* span(lau, :d_core_fueling))..., (100 .* span(lau, :d_lcfs_flux))...),
        ])
    end
    append!(lines, [
        @sprintf("  poloidal source at T_i instead of UEDGE ta: core fueling %+.0f%% .. %+.0f%%, LCFS flux %+.0f%% .. %+.0f%%",
                 (100 .* span(pst, :d_core_fueling))..., (100 .* span(pst, :d_lcfs_flux))...),
    ])
    open(joinpath(outdir, "$(name)_summary.txt"), "w") do io
        foreach(l -> println(io, l), lines)
    end
    verbose && foreach(println, lines)
    if figures
        for f in save_hybrid_figures(out, outdir; prefix=name)
            verbose && println("wrote ", f)
        end
    end

    # One row per discharge for a cross-discharge table (medians over trusted chords).
    T = st_ === nothing ? map(_ -> NaN, s) : st_
    st = out.state
    isep = separatrix_row(st)
    core = (st.ixpt1 + 2):(st.ixpt2 + 1)
    ixmp = core[argmax(st.rm[1, isep, core])]                # outboard midplane (Julia index)
    row = (
        discharge=name,
        n_chords=length(out.metrics), n_skipped=length(out.skipped), n_trusted=length(trusted),
        all_converged=all(m.converged for m in out.metrics),
        ne_sep_omp=st.ne[isep, ixmp], te_sep_omp_eV=st.te[isep, ixmp], ti_sep_omp_eV=st.ti[isep, ixmp],
        core_ion_ratio=T.core_ion_ratio, core_fueling=T.core_fueling, core_fueling_uedge=T.core_fueling_uedge,
        penetration_depth_m=T.penetration_depth_m, penetration_depth_uedge_m=T.penetration_depth_uedge_m,
        sion_peak_ratio=T.sion_peak_ratio, sion_peak_ratio_uedge=T.sion_peak_ratio_uedge,
        lcfs_flux_ratio=T.lcfs_flux_ratio, nH_lcfs_ratio=T.nH_lcfs_ratio,
        frac_ion_core=T.frac_ion_core, frac_ion_deep=T.frac_ion_deep,
        pol_source_share=T.pol_source_share, launch_T_eV=T.launch_T_eV,
        numerics_worst=num_worst, numerics_ok=numerics_ok,
        peak_mesh_worst=worst((:mesh,), :d_sion_peak_ratio),
        refl_fueling_lo=span(refl, :d_core_fueling)[1], refl_fueling_hi=span(refl, :d_core_fueling)[2],
        launch_fueling_lo=span(lau, :d_core_fueling)[1], launch_fueling_hi=span(lau, :d_core_fueling)[2],
        limiter_fueling_lo=span(lim, :d_core_fueling)[1], limiter_fueling_hi=span(lim, :d_core_fueling)[2],
        lc_fueling_lo=span(lcs, :d_core_fueling)[1], lc_fueling_hi=span(lcs, :d_core_fueling)[2],
        solver=string(solver), GaugeH2=T.GaugeH2, nH2_lcfs_ratio=T.nH2_lcfs_ratio,
        polsrc_fueling_lo=span(pst, :d_core_fueling)[1], polsrc_fueling_hi=span(pst, :d_core_fueling)[2],
        runtime_s=t + tc,
    )
    return (out=out, checks=checks, row=row)
end

"""
    hybrid_mapper(n) -> map or pmap

`map` for `n <= 1`; otherwise start worker processes (up to `n` in total),
load the hybrid code on all of them, and return `pmap`.
"""
function hybrid_mapper(n::Integer)
    n <= 1 && return map
    have = nprocs() > 1 ? nworkers() : 0
    have < n && addprocs(n - have; exeflags="--project=$(Base.active_project())")
    file = joinpath(@__DIR__, "uedge_kn1d_hybrid.jl")
    @everywhere workers() Main.include($file)
    return pmap
end

"""Pop the shared driver options (`--lite`, `--workers N`) from `args`; returns `(solver, workers)`."""
function hybrid_driver_options!(args::Vector{String})
    solver = "--lite" in args ? :lite : :full
    filter!(!=("--lite"), args)
    nw = 1
    i = findfirst(==("--workers"), args)
    if i !== nothing
        nw = parse(Int, args[i + 1])
        deleteat!(args, i:(i + 1))
    end
    return solver, nw
end

function main(argv)
    args = copy(argv)
    solver, nw = hybrid_driver_options!(args)
    isempty(args) && error("usage: run_uedge_kn1d_hybrid.jl <uedge_state.h5> [outdir] [--lite] [--workers N]")
    path = isfile(args[1]) ? args[1] : joinpath(@__DIR__, args[1])
    name = splitext(basename(path))[1]
    outdir = length(args) >= 2 ? args[2] : joinpath(@__DIR__, "results", name)
    return run_hybrid_state(path, outdir; solver=solver, mapper=hybrid_mapper(nw)).out
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end

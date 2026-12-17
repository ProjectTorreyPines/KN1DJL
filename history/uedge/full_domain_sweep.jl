using KN1DJl
using Printf

include(joinpath(@__DIR__, "plot_full_kn1d_boundary_calibration.jl"))

const CFG = joinpath(@__DIR__, "..", "kn1d_lite_test_config.json")
const OUTDIR = joinpath(@__DIR__)
const CSV_PATH = joinpath(OUTDIR, "full_domain_sweep_results.csv")

"""
    build_full_domain(state, ix0)

Whole wall-to-core domain for a chord: SOL proxy (UEDGE's outermost grid ring
to the LCFS) concatenated with the confined region out to the last UEDGE
core ring, ready for a single continuous `kn1d()` call. Same construction as
the earlier "single extended run" candidate, just pulled out standalone so
the GaugeH2 scan below can call it repeatedly.
"""
function build_full_domain(state::UEDGEState, ix0::Integer)::NamedTuple
    prof = build_sol_profile(state, ix0)
    core_inputs = uedge_to_kn1d_lite_inputs(state; ix=ix0, incident_boundary=:moment_flux)
    x_ext = vcat(prof.x, prof.xsep .+ core_inputs.x[2:end])
    Ti_ext = vcat(prof.Ti, core_inputs.Ti[2:end])
    Te_ext = vcat(prof.Te, core_inputs.Te[2:end])
    n_ext = vcat(prof.n, core_inputs.n[2:end])
    vxi_ext = vcat(prof.vxi, core_inputs.vxi[2:end])
    LC_ext = vcat(prof.LC, zeros(Float64, length(core_inputs.x) - 1))
    PipeDia_ext = zeros(Float64, length(x_ext))
    return (prof=prof, core_inputs=core_inputs, x=x_ext, xlimiter=prof.x[2], xsep=prof.xsep,
            Ti=Ti_ext, Te=Te_ext, n=n_ext, vxi=vxi_ext, LC=LC_ext, PipeDia=PipeDia_ext, mu=prof.mu)
end

"""
    sweep_chord_full_domain(state, ix0, cfg)

GaugeH2 scan on the WHOLE wall-to-core domain (not the SOL-only proxy): every
scan point is a complete `kn1d()` solve of the SOL+confined region together,
matched against UEDGE's na at the LCFS -- same calibration target as the
two-stage method, but with the two-stage hand-off approximation removed
entirely. Depends on the `full_domain` mesh-spacing fix in kinetic_mesh.jl
(adaptive dx march now applies on the untruncated domain too, not just a raw
uniform grid) -- without that fix this crashes routinely on longer chords.
"""
function sweep_chord_full_domain(
    state::UEDGEState, ix0::Integer, cfg::AbstractString;
    scan_gauges::Vector{Float64}=[0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3],
    max_gen::Integer=30,
)::NamedTuple
    fd = build_full_domain(state, ix0)
    prof = fd.prof

    function run_at_gauge(g::Float64)
        result = kn1d(
            fd.x, fd.xlimiter, fd.xsep, g, fd.mu,
            fd.Ti, fd.Te, fd.n, fd.vxi, fd.LC, fd.PipeDia;
            truncate=1.0e-2, max_gen=max_gen, full_domain=true, config_path=cfg, File=mktempdir(),
        )
        nH_sep = interp_1d(result.xH, result.nH, prof.xsep)
        TH_sep = interp_1d(result.xH, result.TH, prof.xsep)
        GammaxH_sep = interp_1d(result.xH, result.GammaxH, prof.xsep)
        return (GaugeH2=g, nH=nH_sep, TH=TH_sep, GammaxH=GammaxH_sep, drift=GammaxH_sep / nH_sep, result=result)
    end

    scan_results = [run_at_gauge(g) for g in scan_gauges]
    log_g = log10.([r.GaugeH2 for r in scan_results])
    log_nH = log10.([r.nH for r in scan_results])
    target = log10(prof.na_sep)
    idx = findfirst(i -> (log_nH[i] <= target <= log_nH[i + 1]) || (log_nH[i] >= target >= log_nH[i + 1]), 1:(length(log_nH) - 1))
    idx === nothing && throw(ArgumentError("GaugeH2 scan range does not bracket the target UEDGE na; widen scan_gauges"))
    frac = (target - log_nH[idx]) / (log_nH[idx + 1] - log_nH[idx])
    g_match = 10.0^(log_g[idx] + frac * (log_g[idx + 1] - log_g[idx]))
    calibrated = run_at_gauge(g_match)

    result_full = calibrated.result
    mask_confined = result_full.xH .>= prof.xsep
    x_rel = result_full.xH[mask_confined] .- prof.xsep
    nH_rel = result_full.nH[mask_confined]
    Sion_rel = result_full.Sion[mask_confined]

    siz_col = abs.(state.siz[fd.core_inputs.y_indices, fd.core_inputs.ix])
    na_col = state.na[fd.core_inputs.y_indices, fd.core_inputs.ix]
    map_x = fd.core_inputs.map_x
    near_x_max = 0.015

    e_nH = log10_rms_error(x_rel, nH_rel, map_x, na_col)
    e_sion = log10_rms_error(x_rel, Sion_rel, map_x, siz_col)
    e_nH_near = log10_rms_error(x_rel, nH_rel, map_x, na_col; x_max=near_x_max)
    e_sion_near = log10_rms_error(x_rel, Sion_rel, map_x, siz_col; x_max=near_x_max)

    return (
        ix0=ix0, GaugeH2=g_match, T_full_domain=calibrated.TH, drift_full_domain=calibrated.drift,
        na_sep=prof.na_sep, nH_match_ratio=calibrated.nH / prof.na_sep,
        T_derived=fd.core_inputs.incident_temperature_eV,
        e_nH=e_nH, e_sion=e_sion, e_nH_near=e_nH_near, e_sion_near=e_sion_near,
    )
end

function csv_header()
    return "state,ix0,GaugeH2,T_full_domain,drift_full_domain,T_derived,na_sep,nH_match_ratio,e_nH,e_sion,e_nH_near,e_sion_near"
end

function csv_row(statelabel::AbstractString, r::NamedTuple)
    vals = Any[statelabel, r.ix0, r.GaugeH2, r.T_full_domain, r.drift_full_domain, r.T_derived,
               r.na_sep, r.nH_match_ratio, r.e_nH, r.e_sion, r.e_nH_near, r.e_sion_near]
    return join(vals, ",")
end

function run_full_domain_sweep()
    states = [
        ("state1", joinpath(@__DIR__, "uedge_state.h5")),
        ("state2", joinpath(@__DIR__, "uedge_state_2.h5")),
    ]

    io = open(CSV_PATH, "w")
    println(io, csv_header())
    flush(io)

    t_start = time()
    n_done = 0
    n_failed = 0

    for (statelabel, path) in states
        state = load_uedge_state(path)
        first_ix0 = state.ixpt1 + 1
        last_ix0 = state.ixpt2 - 1
        ix_range = first_ix0:last_ix0
        println(@sprintf("[%s] full-domain sweeping ix0 in %s (%d chords)", statelabel, ix_range, length(ix_range)))

        for ix0 in ix_range
            t0 = time()
            try
                r = sweep_chord_full_domain(state, ix0, CFG)
                println(io, csv_row(statelabel, r))
                flush(io)
                n_done += 1
                elapsed = time() - t0
                total_elapsed = time() - t_start
                println(@sprintf("[%s ix0=%d] OK  T_full_domain=%.3g eV  T_derived=%.3g eV  match=%.4f  (%.1f s, total %.1f min, done %d, failed %d)",
                    statelabel, ix0, r.T_full_domain, r.T_derived, r.nH_match_ratio, elapsed, total_elapsed / 60, n_done, n_failed))
            catch e
                n_failed += 1
                println(@sprintf("[%s ix0=%d] FAILED (%s) -- skipping", statelabel, ix0, sprint(showerror, e)))
            end
        end
    end

    close(io)
    println(@sprintf("Full-domain sweep complete: %d chords OK, %d failed. Total time: %.1f min. Results: %s",
        n_done, n_failed, (time() - t_start) / 60, CSV_PATH))
end

run_full_domain_sweep()

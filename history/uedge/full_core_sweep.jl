using KN1DJl
using Printf

include(joinpath(@__DIR__, "plot_full_kn1d_boundary_calibration.jl"))

const CFG = joinpath(@__DIR__, "..", "kn1d_lite_test_config.json")
const OUTDIR = joinpath(@__DIR__)
const CSV_PATH = joinpath(OUTDIR, "full_core_sweep_results.csv")

"""
    sweep_chord(state, ix0, cfg)

Lightweight single-chord evaluation for the full-core sweep: calibrates
GaugeH2 against UEDGE na (the SOL-only solve -- this is what earlier passed
at both the interior and X-point-adjacent test chords), then runs the three
kn1d_lite candidates (UEDGE-derived, classic 3 eV, two-stage calibrated) and
scores each against UEDGE's na/siz. Deliberately skips the single-extended
full-domain run (the one that hits the kinetic_h2 meshing crash on longer
chords) -- that's a separate, not-yet-fixed robustness gap and orthogonal to
whether the calibration method itself generalizes across the core.
"""
function sweep_chord(state::UEDGEState, ix0::Integer, cfg::AbstractString)::NamedTuple
    cal = calibrate_gauge_h2(state, ix0, cfg)
    prof = cal.prof
    core_inputs = uedge_to_kn1d_lite_inputs(state; ix=ix0, incident_boundary=:moment_flux)

    ta_derived = kn1d_lite(core_inputs.x, core_inputs.mu, core_inputs.Ti, core_inputs.Te, core_inputs.n, core_inputs.vxi, core_inputs.incident_n0;
        boundary_temperature_eV=core_inputs.incident_temperature_eV, boundary_shift_ms=core_inputs.incident_drift_velocity_ms,
        truncate=1.0e-2, max_gen=15, config_path=cfg)
    classic = kn1d_lite(core_inputs.x, core_inputs.mu, core_inputs.Ti, core_inputs.Te, core_inputs.n, core_inputs.vxi, core_inputs.incident_n0;
        energies_eV=[3.0], truncate=1.0e-2, max_gen=15, config_path=cfg)
    staged = kn1d_lite(core_inputs.x, core_inputs.mu, core_inputs.Ti, core_inputs.Te, core_inputs.n, core_inputs.vxi, core_inputs.incident_n0;
        boundary_temperature_eV=cal.calibrated.TH, boundary_shift_ms=cal.calibrated.drift,
        truncate=1.0e-2, max_gen=15, config_path=cfg)

    siz_col = abs.(state.siz[core_inputs.y_indices, core_inputs.ix])
    na_col = state.na[core_inputs.y_indices, core_inputs.ix]
    map_x = core_inputs.map_x
    near_x_max = 0.015

    candidates = [
        (:derived, ta_derived.xH, ta_derived.nH, ta_derived.Sion),
        (:classic, classic.xH, classic.nH, classic.Sion),
        (:calibrated, staged.xH, staged.nH, staged.Sion),
    ]
    errs = Dict{Symbol,NamedTuple}()
    for (name, xh, nh, sion) in candidates
        errs[name] = (
            e_nH=log10_rms_error(xh, nh, map_x, na_col),
            e_sion=log10_rms_error(xh, sion, map_x, siz_col),
            e_nH_near=log10_rms_error(xh, nh, map_x, na_col; x_max=near_x_max),
            e_sion_near=log10_rms_error(xh, sion, map_x, siz_col; x_max=near_x_max),
        )
    end

    return (
        ix0=ix0, GaugeH2=cal.calibrated.GaugeH2,
        T_derived=core_inputs.incident_temperature_eV, T_classic=3.0, T_calibrated=cal.calibrated.TH,
        drift_derived=core_inputs.incident_drift_velocity_ms, drift_calibrated=cal.calibrated.drift,
        na_sep=prof.na_sep, nH_match_ratio=cal.calibrated.nH / prof.na_sep,
        R0=prof.R0, q=prof.q, LC=prof.LC[1],
        errs=errs,
    )
end

function csv_header()
    cols = ["state", "ix0", "GaugeH2", "T_derived", "T_classic", "T_calibrated",
            "drift_derived", "drift_calibrated", "na_sep", "nH_match_ratio", "R0", "q", "LC"]
    for cand in ("derived", "classic", "calibrated"), metric in ("e_nH", "e_sion", "e_nH_near", "e_sion_near")
        push!(cols, "$(cand)_$(metric)")
    end
    return join(cols, ",")
end

function csv_row(statelabel::AbstractString, r::NamedTuple)
    vals = Any[statelabel, r.ix0, r.GaugeH2, r.T_derived, r.T_classic, r.T_calibrated,
               r.drift_derived, r.drift_calibrated, r.na_sep, r.nH_match_ratio, r.R0, r.q, r.LC]
    for cand in (:derived, :classic, :calibrated)
        e = r.errs[cand]
        push!(vals, e.e_nH, e.e_sion, e.e_nH_near, e.e_sion_near)
    end
    return join(vals, ",")
end

function run_full_core_sweep()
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
        first_ix0 = state.ixpt1 + 1   # 0-indexed UEDGE core start (matches lcfs_connection_length_params' first_ix - 1)
        last_ix0 = state.ixpt2 - 1    # 0-indexed UEDGE core end
        ix_range = first_ix0:last_ix0
        println(@sprintf("[%s] sweeping ix0 in %s (%d chords)", statelabel, ix_range, length(ix_range)))

        for ix0 in ix_range
            t0 = time()
            try
                r = sweep_chord(state, ix0, CFG)
                println(io, csv_row(statelabel, r))
                flush(io)
                n_done += 1
                elapsed = time() - t0
                total_elapsed = time() - t_start
                println(@sprintf("[%s ix0=%d] OK  T_derived=%.3g eV  T_classic=3 eV  T_calibrated=%.3g eV  (%.1f s, total %.1f min, done %d, failed %d)",
                    statelabel, ix0, r.T_derived, r.T_calibrated, elapsed, total_elapsed / 60, n_done, n_failed))
            catch e
                n_failed += 1
                println(@sprintf("[%s ix0=%d] FAILED (%s) -- skipping", statelabel, ix0, sprint(showerror, e)))
            end
        end
    end

    close(io)
    println(@sprintf("Full-core sweep complete: %d chords OK, %d failed. Total time: %.1f min. Results: %s",
        n_done, n_failed, (time() - t_start) / 60, CSV_PATH))
end

run_full_core_sweep()

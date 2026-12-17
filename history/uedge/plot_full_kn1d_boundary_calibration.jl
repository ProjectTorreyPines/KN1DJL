using Plots
using KN1DJl

include(joinpath(@__DIR__, "kn1d_uedge_solver.jl"))

"""
    lcfs_connection_length_params(state; back=2)

Proxy (R0, q) for the LCFS, computed directly from the UEDGE state's own
poloidal field geometry (bpol, bphi, rm, zm) via
    q = (1/2pi) * oint (Bphi/(R*Bpol)) dl_pol,
integrated over the closed-flux "core" ix range at a row `back` cells inside
the exact separatrix -- stepping inside the X-point null the same way a real
q95 surface steps inside psi=1 (a colleague-provided DIII-D input-generation
script uses psin=0.95 for exactly this reason; this codebase has no access to
that EFIT/OMFIT data, so this reproduces the same physical formula,
L_C = pi*R0*q, from UEDGE's own field arrays instead).
"""
function lcfs_connection_length_params(state::UEDGEState; back::Integer=2)::Tuple{Float64,Float64}
    iy_sep = state.iysptrx + 1
    iy_probe = iy_sep - back
    first_ix = state.ixpt1 + 2
    last_ix = state.ixpt2

    R = state.rm[1, iy_probe, first_ix:last_ix]
    Z = state.zm[1, iy_probe, first_ix:last_ix]
    Bpol = state.bpol[1, iy_probe, first_ix:last_ix]
    Bphi = state.bphi[1, iy_probe, first_ix:last_ix]

    q_integral = 0.0
    @inbounds for i in 1:(length(R) - 1)
        ds = hypot(R[i + 1] - R[i], Z[i + 1] - Z[i])
        Rm = 0.5 * (R[i] + R[i + 1])
        Bpolm = 0.5 * (Bpol[i] + Bpol[i + 1])
        Bphim = 0.5 * (Bphi[i] + Bphi[i + 1])
        q_integral += ds * abs(Bphim) / (Rm * abs(Bpolm))
    end
    q = q_integral / (2.0 * pi)
    R0 = maximum(R)
    return R0, q
end

"""
    build_sol_profile(state, ix0; mu=2)

Radial SOL profile from the outermost available UEDGE ring (x=0, wall proxy)
inward to the separatrix (x=xsep), for a fixed poloidal position `ix0`
(0-indexed, UEDGE convention). Ready to feed `kn1d()`.
"""
function build_sol_profile(state::UEDGEState, ix0::Integer; mu::Integer=2)::NamedTuple
    ix = ix0 + 1
    ny_total, nx_total = size(state.te)
    iy_sep = state.iysptrx + 1
    iy_wall = ny_total

    y_indices = collect(iy_wall:-1:iy_sep)
    rsep = state.rm[1, iy_sep, ix]
    zsep = state.zm[1, iy_sep, ix]
    x = [hypot(state.rm[1, iy, ix] - rsep, state.zm[1, iy, ix] - zsep) for iy in y_indices]
    x = x[1] .- x
    keep = trues(length(x))
    for i in 2:length(x)
        keep[i] = x[i] > x[i - 1]
    end
    x = x[keep]
    y_indices = y_indices[keep]

    Ti = max.(state.ti[y_indices, ix], 0.03)
    Te = max.(state.te[y_indices, ix], 0.03)
    n = max.(state.ni[y_indices, ix], 0.0)
    vxi = state.vyi[y_indices, ix]

    xsep = x[end]
    R0, q = lcfs_connection_length_params(state)
    LC = fill(pi * R0 * q, length(x))
    PipeDia = zeros(Float64, length(x))

    return (x=x, xsep=xsep, xlimiter=x[2], Ti=Ti, Te=Te, n=n, vxi=vxi, LC=LC, PipeDia=PipeDia,
            mu=mu, R0=R0, q=q, na_sep=state.na[iy_sep, ix], ni_sep=state.ni[iy_sep, ix],
            y_indices=y_indices, ix=ix)
end

"""
    calibrate_gauge_h2(state, ix0, cfg; scan_gauges=..., max_gen=30)

Scan GaugeH2 for the SOL-only domain at `ix0`, log-log interpolate to the
value that matches UEDGE's na at the LCFS, and return the calibrated
(GaugeH2, TH, drift) along with the SOL profile and scan diagnostics.
"""
function calibrate_gauge_h2(
    state::UEDGEState, ix0::Integer, cfg::AbstractString;
    scan_gauges::Vector{Float64}=[0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3],
    max_gen::Integer=30,
    outdir::AbstractString=mktempdir(),
)::NamedTuple
    prof = build_sol_profile(state, ix0)

    function run_at_gauge(g::Float64)
        result = kn1d(
            prof.x, prof.xlimiter, prof.xsep, g, prof.mu,
            prof.Ti, prof.Te, prof.n, prof.vxi, prof.LC, prof.PipeDia;
            truncate=1.0e-2, max_gen=max_gen, full_domain=true, config_path=cfg, File=outdir,
        )
        nH_sep = interp_1d(result.xH, result.nH, prof.xsep)
        TH_sep = interp_1d(result.xH, result.TH, prof.xsep)
        GammaxH_sep = interp_1d(result.xH, result.GammaxH, prof.xsep)
        return (GaugeH2=g, nH=nH_sep, TH=TH_sep, GammaxH=GammaxH_sep, drift=GammaxH_sep / nH_sep)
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

    return (prof=prof, scan_results=scan_results, calibrated=calibrated)
end

"""
    log10_rms_error(model_x, model_y, target_x, target_y; x_max=Inf)

Order-of-magnitude accuracy metric: RMS of log10(model/target), with `model`
interpolated onto `target_x`. Used to rank boundary-condition choices against
UEDGE's own siz/na on a common footing. `x_max` restricts the comparison to
points with `target_x <= x_max` -- e.g. a near-boundary-only accuracy check,
since a whole-profile RMS and a near-boundary RMS can rank candidates
differently (a boundary condition can win right at the LCFS and still lose
overall if it decays at the wrong rate deeper in, or vice versa).
"""
function log10_rms_error(model_x, model_y, target_x, target_y; x_max::Real=Inf)::Float64
    model_at_target = interp_1d(model_x, model_y, target_x; fill_value="extrapolate")
    mask = isfinite.(model_at_target) .& isfinite.(target_y) .& (model_at_target .> 0.0) .& (target_y .> 0.0) .& (target_x .<= x_max)
    count(mask) >= 1 || return NaN
    errs = log10.(model_at_target[mask] ./ target_y[mask])
    return sqrt(sum(errs .^ 2) / length(errs))
end

function run_boundary_comparison(
    state_path::AbstractString;
    ix0::Integer=31,
    statelabel::AbstractString="state1",
    incident_boundary::Symbol=:moment_flux,
    cfg::AbstractString=joinpath(@__DIR__, "..", "kn1d_lite_test_config.json"),
)::NamedTuple
    state = load_uedge_state(state_path)
    outdir = mktempdir()

    println("[$statelabel ix=$ix0] Calibrating GaugeH2 against UEDGE na at the LCFS...")
    cal = calibrate_gauge_h2(state, ix0, cfg; outdir=outdir)
    prof = cal.prof
    println("[$statelabel ix=$ix0] Calibrated: GaugeH2=", cal.calibrated.GaugeH2,
            "  T=", cal.calibrated.TH, " eV  drift=", cal.calibrated.drift, " m/s",
            "  (ratio to target = ", cal.calibrated.nH / prof.na_sep, ")")

    p_scan = plot(
        [r.GaugeH2 for r in cal.scan_results], [r.nH for r in cal.scan_results];
        xscale=:log10, yscale=:log10, marker=:circle, lw=2, label="KN1D nH(LCFS)",
        xlabel="GaugeH2 [mtorr]", ylabel="density at LCFS [m^-3]",
        title="$statelabel ix=$(ix0): GaugeH2 calibration",
    )
    hline!(p_scan, [prof.na_sep]; ls=:dash, color=:black, label="UEDGE na target")
    scatter!(p_scan, [cal.calibrated.GaugeH2], [cal.calibrated.nH]; ms=6, color=:red, label="calibrated match")
    scan_outfile = joinpath(@__DIR__, "gauge_h2_scan_$(statelabel)_ix$(ix0).png")
    savefig(p_scan, scan_outfile)
    println("saved: ", scan_outfile)

    core_inputs = uedge_to_kn1d_lite_inputs(state; ix=ix0, incident_boundary=incident_boundary)

    println("[$statelabel ix=$ix0] Running UEDGE-derived, classic 3 eV, and two-stage calibrated kn1d_lite solves...")
    ta_derived = kn1d_lite(core_inputs.x, core_inputs.mu, core_inputs.Ti, core_inputs.Te, core_inputs.n, core_inputs.vxi, core_inputs.incident_n0;
        boundary_temperature_eV=core_inputs.incident_temperature_eV, boundary_shift_ms=core_inputs.incident_drift_velocity_ms,
        truncate=1.0e-2, max_gen=15, config_path=cfg)
    classic = kn1d_lite(core_inputs.x, core_inputs.mu, core_inputs.Ti, core_inputs.Te, core_inputs.n, core_inputs.vxi, core_inputs.incident_n0;
        energies_eV=[3.0], truncate=1.0e-2, max_gen=15, config_path=cfg)
    staged = kn1d_lite(core_inputs.x, core_inputs.mu, core_inputs.Ti, core_inputs.Te, core_inputs.n, core_inputs.vxi, core_inputs.incident_n0;
        boundary_temperature_eV=cal.calibrated.TH, boundary_shift_ms=cal.calibrated.drift,
        truncate=1.0e-2, max_gen=15, config_path=cfg)

    println("[$statelabel ix=$ix0] Running single extended (SOL + confined, one full-KN1D solve)...")
    x_ext = vcat(prof.x, prof.xsep .+ core_inputs.x[2:end])
    Ti_ext = vcat(prof.Ti, core_inputs.Ti[2:end])
    Te_ext = vcat(prof.Te, core_inputs.Te[2:end])
    n_ext = vcat(prof.n, core_inputs.n[2:end])
    vxi_ext = vcat(prof.vxi, core_inputs.vxi[2:end])
    LC_ext = vcat(prof.LC, zeros(Float64, length(core_inputs.x) - 1))
    PipeDia_ext = zeros(Float64, length(x_ext))
    result_ext = try
        kn1d(
            x_ext, prof.x[2], prof.xsep, cal.calibrated.GaugeH2, prof.mu,
            Ti_ext, Te_ext, n_ext, vxi_ext, LC_ext, PipeDia_ext;
            truncate=1.0e-2, max_gen=30, full_domain=true, config_path=cfg, File=outdir,
        )
    catch e
        println("[$statelabel ix=$ix0] single extended run FAILED (", sprint(showerror, e), ") -- skipping that candidate, continuing with the other three.")
        nothing
    end
    have_single = result_ext !== nothing
    candidates = [
        ("UEDGE-derived (T=$(round(core_inputs.incident_temperature_eV; sigdigits=3)) eV)", ta_derived.xH, ta_derived.nH, ta_derived.Sion, :steelblue, 2),
        ("classic 3 eV beam", classic.xH, classic.nH, classic.Sion, :darkorange, 2),
        ("two-stage calibrated (T=$(round(cal.calibrated.TH; sigdigits=3)) eV)", staged.xH, staged.nH, staged.Sion, :seagreen, 2),
    ]
    if have_single
        mask_confined = result_ext.xH .>= prof.xsep
        x_single = result_ext.xH[mask_confined] .- prof.xsep
        nH_single = result_ext.nH[mask_confined]
        Sion_single = result_ext.Sion[mask_confined]
        push!(candidates, ("single extended run", x_single, nH_single, Sion_single, :purple, 3))
    end

    siz_col = abs.(state.siz[core_inputs.y_indices, core_inputs.ix])
    na_col = state.na[core_inputs.y_indices, core_inputs.ix]
    map_x = core_inputs.map_x

    near_boundary_x_max = 0.015
    n_near = count(<=(near_boundary_x_max), map_x)

    println()
    println("=== Error against UEDGE (RMS of log10(model/UEDGE)), whole profile ===")
    errors = NamedTuple[]
    for (name, xh, nh, sion, color, lw) in candidates
        e_nH = log10_rms_error(xh, nh, map_x, na_col)
        e_sion = log10_rms_error(xh, sion, map_x, siz_col)
        e_nH_near = log10_rms_error(xh, nh, map_x, na_col; x_max=near_boundary_x_max)
        e_sion_near = log10_rms_error(xh, sion, map_x, siz_col; x_max=near_boundary_x_max)
        push!(errors, (name=name, e_nH=e_nH, e_sion=e_sion, e_nH_near=e_nH_near, e_sion_near=e_sion_near))
        println(rpad(name, 45), "  nH RMS log10-error=", round(e_nH; sigdigits=3),
                "   Sion RMS log10-error=", round(e_sion; sigdigits=3))
    end
    println()
    println("=== Error against UEDGE, near-boundary only (x <= $(near_boundary_x_max) m, $(n_near) points) ===")
    for e in errors
        println(rpad(e.name, 45), "  nH RMS log10-error=", round(e.e_nH_near; sigdigits=3),
                "   Sion RMS log10-error=", round(e.e_sion_near; sigdigits=3))
    end

    p1 = plot(xlabel="x inward from separatrix [m]", ylabel="n_H [m^-3]",
        title="n_H: all boundary treatments vs. UEDGE", yscale=:log10, legend=:topright)
    plot!(p1, map_x, max.(na_col, 1.0), lw=2, color=:black, marker=:circle, ms=3, label="UEDGE na")
    for (name, xh, nh, sion, color, lw) in candidates
        plot!(p1, xh, nh, lw=lw, color=color, label=name)
    end

    p2 = plot(xlabel="x inward from separatrix [m]", ylabel="ionization source [m^-3 s^-1]",
        title="Sion: all boundary treatments vs. UEDGE", yscale=:log10, legend=:topright)
    plot!(p2, map_x, max.(siz_col, 1.0), lw=2, color=:black, marker=:circle, ms=3, label="UEDGE siz")
    for (name, xh, nh, sion, color, lw) in candidates
        msk = isfinite.(sion) .& (sion .> 0.0)
        plot!(p2, xh[msk], sion[msk], lw=lw, color=color, label=name)
    end

    p3 = plot(xlabel="x inward from separatrix [m]", ylabel="n_H [m^-3]",
        title="n_H, linear-x zoom (first few cm)", yscale=:log10, legend=:topright,
        xlim=(0, min(0.03, maximum(map_x))))
    plot!(p3, map_x, max.(na_col, 1.0), lw=2, color=:black, marker=:circle, ms=3, label="UEDGE na")
    for (name, xh, nh, sion, color, lw) in candidates
        plot!(p3, xh, nh, lw=lw, color=color, label=name)
    end

    names_short = [c[1] for c in candidates]
    n_groups = length(names_short)
    group_centers = 1:n_groups
    p4 = bar(
        group_centers .- 0.2, [e.e_nH for e in errors];
        bar_width=0.4, label="whole profile",
        color=:slategray, ylabel="RMS log10 error (n_H vs. UEDGE na)",
        title="Accuracy ranking (lower = better) -- whole vs. near-boundary",
        xticks=(group_centers, names_short), xrotation=20, legend=:topright,
    )
    bar!(p4, group_centers .+ 0.2, [e.e_nH_near for e in errors];
        bar_width=0.4, label="near-boundary (x<=$(near_boundary_x_max) m)", color=:goldenrod)

    fig = plot(p1, p2, p3, p4; layout=(2, 2), size=(1650, 1150),
        left_margin=9 * Plots.mm, right_margin=8 * Plots.mm, top_margin=6 * Plots.mm, bottom_margin=10 * Plots.mm,
        plot_title="$statelabel ix=$(ix0): boundary-condition treatments ranked against UEDGE")
    outfile = joinpath(@__DIR__, "full_kn1d_boundary_calibration_$(statelabel)_ix$(ix0).png")
    savefig(fig, outfile)
    println()
    println("saved: ", outfile)

    return (state=state, prof=prof, cal=cal, errors=errors, outfile=outfile)
end

if abspath(PROGRAM_FILE) == @__FILE__
    state_file = get(ARGS, 1, "uedge_state.h5")
    ix0 = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 31
    statelabel = get(ARGS, 3, "state1")
    run_boundary_comparison(joinpath(@__DIR__, state_file); ix0=ix0, statelabel=statelabel)
end

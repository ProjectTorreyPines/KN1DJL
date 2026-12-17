# Full KN1D (molecules + atoms) on the outboard-midplane chord, compared with
# the KN1D_lite hybrid and UEDGE.
#
#   julia --project=. test/UEDGE/full_kn1d_omp.jl <state> <outdir> [--h2-mesh 15] [--h-mesh 20]
#
# Geometry follows J. Dunsmore's recipe (email 2026-12, paper draft App. A):
# - x = 0 is UEDGE's outer grid boundary on the chord (the hybrid's wall face),
#   xsep is the LCFS, the plasma is the hybrid chord's (same core extension).
# - xlimiter sits 2/3 of the way from the separatrix to the wall.
# - LC = pi * q95 * R0 in the limiter shadow (x < xlimiter), 0 (infinite,
#   no parallel loss) elsewhere; q95 and R0 come from the EFIT g-file.
# - GaugeH2 is tuned so KN1D's net atom flux through the LCFS equals UEDGE's.
#   (KN1D's wall recycles everything, so its net flux at x = 0 is zero and
#   cannot be matched to UEDGE's net wall flux.)
# A second run at the calibrated GaugeH2 puts the limiter halfway instead, to
# show the sensitivity to that choice. The KN1D_lite hybrid is rerun with the
# same kinetic_h mesh_size for a like-for-like comparison.

include(joinpath(@__DIR__, "uedge_kn1d_hybrid.jl"))
include(joinpath(@__DIR__, "efit_gfile.jl"))

const GFILE = joinpath(@__DIR__, "g206345.03000")

function _cfg(h_mesh, h2_mesh)
    cfg = KN1DJl.get_json(HYBRID_CONFIG_PATH)
    cfg["kinetic_h"]["mesh_size"] = h_mesh
    cfg["kinetic_h2"]["mesh_size"] = h2_mesh
    p = tempname() * "_full.json"
    open(io -> KN1DJl.JSON.print(io, cfg), p, "w")
    return p
end

function run_full(ch, g, xlim, LC0, cfg)
    LC = [x < xlim ? LC0 : 0.0 for x in ch.x]
    return kn1d(collect(Float64, ch.x), xlim, ch.x_lcfs, g, 2, ch.Ti, ch.Te, ch.n, ch.vxi, LC, zeros(length(ch.x));
                truncate=1e-4, max_gen=100, full_domain=true, config_path=cfg, File=mktempdir())
end

function model_metrics(label, x, nH, G, S, ch; nH2=nothing, xH2=nothing)
    xl, xs = ch.x_lcfs, ch.x_ued[end - 1]
    nl = interp_1d(x, nH, xl)
    return (model=label,
            lcfs_flux_ratio=G === nothing ? 1.0 : interp_1d(x, G, xl) / ch.lcfs_net_flux,
            nH_lcfs_ratio=nl / ch.na_lcfs,
            core_fueling=_segment_integral(x, S, xl, Inf),
            penetration_depth_mm=1e3 * _penetration_depth(x, S, xl, xs),
            sion_peak_ratio=_peak_ratio(x, S, xl, xs),
            nH2_over_nH_lcfs=nH2 === nothing ? NaN : interp_1d(xH2, nH2, xl) / nl)
end

function full_main(args)
    name, outdir = args[1], args[2]
    getarg(k, d) = (i = findfirst(==(k), args); i === nothing ? d : parse(Int, args[i + 1]))
    h_mesh, h2_mesh = getarg("--h-mesh", 20), getarg("--h2-mesh", 15)
    mkpath(outdir)
    g = read_gfile(GFILE)
    q95 = g.qpsi[argmin(abs.(g.psin .- 0.95))]
    LC0 = pi * q95 * g.rcentr
    st = load_uedge_state(joinpath(@__DIR__, "$name.h5"))
    ix = representative_chords(st)[1]
    ch = build_hybrid_chord(st, ix)
    cfg = _cfg(h_mesh, h2_mesh)
    xlim = ch.x_lcfs / 3
    @info "$name ix=$ix: x_lcfs=$(ch.x_lcfs) m, xlim=$xlim m, LC=$LC0 m (q95=$q95), target LCFS flux=$(ch.lcfs_net_flux)"

    # Calibrate GaugeH2 on the LCFS net atom flux (nearly linear in GaugeH2).
    gauge, r = 0.05, nothing
    calib = NamedTuple[]
    for it in 1:8
        t = @elapsed r = run_full(ch, gauge, xlim, LC0, cfg)
        F = interp_1d(r.xH, r.GammaxH, ch.x_lcfs)
        push!(calib, (iter=it, GaugeH2=gauge, lcfs_flux=F, ratio=F / ch.lcfs_net_flux, seconds=t))
        @info "  calib $it: GaugeH2=$gauge mTorr  LCFS flux ratio=$(F / ch.lcfs_net_flux)  ($(round(t, digits=1)) s)"
        abs(F / ch.lcfs_net_flux - 1) < 0.01 && break
        gauge *= ch.lcfs_net_flux / F
    end
    r_half = run_full(ch, gauge, ch.x_lcfs / 2, LC0, cfg)
    lite = run_hybrid_chord(st, ix; config_path=cfg).result

    rows = [
        model_metrics("UEDGE", ch.x_ued, ch.na_ued, nothing, ch.siz_ued, ch),
        model_metrics("KN1D_lite hybrid", lite.xH, lite.nH, lite.GammaxH, lite.Sion, ch),
        model_metrics("full KN1D (xlim 2/3)", r.xH, r.nH, r.GammaxH, r.Sion, ch; nH2=r.nH2, xH2=r.xH2),
        model_metrics("full KN1D (xlim 1/2)", r_half.xH, r_half.nH, r_half.GammaxH, r_half.Sion, ch; nH2=r_half.nH2, xH2=r_half.xH2),
    ]
    write_hybrid_metrics_csv(joinpath(outdir, "$(name)_full_kn1d_metrics.csv"), rows)
    write_hybrid_metrics_csv(joinpath(outdir, "$(name)_full_kn1d_calibration.csv"), calib)
    prof = NamedTuple[]
    add(model, x, nH, S; species="H") = for k in eachindex(x)
        push!(prof, (model=model, species=species, depth=x[k] - ch.x_lcfs, n=nH[k], Sion=S === nothing ? NaN : S[k]))
    end
    add("UEDGE", ch.x_ued, ch.na_ued, ch.siz_ued)
    add("KN1D_lite hybrid", lite.xH, lite.nH, lite.Sion)
    add("full KN1D (xlim 2/3)", r.xH, r.nH, r.Sion)
    add("full KN1D (xlim 2/3)", r.xH2, r.nH2, nothing; species="H2")
    add("full KN1D (xlim 1/2)", r_half.xH, r_half.nH, r_half.Sion)
    write_hybrid_metrics_csv(joinpath(outdir, "$(name)_full_kn1d_profiles.csv"), prof)
    open(joinpath(outdir, "$(name)_full_kn1d_setup.txt"), "w") do io
        println(io, "state=$name ix=$ix h_mesh=$h_mesh h2_mesh=$h2_mesh truncate=1e-4 max_gen=100")
        println(io, "x_lcfs=$(ch.x_lcfs) xlim(2/3)=$xlim xlim(1/2)=$(ch.x_lcfs / 2) LC=$LC0 q95=$q95 R0=$(g.rcentr)")
        println(io, "GaugeH2=$gauge mTorr  target LCFS flux=$(ch.lcfs_net_flux)  UEDGE wall flux=$(ch.wall_net_flux)")
        println(io, "KN1D GammaHLim=$(r.GammaHLim)  GammaxH2(0)=$(r.GammaxH2[1])")
    end
    rm(cfg; force=true)
    foreach(println, rows)
end

full_main(ARGS)

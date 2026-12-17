# Velocity-mesh (kinetic_h mesh_size) convergence scan for the UEDGE -> KN1D hybrid.
#
#   julia --project=. test/UEDGE/scan_velocity_mesh.jl <state> <outdir> [--sizes 10,15,20] [--omp-sizes 25,30]
#
# Runs every core chord at each of --sizes, and only the outboard-midplane chord
# at --omp-sizes. Everything else uses hybrid_config.json and the hybrid
# defaults. Writes <outdir>/<state>_mesh_chords.csv (one row per chord and
# mesh_size) and <outdir>/<state>_mesh_omp_profiles.csv (n_H and S_ion on the
# OMP chord at every mesh_size). Motivated by J. Dunsmore's KN1D scan, which
# recommends mesh_size >= 15.

include(joinpath(@__DIR__, "uedge_kn1d_hybrid.jl"))

function config_with_mesh_size(ms::Integer)::String
    cfg = KN1DJl.get_json(HYBRID_CONFIG_PATH)
    cfg["kinetic_h"]["mesh_size"] = ms
    p = tempname() * "_ms$(ms).json"
    open(io -> KN1DJl.JSON.print(io, cfg), p, "w")
    return p
end

_parse_sizes(s) = parse.(Int, split(s, ","))

function scan_main(args)
    name, outdir = args[1], args[2]
    sizes, omp_sizes = [10, 15, 20], [25, 30]
    i = findfirst(==("--sizes"), args);     i === nothing || (sizes = _parse_sizes(args[i + 1]))
    i = findfirst(==("--omp-sizes"), args); i === nothing || (omp_sizes = _parse_sizes(args[i + 1]))
    mkpath(outdir)
    st = load_uedge_state(joinpath(@__DIR__, "$name.h5"))
    ix_omp = representative_chords(st)[1]
    chord_rows, prof_rows = NamedTuple[], NamedTuple[]
    for ms in vcat(sizes, omp_sizes)
        cfg = config_with_mesh_size(ms)
        ixs = ms in sizes ? core_poloidal_indices(st) : [ix_omp]
        t = @elapsed out = run_uedge_kn1d_hybrid(st; ixs=ixs, config_path=cfg)
        @info "$name mesh_size=$ms: $(length(out.runs)) chords in $(round(t, digits=1)) s"
        for (run, m) in zip(out.runs, out.metrics)
            push!(chord_rows, merge((mesh_size=ms,), m))
            if m.ix == ix_omp
                r, ch = run.result, run.chord
                for k in eachindex(r.xH)
                    push!(prof_rows, (mesh_size=ms, x=r.xH[k], depth=r.xH[k] - ch.x_lcfs, nH=r.nH[k], Sion=r.Sion[k]))
                end
            end
        end
        rm(cfg; force=true)
        write_hybrid_metrics_csv(joinpath(outdir, "$(name)_mesh_chords.csv"), chord_rows)
        write_hybrid_metrics_csv(joinpath(outdir, "$(name)_mesh_omp_profiles.csv"), prof_rows)
    end
end

scan_main(ARGS)

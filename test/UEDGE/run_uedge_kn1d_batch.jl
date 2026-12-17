# Run the UEDGE -> KN1D hybrid on many discharges with identical settings and
# collect one cross-discharge table.
#
#   julia --project=. test/UEDGE/run_uedge_kn1d_batch.jl <state.h5 | dir> ... [--out DIR] [--no-figures] [--lite] [--workers N]
#
# Full KN1D is the default solver; --lite uses the KN1D_lite wall launch.
# --workers N runs each discharge's chords and checks on N worker processes.
#
# Directories are searched (non-recursively) for *.h5 files. Bare file names
# are also looked up next to this script. Output goes to
# test/UEDGE/results/batch_<timestamp>/ unless --out is given:
#
#   batch_table.csv     one row per discharge: medians over trusted chords,
#                       separatrix plasma, numerics flag, boundary-condition spreads
#   batch_chords.csv    every chord of every discharge
#   batch_checks.csv    every spot-check row of every discharge
#   batch_metadata.txt  git commit, Julia version, KN1D config, hybrid defaults,
#                       input file hashes and the UEDGE settings found in each file
#   <discharge>/        the per-discharge outputs of run_uedge_kn1d_hybrid.jl
#
# A discharge that fails is recorded in batch_metadata.txt and skipped; the
# rest still run. Only discharges with numerics_ok = true and enough trusted
# chords should go into a paper.

using Dates
using HDF5
using SHA

include("run_uedge_kn1d_hybrid.jl")

# UEDGE settings worth recording per discharge (see the UEDGE manual): the
# atom temperature closure, neutral model, gas flux limits, core gas BC,
# molecules and recycling. Exported files should include them.
const UEDGE_SETTINGS_TO_RECORD = ("istgcon", "rtg2ti", "tgas", "isupgon", "isngon", "ishymol",
                                  "flalfgx", "flalfgy", "isngcore", "albedoc", "recycw", "recycp", "matwso")

function _uedge_settings(path::AbstractString)::Vector{Pair{String,String}}
    h5open(path, "r") do h
        map(UEDGE_SETTINGS_TO_RECORD) do k
            k => (haskey(h, k) ? string(read(h[k])) : "MISSING")
        end |> collect
    end
end

_git(args...) = try
    strip(read(Cmd(`git $(args)`; dir=joinpath(@__DIR__, "..", "..")), String))
catch
    "unavailable"
end

function _write_rows_csv(path::AbstractString, rows; prefix=nothing)
    isempty(rows) && return nothing
    cols = collect(keys(first(rows)))
    open(path, "w") do io
        println(io, join(prefix === nothing ? cols : vcat(:discharge, cols), ","))
        for (i, r) in enumerate(rows)
            vals = [string(getfield(r, c)) for c in cols]
            println(io, join(prefix === nothing ? vals : vcat(prefix[i], vals), ","))
        end
    end
    return nothing
end

function _collect_inputs(args)::Vector{String}
    files = String[]
    for a in args
        p = ispath(a) ? a : joinpath(@__DIR__, a)
        if isdir(p)
            append!(files, sort(filter(f -> endswith(f, ".h5"), readdir(p; join=true))))
        elseif isfile(p)
            push!(files, p)
        else
            error("no such file or directory: $a")
        end
    end
    isempty(files) && error("no .h5 files given")
    return unique(abspath.(files))
end

function batch_main(argv)
    args = copy(argv)
    solver, nw = hybrid_driver_options!(args)
    figures = !("--no-figures" in args)
    filter!(!=("--no-figures"), args)
    outdir = joinpath(@__DIR__, "results", "batch_" * Dates.format(now(), "yyyymmdd-HHMM"))
    i = findfirst(==("--out"), args)
    if i !== nothing
        outdir = args[i + 1]
        deleteat!(args, i:(i + 1))
    end
    isempty(args) && error("usage: run_uedge_kn1d_batch.jl <state.h5 | dir> ... [--out DIR] [--no-figures] [--lite] [--workers N]")
    mapper = hybrid_mapper(nw)
    files = _collect_inputs(args)
    # Snapshot the code state before any output is written (outputs may be
    # tracked files, which would otherwise make the tree look modified).
    git_commit = _git("rev-parse", "HEAD")
    git_branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    git_dirty = _git("status", "--porcelain", "--untracked-files=no")
    started = now()
    mkpath(outdir)

    rows, chord_rows, chord_names, check_rows, check_names = NamedTuple[], NamedTuple[], String[], NamedTuple[], String[]
    failures = Pair{String,String}[]
    settings = Dict{String,Vector{Pair{String,String}}}()
    for (k, f) in enumerate(files)
        name = splitext(basename(f))[1]
        println("[$k/$(length(files))] $name")
        settings[name] = _uedge_settings(f)
        try
            r = run_hybrid_state(f, joinpath(outdir, name); solver=solver, mapper=mapper, figures=figures, verbose=false)
            push!(rows, r.row)
            append!(chord_rows, r.out.metrics); append!(chord_names, fill(name, length(r.out.metrics)))
            append!(check_rows, r.checks); append!(check_names, fill(name, length(r.checks)))
            @printf("    trusted %d/%d, numerics %s (%.1f%%), core fueling KN1D/UEDGE %.2f, peak %.2f vs %.2f, %.0f s\n",
                    r.row.n_trusted, r.row.n_chords, r.row.numerics_ok ? "ok" : "NOT CONVERGED", 100r.row.numerics_worst,
                    r.row.core_ion_ratio, r.row.sion_peak_ratio, r.row.sion_peak_ratio_uedge, r.row.runtime_s)
        catch err
            msg = sprint(showerror, err)
            push!(failures, name => first(msg, 500))
            println("    FAILED: ", first(msg, 200))
        end
    end

    _write_rows_csv(joinpath(outdir, "batch_table.csv"), rows)
    _write_rows_csv(joinpath(outdir, "batch_chords.csv"), chord_rows; prefix=chord_names)
    _write_rows_csv(joinpath(outdir, "batch_checks.csv"), check_rows; prefix=check_names)

    open(joinpath(outdir, "batch_metadata.txt"), "w") do io
        println(io, "UEDGE -> KN1D hybrid batch, started ", Dates.format(started, "yyyy-mm-dd HH:MM"))
        println(io, "git commit: ", git_commit, " (branch ", git_branch, ")")
        println(io, "working tree at start: ", isempty(git_dirty) ? "clean" :
                    "MODIFIED (results are not reproducible from the commit alone):\n" * git_dirty)
        println(io, "Julia ", VERSION)
        println(io, "\nsolver: ", solver, " (workers: ", nw, ")")
        println(io, "\nhybrid defaults:")
        for (k, v) in (("full: limiter_fraction", HYBRID_LIMITER_FRACTION),
                       ("full: shadow connection length (m)", hybrid_connection_length()),
                       ("full: GaugeH2 matched to UEDGE net atom flux at the limiter", "rtol 0.01"),
                       ("lite: wall_launch", ":mixed"), ("reflection_fraction", HYBRID_REFLECTION_FRACTION),
                       ("reflected_energy_fraction", HYBRID_REFLECTED_ENERGY_FRACTION),
                       ("franck_condon_eV", HYBRID_FRANCK_CONDON_EV), ("pol_source_temperature", ":uedge_ta"),
                       ("trusted: max pol_source_share", HYBRID_MAX_POL_SOURCE_SHARE),
                       ("trusted: max geom_share", HYBRID_MAX_GEOM_SHARE), ("numerics tolerance", HYBRID_NUMERICS_TOL))
            println(io, "  ", k, " = ", v)
        end
        println(io, "\nKN1D config (", HYBRID_CONFIG_PATH, "):")
        println(io, read(HYBRID_CONFIG_PATH, String))
        println(io, "inputs (sha256):")
        for f in files
            println(io, "  ", bytes2hex(open(sha256, f)), "  ", f)
        end
        println(io, "\nUEDGE settings found in each file (MISSING = not exported):")
        for f in files
            name = splitext(basename(f))[1]
            println(io, "  ", name, ": ", join(("$k=$v" for (k, v) in settings[name]), ", "))
        end
        println(io, "\nfailures: ", isempty(failures) ? "none" : "")
        for (n, m) in failures
            println(io, "  ", n, ": ", m)
        end
    end

    missing_any = any(any(v == "MISSING" for (_, v) in s) for s in values(settings))
    println("\nwrote ", outdir)
    @printf("%d/%d discharges ran; %d with numerics not converged; %d failed\n",
            length(rows), length(files), count(r -> !r.numerics_ok, rows), length(failures))
    missing_any && println("note: some UEDGE settings are missing from the exported files (see batch_metadata.txt)")
    return (rows=rows, failures=failures, outdir=outdir)
end

if abspath(PROGRAM_FILE) == @__FILE__
    batch_main(ARGS)
end

include("plot_uedge_kn1d_results.jl")

const OUTDIR = joinpath(@__DIR__)
const STATE_PATHS = (
    state1=joinpath(OUTDIR, "uedge_state.h5"),
    state2=joinpath(OUTDIR, "uedge_state_2.h5"),
)

for (name, state_path) in pairs(STATE_PATHS)
    out = run_uedge_kn1d_lite_chords(
        state_path;
        nchords=16,
        config_path=joinpath(OUTDIR, "..", "..", "config.json"),
    )
    outfile = joinpath(OUTDIR, "cross_section_heatmap_$(name)_near_lcfs.png")
    save_uedge_kn1d_cross_section(
        out;
        outfile=outfile,
        use_filled_grid=true,
        zoom_near_lcfs=true,
    )
    println("saved: ", outfile)
end

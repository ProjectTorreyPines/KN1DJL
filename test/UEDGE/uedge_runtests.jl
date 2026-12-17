using Test
using Statistics

include("uedge_kn1d_hybrid.jl")

const UEDGE_TEST_DIR = @__DIR__

@testset "UEDGE state loading" begin
    for f in ("uedge_state.h5", "uedge_state_2.h5", "uedge_state_3.h5")
        st = load_uedge_state(joinpath(UEDGE_TEST_DIR, f))
        @test st.nx == 63
        @test st.ny == 36
        @test st.geometry == "snull"
        @test size(st.te) == (st.ny + 2, st.nx + 2)          # guard cells included
        @test size(st.rm) == (5, st.ny + 2, st.nx + 2)
        @test core_poloidal_indices(st) == collect((st.ixpt1 + 1):st.ixpt2)
        @test separatrix_row(st) == st.iysptrx + 1
        @test all(isfinite, st.siz)
    end
end

@testset "Hybrid chord construction" begin
    st = load_uedge_state(joinpath(UEDGE_TEST_DIR, "uedge_state_2.h5"))
    ch = build_hybrid_chord(st, 30)
    @test ch.x[1] == 0.0
    @test all(diff(ch.x) .> 0.0)
    @test 0.0 < ch.x_lcfs < ch.x_uedge_end < ch.x[end]
    @test ch.x[end] - ch.x_uedge_end ≈ 0.10 atol = 0.006
    @test length(ch.x) == length(ch.Ti) == length(ch.Te) == length(ch.n) == length(ch.vxi) == length(ch.Ta) == length(ch.S_pol)
    @test ch.wall_net_flux > 0.0
    @test all(ch.S_pol[ch.x .> ch.x_lcfs] .== 0.0)          # no UEDGE neutral input inside the LCFS
    @test all(ch.vxi[ch.x .> ch.x_uedge_end] .== 0.0)
    @test ch.wall_temperature_eV == st.ta[size(st.te, 1) - 1, 31]
    @test ch.n == vcat(st.ne[size(st.te, 1) - 1, 31], st.ne[ch.cells, 31], ch.n[length(ch.x_ued)+1:end])
    @test length(ch.ni) == length(ch.x)
    @test length(ch.cell_edges) == length(ch.S_pol_cell) + 1 == length(ch.cells) + 1
    @test ch.cell_edges[1] == 0.0 && all(diff(ch.cell_edges) .> 0.0)
    @test ch.x_lcfs in ch.cell_edges
    @test all(ch.S_pol_cell[ch.cell_edges[1:end-1] .>= ch.x_lcfs] .== 0.0)
    @test ch.core_area_ratio > 0.0
    # slab balance on the chord: S_pol·w = ΔΓ_in + (S_ion - S_rec)·w, cell by cell
    let isep = separatrix_row(st), ixj = 31, k = 3, iy = ch.cells[3]
        Gin(j) = -0.5 * (st.na[j, ixj] + st.na[j + 1, ixj]) * st.vya[j, ixj]
        w = ch.cell_edges[k + 1] - ch.cell_edges[k]
        @test ch.S_pol_cell[k] * w ≈ Gin(iy - 1) - Gin(iy) + (abs(st.siz[iy, ixj]) - abs(st.srec[iy, ixj])) * w
    end

    flat = build_hybrid_chord(st, 30; extension=:flat)
    @test all(flat.Te[flat.x .> flat.x_uedge_end] .== flat.Te[length(flat.x_ued)])
    bare = build_hybrid_chord(st, 30; extension=:none)
    @test bare.x[end] == bare.x_uedge_end
    @test_throws ArgumentError build_hybrid_chord(st, 30; extension=:bogus)
end

@testset "Conservative source injection" begin
    edges = [0.0, 0.01, 0.03, 0.04]
    vals = [2.0, 5.0, 0.0]
    for xk in (collect(range(0.0, 0.04; length=7)), [0.0, 0.002, 0.011, 0.025, 0.031, 0.04])
        avg = _cell_average_on_nodes(edges, vals, xk)
        @test _trapz(xk, avg) ≈ 2.0 * 0.01 + 5.0 * 0.02
        @test all(avg .>= 0.0)
    end
    # nothing from a cell reaches a node whose control volume lies beyond it
    xk = collect(range(0.0, 0.04; length=41))
    avg = _cell_average_on_nodes(edges, vals, xk)
    @test all(avg[xk .> 0.0305] .== 0.0)
end

@testset "Cell-conservative poloidal loss" begin
    st = load_uedge_state(joinpath(UEDGE_TEST_DIR, "uedge_state_3.h5"))
    ch = build_hybrid_chord(st, 36)
    alpha = _pol_loss_rate(ch)
    p = prepare_kn1d_lite(ch.x, 2, ch.Ti, ch.Te, ch.n, ch.vxi, 1.0; boundary_temperature_eV=5.0,
                          alpha_pol_loss=alpha, alpha_pol_loss_on_mesh=_pol_loss_on_mesh(ch))
    m = p.kh.mesh
    lossy = _pol_loss_cell(ch) .> 0.0
    @test any(lossy)
    # no loss beyond half a mesh cell inside the LCFS
    iL = findfirst(>=(ch.x_lcfs), m.x)
    @test all(m.alpha_pol_loss[(iL + 1):end] .== 0.0)
    # ∫ α dx preserved over the mesh span
    @test _trapz(m.x, m.alpha_pol_loss) ≈ sum(_pol_loss_cell(ch) .* diff(ch.cell_edges)) rtol = 1e-10
    @test_throws DimensionMismatch prepare_kn1d_lite(ch.x, 2, ch.Ti, ch.Te, ch.n, ch.vxi, 1.0;
        boundary_temperature_eV=5.0, alpha_pol_loss_on_mesh=x -> zeros(length(x) - 1))
end

@testset "Hybrid chord run" begin
    st = load_uedge_state(joinpath(UEDGE_TEST_DIR, "uedge_state_2.h5"))
    for ps in (false, true)
        run = run_hybrid_chord(st, 30; poloidal_source=ps)
        ch, r = run.chord, run.result
        @test run.converged
        @test isapprox(r.GammaxH[1], ch.wall_net_flux; rtol=2e-3)
        @test all(isfinite, r.nH) && all(>=(0.0), r.nH)
        m = hybrid_chord_metrics(run)
        @test m.lcfs_flux_ratio > 0.0
        @test 0.0 < m.nH_lcfs_ratio < 10.0
        @test all(isfinite, (m.err_nH_sol, m.err_nH_core, m.err_Sion_core, m.core_ion_ratio))
        @test 0.0 <= m.frac_back_to_wall < 1.0
        @test m.core_fueling > 0.0 && m.core_fueling_uedge > 0.0
        @test 0.0 < m.penetration_depth_m < ch.x_uedge_end - ch.x_lcfs
        @test 0.0 < m.penetration_depth_uedge_m < ch.x_uedge_end - ch.x_lcfs
        @test 0.0 <= m.pol_source_share < 1.0 && m.geom_share >= 0.0
        @test m.trusted isa Bool
        @test m.launch_T_eV ≈ 0.4 * 0.5 * ch.Ti[1] + 0.6 * 3.0
        if !ps
            # without a source, every launched atom is ionized, returns to the wall, or leaves the far end
            out_far = r.GammaxH[end] / r.GammaxHBC
            @test isapprox(m.frac_ion_sol + m.frac_ion_core + m.frac_ion_deep + m.frac_back_to_wall + out_far, 1.0; atol=0.02)
        end
    end
end

@testset "Wall launch options and ion density" begin
    st = load_uedge_state(joinpath(UEDGE_TEST_DIR, "uedge_state_2.h5"))
    for (wl, T) in ((:ti, nothing), (:franck_condon, 3.0), (:uedge_ta, nothing))
        run = run_hybrid_chord(st, 30; wall_launch=wl, poloidal_source=false)
        @test run.converged
        @test isapprox(run.result.GammaxH[1], run.chord.wall_net_flux; rtol=2e-3)
        T === nothing || @test run.launch_T_eV == T
    end
    @test run_hybrid_chord(st, 30; wall_launch=:ti, poloidal_source=false).launch_T_eV == st.ti[size(st.te, 1) - 1, 31]
    @test_throws ArgumentError run_hybrid_chord(st, 30; wall_launch=:bogus)
    @test_throws ArgumentError run_hybrid_chord(st, 30; reflection_fraction=1.5)
    @test_throws ArgumentError run_hybrid_chord(st, 30; pol_source_temperature=:bogus)
    @test run_hybrid_chord(st, 30; pol_source_temperature=:ti).converged
    # R = 1 at reflected_energy_fraction = 1 is a pure Maxwellian at T_i: same as :ti
    a = run_hybrid_chord(st, 30; wall_launch=:ti, poloidal_source=false).result
    b = run_hybrid_chord(st, 30; reflection_fraction=1.0, reflected_energy_fraction=1.0, poloidal_source=false).result
    @test a.nH ≈ b.nH rtol = 1e-6

    # ni: equal to ne reproduces the default exactly; lower ni weakens charge exchange
    ch = build_hybrid_chord(st, 30)
    a = kn1d_lite(ch.x, 2, ch.Ti, ch.Te, ch.n, ch.vxi, 0.0; incident_flux=1e20, boundary_temperature_eV=5.0, truncate=1e-4)
    b = kn1d_lite(ch.x, 2, ch.Ti, ch.Te, ch.n, ch.vxi, 0.0; incident_flux=1e20, boundary_temperature_eV=5.0, truncate=1e-4, ni=ch.n)
    c = kn1d_lite(ch.x, 2, ch.Ti, ch.Te, ch.n, ch.vxi, 0.0; incident_flux=1e20, boundary_temperature_eV=5.0, truncate=1e-4, ni=0.5 .* ch.n)
    @test a.nH == b.nH
    @test c.nH != a.nH
    @test_throws DimensionMismatch kn1d_lite(ch.x, 2, ch.Ti, ch.Te, ch.n, ch.vxi, 0.0; incident_flux=1e20, boundary_temperature_eV=5.0, ni=ch.n[1:end-1])
end

@testset "Spot checks" begin
    st = load_uedge_state(joinpath(UEDGE_TEST_DIR, "uedge_state_3.h5"))
    reps = representative_chords(st)
    @test 1 <= length(reps) <= 3 && all(in(core_poloidal_indices(st)), reps)
    rows = hybrid_chord_checks(st, 36; solver=:lite)
    @test [r.check for r in rows] == [:mesh, :truncate, :pol_source_ti, :refl_low, :refl_high, :launch_uedge_ta, :launch_franck_condon, :launch_ti]
    # more reflection -> hotter launch -> deeper penetration -> more core fueling
    @test rows[5].d_core_fueling > rows[4].d_core_fueling
    @test abs(rows[1].d_core_fueling) < 0.05 && abs(rows[2].d_core_fueling) < 0.05
end

@testset "Hybrid sweep" begin
    out = run_uedge_kn1d_hybrid(joinpath(UEDGE_TEST_DIR, "uedge_state_3.h5"); solver=:lite, ixs=[20, 30, 40])
    @test out.solver == :lite
    @test length(out.runs) + length(out.skipped) == 3
    @test length(out.metrics) == length(out.runs)
    @test all(m.converged for m in out.metrics)
    s = summarize_hybrid_metrics(out.metrics)
    @test isfinite(s.lcfs_flux_ratio) && isfinite(s.nH_lcfs_ratio)
    path = tempname() * ".csv"
    write_hybrid_metrics_csv(path, out.metrics)
    @test countlines(path) == length(out.metrics) + 1
end

@testset "Full KN1D hybrid" begin
    st = load_uedge_state(joinpath(UEDGE_TEST_DIR, "uedge_state_3.h5"))
    ix = representative_chords(st)[1]                      # outboard midplane
    ch = build_hybrid_chord(st, ix)
    @test length(ch.face_net_flux) == length(ch.cell_edges) - 1
    @test hybrid_face_flux_at(ch, 0.0) ≈ ch.wall_net_flux
    @test hybrid_face_flux_at(ch, ch.x_lcfs) ≈ ch.lcfs_net_flux
    xl = hybrid_limiter_x(ch)
    @test 0 < xl < ch.x_lcfs
    @test 10.0 < hybrid_connection_length() < 50.0        # pi q95 R0 for DIII-D

    run = run_hybrid_chord_full(st, ix)
    @test run.solver == :full && run.converged
    @test isapprox(run.result.GammaHLim, run.source_flux; rtol=0.011)
    @test run.source_flux ≈ hybrid_face_flux_at(ch, xl)
    # poloidal source only inward of the limiter
    @test all(run.chord.S_pol[run.chord.x .< xl] .== 0.0)
    m = hybrid_chord_metrics(run)
    @test isnan(m.frac_back_to_wall) && m.GaugeH2 == run.GaugeH2
    @test 0.0 < m.nH2_lcfs_ratio < 0.05                    # molecules dissociate before the LCFS
    @test 0.5 < m.lcfs_flux_ratio < 2.0
    @test_throws ArgumentError run_hybrid_chord_full(st, ix; limiter_fraction=1.0)
    @test_throws ArgumentError run_uedge_kn1d_hybrid(st; solver=:bogus)
end

using Test
using Statistics

include("kn1d_uedge_solver.jl")

@testset "UEDGE to KN1D_lite mesh reconciliation" begin
    state_path = joinpath(@__DIR__, "uedge_state.h5")
    state = load_uedge_state(state_path)
    inputs = uedge_to_kn1d_lite_inputs(state)

    @test state.nx == 63
    @test state.ny == 36
    @test inputs.geometry == "snull"
    @test inputs.iysptrx == state.iysptrx + 1
    @test inputs.x[1] == 0.0
    @test all(diff(inputs.x) .> 0.0)
    @test length(inputs.x) == length(inputs.Ti) == length(inputs.Te) == length(inputs.n) == length(inputs.vxi)
    @test isfinite(inputs.incident_n0)
    @test inputs.incident_n0 >= 0.0
    @test inputs.incident_energy_eV == state.ta[inputs.iysptrx, inputs.ix]

    density_inputs = uedge_to_kn1d_lite_inputs(state; incident_boundary=:density)
    @test density_inputs.incident_n0 == state.na[density_inputs.iysptrx, density_inputs.ix]
    @test density_inputs.incident_energy_eV == state.ta[density_inputs.iysptrx, density_inputs.ix]

    arc_inputs = uedge_to_kn1d_lite_inputs(state; chord_distance=:arc_length)
    straight_inputs = uedge_to_kn1d_lite_inputs(state; chord_distance=:straight_line)
    @test inputs.x == straight_inputs.x
    @test inputs.y_indices == straight_inputs.y_indices
    @test arc_inputs.x[1] == 0.0
    @test all(diff(arc_inputs.x) .> 0.0)
    @test straight_inputs.x[1] == 0.0
    @test all(diff(straight_inputs.x) .> 0.0)
    @test maximum(arc_inputs.x) >= maximum(straight_inputs.x)

    problem, prepared_inputs = prepare_uedge_kn1d_lite(
        state_path;
        config_path=joinpath(@__DIR__, "..", "kn1d_lite_test_config.json"),
    )
    @test prepared_inputs.x == inputs.x
    @test problem isa KN1DLiteProblem
    @test problem.GammaxHBC > 0.0
end

@testset "Multiple UEDGE KN1D_lite chords" begin
    state_path = joinpath(@__DIR__, "uedge_state.h5")
    state = load_uedge_state(state_path)

    chords = uedge_to_kn1d_lite_chords(state; nchords=4)
    @test length(chords) == 4
    @test all(chord -> chord.x[1] == 0.0, chords)
    @test all(chord -> all(diff(chord.x) .> 0.0), chords)
    @test issorted([chord.ix for chord in chords])

    prepared = prepare_uedge_kn1d_lite_chords(
        state_path;
        nchords=2,
        config_path=joinpath(@__DIR__, "..", "kn1d_lite_test_config.json"),
    )
    @test length(prepared) == 2
    @test all(item -> item.problem isa KN1DLiteProblem, prepared)

    solved = run_uedge_kn1d_lite_chords(
        state_path;
        nchords=2,
        max_gen=3,
        truncate=1.0,
        config_path=joinpath(@__DIR__, "..", "kn1d_lite_test_config.json"),
    )
    @test length(solved.chords) == 2
    @test solved.grid isa UEDGEKN1DGridResults
    @test solved.filled_grid isa UEDGEKN1DGridResults
    @test count(isfinite, solved.grid.nH) > 0
    @test count(isfinite, solved.filled_grid.nH) > count(isfinite, solved.grid.nH)
    @test all(ix -> any(isfinite, @view solved.grid.nH[:, ix]), solved.grid.chord_ixs)
    @test all(ix -> any(isfinite, @view solved.filled_grid.nH[:, ix]), solved.filled_grid.chord_ixs)

    scaled_inputs = uedge_to_kn1d_lite_chords(state; nchords=1, incident_n0_scale=0.5)[1]
    unscaled_inputs = uedge_to_kn1d_lite_chords(state; nchords=1)[1]
    @test scaled_inputs.incident_n0 ≈ 0.5 * unscaled_inputs.incident_n0

    flux_inputs = uedge_to_kn1d_lite_chords(state; nchords=1)[1]
    @test isfinite(flux_inputs.incident_n0)
    @test flux_inputs.incident_n0 >= 0.0
    @test flux_inputs.incident_energy_eV == unscaled_inputs.incident_energy_eV

    moment_inputs = uedge_to_kn1d_lite_chords(state; nchords=1, incident_boundary=:moment_flux)[1]
    @test isfinite(moment_inputs.incident_n0)
    @test moment_inputs.incident_n0 >= 0.0
    @test moment_inputs.incident_energy_eV >= flux_inputs.incident_energy_eV

    moment_parallel_inputs = uedge_to_kn1d_lite_chords(
        state;
        nchords=1,
        incident_boundary=:moment_flux,
        include_parallel_neutral_flow_energy=true,
    )[1]
    @test moment_parallel_inputs.incident_energy_eV >= moment_inputs.incident_energy_eV

    density_inputs = uedge_to_kn1d_lite_chords(state; nchords=1, incident_boundary=:density)[1]
    @test density_inputs.incident_n0 == state.na[density_inputs.iysptrx, density_inputs.ix]

    face_inputs = uedge_to_kn1d_lite_chords(state; nchords=1, incident_boundary=:face_flux)[1]
    @test isfinite(face_inputs.incident_n0)
    @test face_inputs.incident_n0 >= 0.0
    @test isfinite(face_inputs.incident_energy_eV)
    core_y_sign = sign(face_inputs.y_indices[2] - face_inputs.iysptrx)
    sol_iy = face_inputs.iysptrx - core_y_sign
    n0_face = 0.5 * (state.na[face_inputs.iysptrx, face_inputs.ix] + state.na[sol_iy, face_inputs.ix])
    ta_face = 0.5 * (state.ta[face_inputs.iysptrx, face_inputs.ix] + state.ta[sol_iy, face_inputs.ix])
    vy_face = 0.5 * (state.vya[face_inputs.iysptrx, face_inputs.ix] + state.vya[sol_iy, face_inputs.ix])
    expected_flux = n0_face * max(core_y_sign * vy_face, 0.0)
    expected_half_speed = _half_maxwellian_flux_speed(ta_face, face_inputs.mu)
    if expected_flux > 0.0 && expected_half_speed > 0.0
        @test face_inputs.incident_n0 ≈ expected_flux / expected_half_speed
    else
        @test face_inputs.incident_n0 ≈ n0_face
    end
end

@testset "FUSE rho_tor_norm profiles extend UEDGE chords" begin
    state_path = joinpath(@__DIR__, "uedge_state.h5")
    state = load_uedge_state(state_path)

    rho = collect(range(0.0, 1.0; length=9))
    Te_fuse = @. 80.0 + 900.0 * (1.0 - rho^2)
    Ti_fuse = @. 70.0 + 700.0 * (1.0 - rho^2)
    n_fuse = @. 8.0e18 + 3.0e19 * (1.0 - rho^2)
    fuse = fuse_rho_tor_profiles(
        rho,
        Te_fuse,
        Ti_fuse,
        n_fuse,
    )

    uedge_chord = uedge_to_kn1d_lite_chords(state; nchords=1)[1]
    fuse_chord = uedge_fuse_to_kn1d_lite_chords(state, fuse; nchords=1)[1]

    @test fuse_chord.x[1] == 0.0
    @test all(diff(fuse_chord.x) .> 0.0)
    @test length(fuse_chord.x) >= length(rho)
    @test maximum(fuse_chord.x) > maximum(uedge_chord.x)
    @test length(fuse_chord.map_x) == length(fuse_chord.y_indices)
    @test length(fuse_chord.x) == length(fuse_chord.Te) == length(fuse_chord.Ti) == length(fuse_chord.n)

    solved = run_uedge_fuse_kn1d_lite_chords(
        state_path,
        fuse;
        nchords=2,
        max_gen=3,
        truncate=1.0,
        config_path=joinpath(@__DIR__, "..", "kn1d_lite_test_config.json"),
    )
    @test length(solved.chords) == 2
    @test solved.fuse isa FUSERhoTorProfiles
    @test solved.grid isa UEDGEKN1DGridResults
    @test count(isfinite, solved.grid.nH) > 0
end

@testset "Finite-volume poloidal correction" begin
    state_path = joinpath(@__DIR__, "uedge_state.h5")
    state = load_uedge_state(state_path)

    nH = fill(NaN, size(state.te))
    TH = fill(NaN, size(state.te))
    G = fill(NaN, size(state.te))
    S = fill(1.0, size(state.te))

    chord_ixs = [20, 21, 22]
    yidx = collect(1:5)
    chord_y_indices = [yidx, yidx, yidx]

    for ix in chord_ixs, iy in yidx
        nH[iy, ix] = 1.0e15
    end

    grid = UEDGEKN1DGridResults(nH, TH, G, S, chord_ixs, chord_y_indices)
    corr = finite_volume_poloidal_correction(state, grid; D_pol=1.0)

    @test all(abs.(corr.S_diff[yidx, 21]) .< 1e-6)

    for iy in yidx
        nH[iy, 20] = 1.0e15
        nH[iy, 21] = 2.0e15
        nH[iy, 22] = 5.0e15
    end

    grid = UEDGEKN1DGridResults(nH, TH, G, S, chord_ixs, chord_y_indices)
    corr = finite_volume_poloidal_correction(state, grid; D_pol=1.0)

    @test all(isfinite.(corr.S_diff[yidx, 21]))
    @test any(abs.(corr.S_diff[yidx, 21]) .> 0.0)

    old_vpa = copy(state.vpa)
    state.vpa .= 0.0
    corr = finite_volume_poloidal_correction(state, grid; D_pol=0.0)
    @test all(abs.(corr.S_conv[yidx, 21]) .< 1e-6)
    @test all(abs.(corr.S_total[yidx, 21]) .< 1e-6)
    state.vpa .= old_vpa
end

@testset "Coupled poloidal sweep" begin
    state_path = joinpath(@__DIR__, "uedge_state.h5")
    cfg = joinpath(@__DIR__, "..", "kn1d_lite_test_config.json")
    xpt_ixs = collect(16:21) .- 1

    out = run_uedge_kn1d_lite_chords_coupled(
        state_path;
        poloidal_sweeps=3,
        ixs=xpt_ixs,
        incident_boundary=:moment_flux,
        truncate=1.0e-2,
        max_gen=10,
        config_path=cfg,
    )

    @test length(out.chords) == length(xpt_ixs)
    @test out.poloidal_sweeps == 3
    @test length(out.sweep_diagnostics) == 2
    @test all(d -> d.relative_change >= 0.0 || isnan(d.relative_change), out.sweep_diagnostics)
    # Sweeping should converge, not diverge: later sweeps change nH less.
    @test out.sweep_diagnostics[end].relative_change <= out.sweep_diagnostics[1].relative_change
    @test all(item -> all(isfinite, item.result.nH), out.chords)
    @test all(item -> all(>=(0.0), item.result.nH), out.chords)

    uncoupled = run_uedge_kn1d_lite_chords(
        state_path;
        ixs=xpt_ixs,
        incident_boundary=:moment_flux,
        truncate=1.0e-2,
        max_gen=10,
        config_path=cfg,
    )

    # The two end chords in the swept set have no both-sided neighbor for the
    # central-difference correction, so they must solve identically to the
    # uncoupled case.
    @test out.chords[1].result.nH == uncoupled.chords[1].result.nH
    @test out.chords[end].result.nH == uncoupled.chords[end].result.nH

    # An interior chord should generally be perturbed by the coupling.
    interior_changed = any(
        out.chords[k].result.nH != uncoupled.chords[k].result.nH
        for k in 2:(length(out.chords) - 1)
    )
    @test interior_changed

    @test out.grid isa UEDGEKN1DGridResults
    @test out.filled_grid isa UEDGEKN1DGridResults

    single_sweep = run_uedge_kn1d_lite_chords_coupled(
        state_path;
        poloidal_sweeps=1,
        ixs=xpt_ixs,
        incident_boundary=:moment_flux,
        truncate=1.0e-2,
        max_gen=10,
        config_path=cfg,
    )
    @test isempty(single_sweep.sweep_diagnostics)
    @test all(
        k -> single_sweep.chords[k].result.nH == uncoupled.chords[k].result.nH,
        eachindex(single_sweep.chords),
    )
end

@testset "Approximate UEDGE geometry extraction" begin
    state_path = joinpath(@__DIR__, "uedge_state.h5")
    state = load_uedge_state(state_path)
    geom = approximate_uedge_geometry(state)

    @test size(geom.rz_area) == size(state.te)
    @test size(geom.toroidal_volume) == size(state.te)
    @test size(geom.face_length) == (4, size(state.te)...)
    @test count(isfinite, geom.rz_area) > 0
    @test count(isfinite, geom.toroidal_volume) > 0
    @test all(geom.rz_area[isfinite.(geom.rz_area)] .> 0.0)
    @test all(geom.face_length[isfinite.(geom.face_length)] .> 0.0)

    normal_norm = sqrt.(geom.face_normal_r .^ 2 .+ geom.face_normal_z .^ 2)
    normal_mask = isfinite.(normal_norm)
    @test count(normal_mask) > 0
    @test maximum(abs.(normal_norm[normal_mask] .- 1.0)) < 1.0e-10

    volume_mask = isfinite.(geom.toroidal_volume) .&
                  isfinite.(state.vol) .&
                  (geom.toroidal_volume .> 0.0) .&
                  (state.vol .> 0.0)
    @test count(volume_mask) > 0
    volume_ratio = geom.toroidal_volume[volume_mask] ./ state.vol[volume_mask]
    @test median(volume_ratio) > 0.1
    @test median(volume_ratio) < 10.0
end

@testset "Wall-launched UEDGE -> KN1D_lite chord" begin
    state = load_uedge_state(joinpath(@__DIR__, "uedge_state_2.h5"))
    ch = uedge_wall_to_core_chord(state, 30)
    @test ch.x[1] == 0.0
    @test all(diff(ch.x) .> 0.0)
    @test 0.0 < ch.x_lcfs < ch.x_uedge_end < ch.x[end]
    @test ch.x[end] - ch.x_uedge_end ≈ 0.10 atol = 0.006
    @test ch.wall_net_flux > 0.0
    @test all(ch.S_pol[ch.x .> ch.x_lcfs] .== 0.0)   # no UEDGE neutral info inside the LCFS
    @test all(ch.vxi[ch.x .> ch.x_uedge_end] .== 0.0)

    for ps in (false, true)
        w = run_uedge_kn1d_lite_wall_launch(state, 30; poloidal_source=ps)
        r = w.result
        @test w.converged
        @test isapprox(r.GammaxH[1], ch.wall_net_flux; rtol=2e-3)
        @test all(isfinite, r.nH) && all(>=(0.0), r.nH)
        GL = interp_1d(r.xH, r.GammaxH, ch.x_lcfs)
        @test 0.0 < GL < ch.wall_net_flux + (ps ? sum(diff(ch.x) .* max.(ch.S_pol[2:end], 0.0)) : 0.0)
    end
end

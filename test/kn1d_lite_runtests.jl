using Test
using JSON
using KN1DJl

const KN1D_LITE_TEST_CONFIG = joinpath(@__DIR__, "kn1d_lite_test_config.json")

function _write_kn1d_lite_test_config()::Nothing
    open(KN1D_LITE_TEST_CONFIG, "w") do io
        JSON.print(io, Dict(
            "kinetic_h" => Dict(
                "mesh_size" => 10,
                "ion_rate" => "janev",
                "ci_test" => false,
                "alpha_cx_test" => false,
                "grid_fctr" => 0.3,
                "extra_energy_bins_eV" => Float64[],
            ),
            "kinetic_h2" => Dict(
                "mesh_size" => 6,
                "grid_fctr" => 0.3,
                "extra_energy_bins_eV" => Float64[],
                "ci_test" => false,
                "alpha_cx_test" => false,
            ),
            "collisions" => Dict(
                "H2_H_EL" => true,
                "H2_H2_EL" => true,
                "H2_P_EL" => true,
                "H2_P_CX" => true,
                "H_H_EL" => true,
                "H_P_EL" => true,
                "H_P_CX" => true,
                "SIMPLE_CX" => true,
            ),
        ))
    end
    return nothing
end

@testset "KN1D lite Python Parity" begin
    if !_python_numpy_available()
        @test_skip "KN1D lite parity requires python with numpy/scipy"
    else
        _write_kn1d_lite_test_config()
        config_literal = JSON.json(KN1D_LITE_TEST_CONFIG)
        py = _python_json(
            """
            import sys, json, numpy as np
            sys.path.insert(0, '.')
            from KN1DPy.kn1d_lite import kn1d_lite

            x = np.linspace(0.0, 0.05, 5)
            r = kn1d_lite(
                x,
                1,
                np.full(5, 2.0),
                np.full(5, 3.0),
                np.full(5, 1.0e18),
                np.zeros(5),
                1.0e14,
                energies_eV=[3.0],
                fractions=[1.0],
                truncate=1.0,
                max_gen=3,
                config_path=$config_literal,
            )
            print(json.dumps({
                "shape": list(r.fH.shape),
                "Tnorm": float(r.Tnorm),
                "GammaxHBC": float(r.GammaxHBC),
                "nH": [float(r.nH[0]), float(r.nH[len(r.nH)//2]), float(r.nH[-1])],
                "GammaxH": [float(r.GammaxH[0]), float(r.GammaxH[len(r.GammaxH)//2]), float(r.GammaxH[-1])],
                "TH": [float(r.TH[0]), float(r.TH[len(r.TH)//2]), float(r.TH[-1])],
                "Sion": [float(r.Sion[0]), float(r.Sion[len(r.Sion)//2]), float(r.Sion[-1])],
                "fH_sum": float(np.sum(r.fH)),
            }))
            """
        )

        x = collect(range(0.0, 0.05; length=5))
        r = kn1d_lite(
            x,
            1.0,
            fill(2.0, 5),
            fill(3.0, 5),
            fill(1.0e18, 5),
            zeros(5),
            1.0e14;
            energies_eV=[3.0],
            fractions=[1.0],
            truncate=1.0,
            max_gen=3,
            config_path=KN1D_LITE_TEST_CONFIG,
        )
        midx = fld(length(r.nH), 2) + 1

        @test collect(size(r.fH)) == Int.(py["shape"])
        @test r.Tnorm ≈ Float64(py["Tnorm"]) atol=0 rtol=0
        @test r.GammaxHBC ≈ Float64(py["GammaxHBC"]) atol=1e12 rtol=1e-6
        @test r.nH[[1, midx, end]] ≈ _to_float_vector(py["nH"]) atol=1e8 rtol=1e-7
        @test r.GammaxH[[1, midx, end]] ≈ _to_float_vector(py["GammaxH"]) atol=1e12 rtol=1e-6
        @test r.TH[[1, midx, end]] ≈ _to_float_vector(py["TH"]) atol=1e-7 rtol=1e-6
        @test r.Sion[[1, midx, end]] ≈ _to_float_vector(py["Sion"]) atol=1e10 rtol=1e-7
        @test sum(r.fH) ≈ Float64(py["fH_sum"]) atol=1e8 rtol=1e-7
    end
end

@testset "KN1D lite flux matching" begin
    isfile(KN1D_LITE_TEST_CONFIG) || _write_kn1d_lite_test_config()
    x = collect(range(0.0, 0.06, length=13))
    Te = collect(range(60.0, 250.0, length=13))
    Ti = 1.2 .* Te
    n = collect(range(1.0e19, 3.0e19, length=13))
    vxi = zeros(13)
    kw = (boundary_temperature_eV=20.0, truncate=1.0e-4, max_gen=100, config_path=KN1D_LITE_TEST_CONFIG)
    trapz(xx, yy) = sum(0.5 .* (yy[2:end] .+ yy[1:end-1]) .* diff(xx))

    # incident_flux fixes the one-way flux regardless of incident_n0
    r = kn1d_lite(x, 2, Ti, Te, n, vxi, 123.0; incident_flux=1.0e20, kw...)
    @test isapprox(r.GammaxHBC, 1.0e20; rtol=1e-12)

    target = 5.0e19
    fo = kn1d_lite_flux_matched(x, 2, Ti, Te, n, vxi, target; kw...)
    ro = fo.result
    @test fo.converged
    @test isapprox(ro.GammaxH[1], target; rtol=2e-3)
    # particle balance: what enters net is ionized or leaves through the far end
    @test isapprox(trapz(ro.xH, ro.Sion), ro.GammaxH[1] - ro.GammaxH[end]; rtol=0.02)

    # an outward-leaking volumetric source makes the response affine; the
    # secant iteration must still hit the target
    p = prepare_kn1d_lite(x, 2, Ti, Te, n, vxi, 1.0; kw...)
    dv = KN1DJl.VSpaceDifferentials(p.kh.mesh.vr, p.kh.mesh.vx)
    M = create_shifted_maxwellian(p.kh.mesh.vr, p.kh.mesh.vx, [20.0], [0.0], 2, 1, p.kh.mesh.Tnorm)[:, :, 1]
    M ./= sum(dv.dvr_vol[i] * M[i, j] * dv.dvx[j] for i in axes(M, 1), j in axes(M, 2))
    fSH = zeros(size(M)..., length(p.kh.mesh.x))
    for k in eachindex(p.kh.mesh.x)
        p.kh.mesh.x[k] < 0.01 && (fSH[:, :, k] .= 3.0e21 .* M)
    end
    fs = kn1d_lite_flux_matched(x, 2, Ti, Te, n, vxi, target; fSH_source=fSH, kw...)
    @test fs.converged
    @test isapprox(fs.result.GammaxH[1], target; rtol=2e-3)
    @test fs.incident_flux > fo.incident_flux   # source atoms escaping at x[1] must be made up
end

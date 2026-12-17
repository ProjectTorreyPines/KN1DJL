# Retired UEDGE → KN1D initialization methods

KN1DJl now has **one** way to start KN1D from a UEDGE solution: the **wall-launched hybrid** in `test/UEDGE/uedge_kn1d_hybrid.jl`. This folder keeps everything it replaced, moved here verbatim so it can be read or revived. None of it is loaded by the package or the tests. Some files `include` each other with the paths they had in `test/UEDGE/`, so copy them back there before running them.

All scores are medians over the core chords of UEDGE state 1 / state 2. They are `log10_rms_error` of KN1D vs UEDGE along each chord (0.06 ≈ 15% typical mismatch, 0.25 ≈ 80%), computed with `truncate=1e-4` unless noted. UEDGE's own neutrals are not ground truth inside the LCFS (see "Why the wall launch" below), so a low error here means agreement with UEDGE, not correctness.

## Why the wall launch won

- UEDGE's fluid atoms have Knudsen number ~1–5 across the whole main-chamber SOL and ~30 at the LCFS. Its n_a and T_a at the LCFS are therefore not a trustworthy boundary condition.
- UEDGE's plasma and particle sources (wall recycling flux, poloidal atom source) are trustworthy.
- Launching at the wall uses only those. KN1D then *predicts* n_H, the LCFS flux and core fueling. On state 1 it reproduces UEDGE's LCFS density (KN1D/UEDGE ≈ 1.0) while carrying 1.6× more flux into the core, which explained the "40% LCFS deficit" every LCFS-launched method showed.

## Retired methods

| Method | Where it lived (now in `history/`) | What it did | Last score, n_H (state 1 / 2) | Why retired |
|---|---|---|---|---|
| Classic 3 eV beam | `uedge/kn1d_uedge_solver.jl` (`energies_eV=[3.0]`) | Mono-energetic 3 eV atoms at the LCFS with density n_a | 0.51 / 0.55 | Not physical; worst agreement |
| `incident_boundary = :density`, `:flux`, `:face_flux` | `uedge/uedge_kn1d_mesh.jl` (`_incident_n0_from_uedge_boundary`) | Half-Maxwellian at the LCFS normalized to n_a, or to a flux-derived density | — | Superseded by `:moment_flux`; `:face_flux` averaged a face quantity and `vxi` was not sign-flipped |
| **Method A** (`:moment_flux`) | same, driven by `run_uedge_kn1d_lite_chords` | Half-Maxwellian at UEDGE T_a with n₀ = Γ_net / √(T/2πm) | 0.230 / 0.148 | Two cancelling errors: a factor 2 (a half-Maxwellian of density n₀ carries 2n₀√(T/2πm)) and treating net flux as one-way. It injected 1.6–1.7× UEDGE's net flux, and 13–32% leaked out the open core end |
| Source-calibrated | `uedge/plot_uedge_kn1d_results.jl` (`run_source_calibrated_uedge_kn1d_lite_chords`, `incident_n0_scale`) | Rescaled n₀ until KN1D's ionization matched UEDGE's | — | A fitting knob, not a prediction |
| Two-stage GaugeH2 | `uedge/plot_full_kn1d_boundary_calibration.jl` | Full kn1d (H₂ + H) across the SOL with GaugeH2 tuned to UEDGE's n_a at the LCFS, then kn1d_lite inside | 0.389 / 0.177 | Molecular source tuned to match a fluid density; UEDGE here has no molecules |
| Method B, whole-domain GaugeH2 | `uedge/full_domain_sweep.jl`, results in `uedge/results/full_domain_sweep_results.csv` | One full kn1d run per chord, GaugeH2 tuned over the whole domain | 0.344 / 0.223 | Same tuning problem; worse than A |
| Single extended full-kn1d run | `uedge/full_core_sweep.jl`, results in `uedge/results/full_core_sweep_results.csv` | Full kn1d from the SOL deep into the core | see CSV | Same tuning problem. These sweeps also used `truncate=1e-2, max_gen=15`, which loses ~20% of atoms |
| Poloidally coupled chords | `uedge/kn1d_uedge_solver.jl` (`run_uedge_kn1d_lite_chords_coupled`), `uedge/uedge_kn1d_mesh.jl` (`finite_volume_poloidal_correction`) | Poloidal diffusion between neighbouring chords as an extra loss/gain | no change | The poloidal term is ~0.3% of the local source even at D = 1000 m²/s. The real poloidal effect is the divertor source in the SOL, which the hybrid now takes from UEDGE |
| FUSE core extension | `uedge/uedge_kn1d_mesh.jl` (`uedge_fuse_*`, `fuse_rho_tor_profiles`), `uedge/kn1d_uedge_solver.jl` (`*_fuse_*`) | Extend LCFS-launched chords into the core with FUSE ρ_tor profiles | — | Tied to LCFS-launched chords. **Port target:** the hybrid currently extrapolates the core plasma 10 cm (`extension=:gradient`); real core profiles should replace that |
| LCFS flux-matched, reflecting core | `uedge/kn1d_uedge_solver.jl` (`run_uedge_kn1d_lite_chords_flux_matched`), `src/kn1d_lite_reflecting_core.jl` | Half-Maxwellian at the LCFS, normalized so KN1D's net flux equals UEDGE's, with a mirror-and-fold reflecting inner wall | 0.159 / 0.062 | Agrees best with UEDGE but takes UEDGE's fluid LCFS flux as given. On state 1 that forces n_H(LCFS) to 0.40× UEDGE |

## Diagnostics and scripts kept for reference

- `uedge/compare_uedge_kn1d_rates.jl` (+ `ehr2.dat`) showed that UEDGE's ionization matches KN1D's `collrad` rate (KN1D's `janev` is 10–15% lower). That's why the default config uses `collrad`.
- `uedge/investigate_temperature_smoothness.jl` and the `plot_*` scripts produced figures for the methods above. Their outputs are in `uedge/results/` (CSV) or were deleted (PNG). Every PNG is still in git history.
- `uedge/uedge_runtests_retired.jl` holds the tests for the retired code.

## Old → new names

| Retired | Replacement |
|---|---|
| `uedge_wall_to_core_chord` | `build_hybrid_chord` |
| `run_uedge_kn1d_lite_wall_launch` | `run_hybrid_chord` |
| `run_uedge_kn1d_lite_chords*` | `run_uedge_kn1d_hybrid` |
| `_core_poloidal_indices` (dropped the last core cell) | `core_poloidal_indices` (all of `ixpt1+1 : ixpt2`) |
| `kn1d_lite_flux_matched(...; core_boundary=:reflect)` | open boundary only; reflecting code in `src/kn1d_lite_reflecting_core.jl` |

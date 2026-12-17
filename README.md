# KN1DJl

KN1DJl is a Julia port of **KN1D**, the 1D-space, 2D-velocity kinetic transport code for atomic and molecular hydrogen in an ionizing plasma. It also adds tools to couple KN1D to **UEDGE** edge-plasma solutions.

## Acknowledgements and provenance

KN1DJl is a derivative work. Please credit the upstream codes it builds on:

- **KN1D** was written by **B. LaBombard** (MIT Plasma Science and Fusion Center) in IDL. The algorithm is described in:
  > B. LaBombard, *KN1D: A 1-D Space, 2-D Velocity, Kinetic Transport Algorithm for Atomic and Molecular Hydrogen in an Ionizing Plasma*, MIT PSFC Research Report PSFC/RR-01-3 (2001).
  > [library.psfc.mit.edu/catalog/reports/2000/01rr/01rr003/01rr003_full.pdf](https://library.psfc.mit.edu/catalog/reports/2000/01rr/01rr003/01rr003_full.pdf)
- **KN1DPy**, the Python translation of KN1D, was developed in the **W&M plasma group** (William & Mary). It was written by **Nicholas Brown** and is maintained by **Jamie Dunsmore** (MIT).
  > [github.com/W-M-plasma-group/KN1DPy](https://github.com/W-M-plasma-group/KN1DPy)

KN1DJl was translated from KN1DPy and is checked against it: the test suite runs KN1DPy side by side and compares results. The physics, algorithms, rate coefficients and the bundled Johnson–Hinnov and Janev data all come from KN1D and KN1DPy. The bundled ADAS files (`src/rates/adas/acd12_h.dat`, `scd12_h.dat`) are from [OPEN-ADAS](https://open.adas.ac.uk/) and are subject to its terms of use. KN1DJl was developed inside the KN1DPy repository (under `KN1DJl/`) and moved here with its history intact.

This repository is not affiliated with or endorsed by the W&M plasma group or MIT PSFC. Report bugs in KN1DJl here, not upstream.

## What's included

| Area | Entry points |
|---|---|
| Full KN1D (atoms + molecules) | `kn1d` |
| Atoms only, with a boundary at a given surface | `kn1d_lite`, `prepare_kn1d_lite`, `run_kn1d_lite` |
| Flux-normalized boundary condition | `kn1d_lite(...; incident_flux=Γ⁺)` |
| Net-flux matching (iterates the incident flux to a target net flux) | `kn1d_lite_flux_matched` |
| Building blocks | `KineticMesh`, `KineticH`, `KineticH2`, `create_shifted_maxwellian`, rate functions |

## FUSE

A [FUSE](https://github.com/ProjectTorreyPines/FUSE.jl) actor for KN1D_lite, `ActorKN1DLiteFueling`, is being added to FUSE (`ActorSources.neutral_model = :KN1Dlite`). FUSE has no scrape-off-layer profiles, so the actor launches atoms at the separatrix with a user-set density and energy.

## UEDGE → KN1D hybrid

`test/UEDGE/` couples KN1D to a UEDGE solution. Each core poloidal index gets a radial chord. It runs from UEDGE's outer grid boundary (x = 0), through the SOL and the LCFS, and 10 cm past UEDGE's inner boundary.

UEDGE supplies:
- the plasma along the whole chord;
- the atom source: the net atom flux through a SOL surface;
- the poloidal atom source in the SOL (atoms arriving from the divertor).

KN1D transports the neutrals kinetically along the chord. No UEDGE neutral quantity at or inside the LCFS is used, so n_H, the LCFS flux and core fueling are KN1D predictions.

Two solvers are available:
- **Full KN1D (default, `solver=:full`)**: molecules and atoms. Geometry follows J. Dunsmore's DIII-D setup: a limiter 2/3 of the way from the separatrix to x = 0, connection length π q95 R0 in the limiter shadow (q95 and R0 from an EFIT g-file) and infinite elsewhere. `GaugeH2` is calibrated so KN1D's net hydrogen flux at the limiter equals UEDGE's net atom flux through that surface. UEDGE's poloidal source is applied only inward of the limiter.
- **KN1D_lite wall launch (`solver=:lite`)**: atoms only, launched at x = 0 with UEDGE's net wall atom flux (see `wall_launch` below).

UEDGE state files are not distributed with this repository. Put them in `test/UEDGE/` (the tests look for `uedge_state.h5`, `uedge_state_2.h5` and `uedge_state_3.h5` and skip the UEDGE tests otherwise), along with the EFIT g-file named by `HYBRID_GFILE`.

```bash
julia --project=. test/UEDGE/run_uedge_kn1d_hybrid.jl uedge_state_3.h5 [outdir] [--lite] [--workers N]
```

`--workers N` runs chords and spot checks on N worker processes (full KN1D takes 2–5 minutes per chord).

That writes per-chord metrics, spot checks, a summary and three figures to `test/UEDGE/results/<state>/`.

For many discharges with identical settings:

```bash
julia --project=. test/UEDGE/run_uedge_kn1d_batch.jl path/to/states/ [more.h5 ...] [--out DIR] [--no-figures] [--lite] [--workers N]
```

This writes the per-discharge outputs, plus:
- `batch_table.csv`: one row per discharge, with medians over trusted chords, the separatrix plasma, a numerics flag and the boundary-condition spreads.
- `batch_chords.csv` and `batch_checks.csv`: every chord and every spot check.
- `batch_metadata.txt`: git commit and tree state, Julia version, KN1D config, hybrid defaults, input hashes, and the UEDGE settings found in each file.

Run it from a clean commit so the results can be reproduced. Use only discharges with `numerics_ok = true` and enough trusted chords. Exported states should include `istgcon`, `rtg2ti`, `tgas`, `isupgon`, `isngon`, `ishymol`, `flalfgx`, `flalfgy`, `isngcore`, `albedoc`, `recycw`, `recycp` and `matwso`. The batch records them, or marks them MISSING. With `ishymol = 1`, part of the wall flux is molecular, and the atom-only wall launch under-counts it.

Coupling details:
- The SOL source closes UEDGE's atom balance on the chord in KN1D's slab geometry: S_pol = dΓ/dx + S_ion − S_rec. KN1D computes its own recombination, so UEDGE's is subtracted. Flux-tube convergence is folded into S_pol; its size is reported as `geom_share`. The convergence inside the LCFS, which a slab cannot represent, is reported as `core_area_ratio`.
- S_pol is injected cell-conservatively: the kinetic mesh gets each UEDGE cell's integral, and nothing leaks across the LCFS.
- n_e sets the mesh and the electron-impact rates. UEDGE's n_i feeds charge exchange, H–P elastic and recombination (`kn1d_lite(...; ni=...)`).
- (`solver=:lite`) `wall_launch` selects the incident wall distribution. The default is `:mixed` for a graphite wall such as DIII-D's: 40% of the flux is reflected atoms at 0.5 T_i, and the rest are 3 eV Franck–Condon atoms. The reflection fraction is TRIM's R_N for D on C (Eckstein, IPP 9/132) at main-chamber energies, and the 0.5 T_i follows from R_E/R_N ≈ 0.5. The other options are `:uedge_ta`, `:ti` and `:franck_condon`. UEDGE's `ta` is not a solved atom temperature: with `istgcon = 0`, UEDGE sets `tg = rtg2ti × ti` (manual Sec. 11.2), and the bundled states have `ta = 0.5 ti` exactly. The spot checks vary the reflection fraction from 0.25 to 0.55 and try each other launch.
- Each chord gets `core_fueling`, `penetration_depth_m` and `sion_peak_ratio` (with UEDGE equivalents), plus a `trusted` flag. A chord is untrusted when the poloidal source share exceeds 0.5 (X-point chords, where a radial chord is a poor model) or the geometric share exceeds 0.2.
- Hybrid runs use `test/UEDGE/hybrid_config.json`: the package defaults with a 3× finer spatial mesh (`grid_fctr` 0.1) and a finer velocity mesh (`kinetic_h` `mesh_size` 20, `kinetic_h2` 15). Integrated results change by under 1% on further spatial refinement. The velocity mesh matters more: at the package default `mesh_size` 10, core fueling, the LCFS flux and n_H(LCFS) were off by 10–18%; 20 is within a few percent of 30 (`scan_velocity_mesh.jl`).
- The poloidal SOL source is injected at UEDGE's `ta` by default (`pol_source_temperature=:uedge_ta`), or at T_i with `:ti`. Each spot check includes a row with the source at T_i.
- `hybrid_chord_checks` re-runs representative chords with a 3× finer mesh, a 10× tighter `truncate` and the poloidal source at T_i, plus, for full KN1D, the limiter halfway and the shadow connection length ×0.5 and ×2, or, for KN1D_lite, each wall launch. The driver writes these to `<state>_checks.csv` and flags discharges whose numerics move by more than 5%.

| File | Contents |
|---|---|
| `uedge_state.jl` | `load_uedge_state`, `core_poloidal_indices` |
| `uedge_kn1d_hybrid.jl` | `build_hybrid_chord`, `run_hybrid_chord_full`, `run_hybrid_chord`, `run_uedge_kn1d_hybrid`, `hybrid_chord_metrics`, `hybrid_chord_checks`, `representative_chords` |
| `efit_gfile.jl` | minimal EFIT g-file reader (q profile, boundary, limiter) |
| `scan_velocity_mesh.jl`, `full_kn1d_omp.jl` | velocity-mesh convergence scan; full KN1D vs KN1D_lite on one chord |
| `plot_uedge_kn1d_hybrid.jl` | unrolled near-LCFS maps, radial profiles, poloidal summary |
| `run_uedge_kn1d_hybrid.jl` | single-discharge driver (`run_hybrid_state`) |
| `run_uedge_kn1d_batch.jl` | multi-discharge driver |

Earlier initialization methods (LCFS-launched beams and Maxwellians, GaugeH2 calibration, flux matching with a reflecting core, poloidal coupling, FUSE extension) are retired to `history/`. `history/HISTORY.md` explains each one, why it was retired and its last scores.

## Installation

```julia
julia> ]
pkg> activate /path/to/KN1DJl
pkg> instantiate
```

```julia
using KN1DJl
r = kn1d_lite(x, 2, Ti, Te, n, vxi, 0.0; incident_flux=1e20, boundary_temperature_eV=3.0)
```

The default configuration is `config.json`. Pass `config_path=` to use another, for example to choose `ion_rate` (`"collrad"`, `"janev"` or `"jh"`).

## Tests

```julia
pkg> test
```

The Python parity tests import KN1DPy. They look for a KN1DPy checkout:

- at the path in the `KN1DPY_ROOT` environment variable, or
- by default, next to this repository (`../KN1DPy`).

They use `$KN1DPY_ROOT/.venv/bin/python` if it exists. Otherwise they use `python3`, or `KN1DJL_PYTHON` if set. The DIII-D tests read `examples/DIII-D/` from the same checkout.

## Numerical notes

- **Use `truncate=1e-4`.** At `truncate=1e-2`, the charge-exchange generation series is cut short and loses about 20% of atoms, so net flux and integrated ionization stop balancing. Cost is about the same.
- **Velocity mesh.** n_H at the boundary can shift by about 15% between `mesh_size` 10 and 20. Check convergence for quantitative work.

## Citing

If you use KN1DJl, please cite LaBombard (2001) and KN1DPy as well as this repository. See `CITATION.cff`.

## License

KN1DJl is released under the GNU Lesser General Public License v2.1 (see `LICENSE`), as agreed with the KN1DPy group.

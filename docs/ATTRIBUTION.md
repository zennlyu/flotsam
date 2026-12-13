# Attribution and technical lineage

> Flotsam borrows from several open-source projects under different licences.
> This table records exactly what was borrowed and how, so that licence
> boundaries stay auditable. If you reuse part of this repository, this file
> tells you which upstream terms may apply.

## Upstream code and ideas

| Project | Licence | What Flotsam takes | How |
|---|---|---|---|
| [ADVECT V1.0](https://github.com/TheOceanCleanupAlgorithms/ADVECTOR) | MIT | 2-D/3-D OpenCL kernels, data formats, examples | vendored upstream (`ADVECTOR/`), kept in pre-existing positions |
| [Parcels](https://github.com/Parcels-code/Parcels) | MIT | independent cross-validation oracle | separate dependency; `oracle_crossval.py` builds a Parcels `FieldSet` from the same grid arrays and compares endpoints (no Parcels code copied into this repository) |
| [plasticparcels](https://github.com/Parcels-code/plasticparcels) | MIT | wind-slippage kernel (`WindageDrift` Leeway form) **ported** as opt-in `wind_slip_form="leeway"` in the NumPy kernel; Stokes/biofouling remain reference reading | direct port with attribution (MIT); vertical-only processes are out of scope for a 2-D surface kernel |
| [OpenDrift](https://github.com/OpenDrift/OpenDrift) | **GPL-2.0** | two ideas only: tabularised Stokes drift from wind; Leeway object-class taxonomy | **no code reused** — reimplemented from the published method as a closed-form PM approximation (`flotsam_pipeline/stokes_fallback.py`) and literature-value class priors (`flotsam_pipeline/particle_classes.py`) |
| PyGNOME | CC0 | spill-forecasting architecture reference | ideas only |
| Delft3D / SCHISM / FVCOM | AGPL/mixed | estuary-scale hydrodynamics | external engines only — exchange NetCDF files across a process boundary, never linked or vendored |

## Data and forcing sources

| Source | Use | Distribution |
|---|---|---|
| HYCOM GLBy0.08 (1/12°) | operational currents | fetched at run time; not redistributed here |
| ERA5 via Open-Meteo archive/forecast | wind | fetched at run time; not redistributed here |
| Open-Meteo Marine | Stokes-drift proxy | fetched at run time; not redistributed here |
| ECCO / GLORYS | offline and upstream examples | fetched at run time; the repository ships a synthetic sample field instead |
| NOAA/AOML Global Drifter Program | validation truth (75 drifters) | fetched via ERDDAP; the derived scores and report are committed |
| OSPAR ODIMS beach-litter monitoring | validation truth (12 beaches) | aggregate counts quoted in the report; raw data belongs to OSPAR |

## Scientific references behind constants

Windage priors in `particle_classes.py` cite public literature values: Allen &
Plourde 1999 (USCG leeway database), Breivik et al. 2011 (leeway method), and
Novelli et al. 2017 (measured windage of floating plastic items). The
Stokes-from-wind fallback ratio (about 1.4 %) sits inside the band reported by
Rascle & Ardhuin (2013). All borrowed constants are declared with ranges and
provenance in code and remain engineering priors — GDP drifters are not
plastic. See [VALIDATION.md](VALIDATION.md) and
[TECHNICAL_ROUTE.md](TECHNICAL_ROUTE.md) for what has and has not been closed
against observations.

## Lineage and credits

Flotsam builds on [ADVECT V1.0](https://github.com/TheOceanCleanupAlgorithms/ADVECTOR)
by Doug Klink / The Ocean Cleanup Algorithms. The upstream model, its OpenCL
kernels, and its documentation are © 2021 Boyan Slat, MIT licensed. Flotsam's
additions (NumPy kernel, web surfaces, agentic pipeline, docs) are released
under the same MIT licence.

If you use this software in academic work, cite it via
[CITATION.cff](../CITATION.cff).

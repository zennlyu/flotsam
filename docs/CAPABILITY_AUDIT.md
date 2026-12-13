# Capability audit (2026-10-08)

> English version. 中文原文: [CAPABILITY_AUDIT_zh.md](CAPABILITY_AUDIT_zh.md)
>
> This file answers one question: for each capability in the repository, what level is it at right now.
> Where the score numbers come from: [VALIDATION.md](VALIDATION.md); what comes next: [TECHNICAL_ROUTE.md](TECHNICAL_ROUTE.md).

## Levels

| Level | Meaning |
|---|---|
| A matched against observations | Compared with real observations, with a report left behind, and the result is positive |
| B implementation checked | Compared with analytic solutions or another independent implementation. It says the code computes correctly; it does not say the physics is right |
| C runnable, has unit tests | There is code and unit tests, it runs, and it has not been compared with any observation |
| D compared, result negative | Compared with observations, with no skill |
| — does not exist | The repository does not have this capability |

## Test baseline

What this audit actually ran: `pytest tests/ --ignore=tests/src`, Python 3.12, about 5 minutes.

- Before the audit: 1220 passed, 4 failed, 2 skipped.
- None of the 4 failures was a physics problem: 3 were guarding an internal document that had already been deleted (`docs/ITERATION_STATE.md`), and 1 required the landing page to contain the string `MISSION CONSOLE`, which the previous two commits had removed.
- After the audit: the test file guarding the deleted document was deleted, and the landing page has that string back. 96 console-related checks pass; 400-plus front-end logic assertions pass, and are now wired into CI (they were not in CI before).

## Ocean: drift forecasting

| Capability | Level | Basis |
|---|---|---|
| Numerical correctness of the 2D NumPy kernel | B | All 6 analytic solutions pass; 25–120 m different from Parcels 3.1.4 over 12 h, converging at second order with the time step; under 1 m different from OpenDrift on synthetic fields |
| Open-ocean and shelf 24 h drift | A (weak) | 75 NOAA GDP drifters × HYCOM: median skill 0.225, 59% better than "no motion". Positive in the Kuroshio, the Gulf Stream and the North Atlantic; negative in the California Current |
| 48 h drift | A (weaker) | Gulf Stream 0.131, US East Coast shelf 0.082 |
| 72 h and beyond | D | Median skill is about 0 in the two seas with the largest samples |
| Nearshore drift at the 9 registered estuaries | C, except the shelf inside the Pearl River box | Pearl River registry box, 24 h: 11 GDP drifters, median skill 0.076, 6/11 better than staying in place, origins 116–282 km from the source. Yangtze mouth, 1 case: an eastern-edge origin has skill −0.020 (244 km from the Yangtze mouth); an origin 49 km off the Subei mouth has skill 0.302. The other 7 estuaries, and the river mouths, still have no score that could be called a campaign. See `pipeline_output/pearl_gdp_skill_2026-10-20.md`, `pipeline_output/yangtze_gdp_skill_2026-10-20.md` |
| Windage coefficient for plastic | C | Uses the literature prior. The only experimental constraint comes from drogued drifters, and the conclusion is that the wind-drift term makes drifter skill worse. That cannot be carried over to plastic |
| Stokes drift, river-runoff modulation | C | Implemented, with unit tests. Runoff only modulates release strength and timing; it is not river-channel transport |
| 3D transport (upstream OpenCL) | C | The upstream code is kept as-is; this repository adds no new verification |
| FVCOM / SCHISM / GLORYS ingestion | C | FVCOM has one ingestion smoke test on real data; SCHISM has only been tested on synthetic fields; GLORYS is wired into the command line |

## Ocean: beaching

| Capability | Level | Basis |
|---|---|---|
| Probabilistic beaching parameterisation (mass-conserving) | C | Mass conservation has unit tests |
| Spatial ordering of beaching locations | D | 12 OSPAR beaches in the Southern North Sea: Spearman ρ between −0.11 and −0.48, none significant; consistent across three random seeds and both summer and winter |

## Software closed loop

| Capability | Level | Basis |
|---|---|---|
| Forecast → survey planning → assimilation → report → intercept-point advice, run end to end | C | Run end to end at the Yangtze mouth on real HYCOM + ERA5 |
| Bayesian assimilation converges to the truth | C (self-consistent) | The "truth" is sampled from the model's own prior. It proves the assimilator is mathematically self-consistent and resistant to 15% false alarms; it does not prove it can find real plastic on the sea surface |
| Survey route planning (EIG cell selection, VRP routing) | C | Only flown in `DroneSimulator` |
| Intercept-site siting | C | It is "where a confirmed blob will be N hours downstream". No cost model, and no comparison with any real interception operation |
| Reverse tracking and source attribution | C | Round-trip consistency has unit tests. No real case with a known source |
| Source cone × AIS intersection | C | Only tested on synthetic vessel tracks |
| Observation-file ingestion (`flotsam.observations/v1`) | C | The contract reads and writes as a pair. No real survey data file has yet gone through the whole path |

## Long-horizon statistics

Ten analyses — seasonal fate, multi-year climatology, ensemble variance decomposition, trend scenarios, return-period risk, transport entropy — are all **C**. They are scenario statistics run on climatological or reanalysis flow fields, with unit tests for the analytic shapes; none of them has been compared with observations.

## Land and rivers

| Capability | Level |
|---|---|
| Initiation and movement of plastic on land (wind, slope, surface friction, runoff) | — |
| In-channel transport and retention (vegetation, banks, floodplains) | — |
| Siting of in-channel interception devices | — |

The repository nominally covers "rivers", but in practice has only two things: literature values for estuary-to-ocean flux, and a linear reservoir that modulates estuary release strength by precipitation. The two segments — litter from street to channel, and from channel to estuary — currently have not one line of code. For the route, see the "Extension direction" section of [TECHNICAL_ROUTE.md](TECHNICAL_ROUTE.md).

## Problems found during the audit and already fixed

1. **The console did not open the latest forecast by default.** The run list was sorted by directory name, and directory names start with the region key, so the Yellow River mouth (`yellow_*`) always came first. Changed to sort by generation time.
2. **Several forecasts from the same day looked identical in the dropdown.** Labels only went down to the date. They now include hours and minutes.
3. **The probability field was drawn as a few solid circles.** One circle of minimum radius 22 pixels was drawn per grid cell, so a sparse field looked like two or three big dots and the shape could not be read. Changed to a densified smoothed colour field with contour lines, aligned to the base map in Mercator projection.
4. **The console listened on every network interface and had no login.** It can start pipeline subprocesses and write archives. The default is now to listen only on `127.0.0.1`; in containers the environment variable `FLOTSAM_HOST` opens it up.
5. **The landing page loaded Google Fonts.** That contradicted the "runs with no network" claim, and also handed visitors' IP addresses to a third party. Changed to system fonts.
6. **4 failing tests** (see above).
7. **Front-end logic tests were not in CI.** Now added to CI.

## What still has to be handled before open-sourcing

Sorted by blocking severity.

**Must be decided first**

1. **Name.** The install package name is `ADVECTOR` 0.1.0, the product is called Flotsam, and the pipeline version is 0.2.0. `flotsam` is already taken on PyPI. The name, package name and version number have to be merged into one.
2. **Base map.** The console uses Esri online tiles. With no network the map is left with only the probability field and no coastline; Esri's terms of use are also not suitable as a default dependency for an open-source project. Should switch to Natural Earth coastline vectors distributed with the repository (public domain), with online tiles as an option.
3. **Version-controlled files rewritten by every run.** 6 "latest" artifacts under the root of `pipeline_output/` are in git, so anyone who clicks "new forecast" once leaves the working tree dirty. Should be untracked, or the sample run moved to a read-only `examples/`.

**Should be handled**

4. `CHANGELOG.md` is 171 KB, an internal iteration logbook full of codenames like `Wave CA6` that outsiders cannot understand. Externally it should be replaced with short per-version changelogs.
5. ~~56 test files were named `test_wave_xx.py`, and `test_pipeline.py` alone was 576 KB.~~ **Handled**: the tests have been split by domain into 9 files (plus `pipeline_helpers.py`), and the 56 wave-number file names have been changed to domain names (such as `test_twin_pin_determinism.py`).
6. The kernel and wind-field modules in `web_demo/` are two copies of those in `flotsam_pipeline/`. The contents are the same right now, but forgetting the other copy when you change one is only a matter of time. Keep one.
7. The English README is 827 lines. The landing page should say, within one screen, what it is, how to run it and how far it can be trusted; the rest moves to `docs/`.
8. Numbers such as "estimated item count" in the console have no unit explanation and no uncertainty interval.

**Just so you know**

9. In the 48-hour forecast, the centroid of the probability blob moves only 1–6 km (archived runs for the Yangtze mouth and the Rhine mouth). The cause is that the release source keeps releasing throughout the window, so the probability peak always hugs the source. This is not a bug, but it means the current "forecast animation" mostly shows where the source is. A pulse release (a single accidental loss) is the scenario that shows the value of drift prediction better, and is worth making a first-class capability.

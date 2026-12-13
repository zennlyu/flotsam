# Validated seas and datasets

> English version. 中文原文: [VALIDATION_zh.md](VALIDATION_zh.md)
>
> Numbers come from reports committed to this repository; each report's generation date is at its head.
> This file records only comparisons that **have been run and left a report**. A sea without a report is not counted as validated.

The nine estuaries in the registry (Yangtze, Pearl, Yellow River, Mekong, Ganges, Mississippi, Nile, Amazon, Rhine) are demo configurations. The Pearl River registry box has a shelf-drifter skill score; see section 7. The Yangtze registry box has a one-drifter case study; see section 8. Near the river mouths, and in the other seven estuaries, there is still no drifter skill score.

## 1. Open ocean and shelf: 24-hour drift skill

| Item | Content |
|---|---|
| Region | Kuroshio Extension, Gulf Stream, North Atlantic Drift, Agulhas Current, California Current, US East Coast shelf |
| Observations | NOAA AOML GDP drifters, fetched via ERDDAP, n=75 |
| Currents | HYCOM GLBy0.08 (1/12°) historical analysis |
| Duration | Mostly 24 h; the same drifters were also scored at 48 h and 72 h |
| Metric | skill = 1 − separation distance / actual drift distance. 0 equals predicting no motion at all; 1 is perfect |
| Report | `pipeline_output/validation_campaign_report.md` |

Pure currents, 24 h:

| Region | n | Median skill | Skill > 0 |
|---|---|---|---|
| Kuroshio Extension | 4 | 0.558 | 100% |
| US East Coast shelf | 11 | 0.313 | 73% |
| Gulf Stream | 29 | 0.277 | 66% |
| North Atlantic Drift | 13 | 0.247 | 54% |
| Agulhas Current | 3 | 0.071 | 67% |
| California Current | 15 | −0.273 | 27% |
| All | 75 | 0.225 | 59% |

![Validation skill by region and lead time](assets/fig_validation.png)

*Median drift skill by region and lead time (24/48/72 h); the California Current stays negative at every lead time, the two largest samples fall to about zero by 72 h, and the Kuroshio Extension row is only n=4.*

The mean skill over all drifters is −0.554. Near-stationary drifters pull the mean extremely negative, so the median is what is quoted externally.

With 2% windage added, global median skill drops from 0.225 to 0.006. For this drogued drifter set, the wind-drift term is a drag.

Lead time (pure currents, median skill):

| Region | 24 h | 48 h | 72 h | n |
|---|---|---|---|---|
| Gulf Stream | 0.277 | 0.131 | −0.078 | 29 |
| US East Coast shelf | 0.313 | 0.082 | −0.016 | 11 |
| Kuroshio Extension | 0.558 | 0.639 | 0.681 | 4 |

Skill is close to 0 by 72 h in the two largest samples. The Kuroshio is still positive at 72 h, but with only 4 drifters. The reliable planning window is written as **24–48 h**, not the 72 h used in the demo.

## 2. Windage sensitivity and drogue status

The same 75 drifters, with wind from ERA5 (Open-Meteo) and windage at 0 / 0.5 / 1 / 2 / 3 / 5%. Report: `pipeline_output/windage_sweep_report.md`.

In five of the six regions the skill-optimal windage level is 0%. The North Atlantic Drift is optimal at 1% (median 0.317). Globally, median skill drops to about zero from 2% upward.

![Windage sensitivity sweep](assets/fig_windage.png)

*Median skill against windage (0–5%) for the six regions; five of them peak at 0% (the North Atlantic Drift peaks at 1%), skill falls from there, and global median skill is about zero from 2% upward — windage does not help this drogued-drifter set.*

Drogue on vs drogue off (GDP's own natural control, 13 time windows, ERA5): drogue on n=54, drogue off n=157. The Mann-Whitney p is ≥ 0.069 at every windage level; the two groups are not separated. Report: `pipeline_output/drogue_windage_report.md`.

This experiment constrains **drifters**, not plastic. The windage values from the plastic literature (about 0.5–5%) have not been closed with same-site deployment data.

## 3. Beaching vs beach litter

| Item | Content |
|---|---|
| Region | Southern North Sea (3. Southern North Sea), about 3.5–8.5°E, 51.2–55.3°N |
| Observations | OSPAR ODIMS beach-litter monitoring, 2024, 12 beaches, plastic items/100 m |
| Currents | HYCOM GLBy0.08 historical analysis |
| Reports | `pipeline_output/beaching_validation_report.md`, `pipeline_output/estuary_beaching_report.md`, `pipeline_output/onshore_sweep_report.md` |

Uniform offshore release, 336 h: Spearman ρ = −0.113 (n=12, p=0.727). All three random seeds sit near zero and are not significant.

Estuary point sources, summer and winter: ρ = −0.483 (p=0.112) and −0.458 (p=0.135), not significant.

In the constant onshore-speed sweep, the highest cell is ρ = +0.175 (p=0.586). Picking the largest correlation after the sweep makes this cell a hypothesis, not a confirmed result.

Conclusion: with the current sources and a 14-day window, the model cannot rank the litter stock of these 12 beaches. The OSPAR counts include local littering and historical accumulation; the comparison is about spatial ordering, not beached item counts.

![Beaching prediction vs OSPAR observations](assets/fig_beaching.png)

*Model beached-particle counts against OSPAR plastic items/100 m for the 12 Southern North Sea beaches; the rank correlation is negative and not significant (Spearman ρ = −0.113, n=12, p=0.727), so the observed ordering is not reproduced.*

## 4. Yangtze Estuary: software closed loop on real forcing

The Yangtze Estuary–Hangzhou Bay box (`yangtze` in `regions.py`, 121–125°E, 29.5–33°N) has been run end-to-end on HYCOM 1/12° and ERA5: prediction → simulated survey → assimilation → report → intercept-siting advice.

False-alarm stress test (`pipeline_output/false_alarm_real.md`): one 24 h window on 2026-08-25, with 15% false detections injected. Ground truth is sampled from the prior probability field, **not** from surface-plastic observations. What it tests is whether assimilation, on real currents and winds, turns false alarms into recovery zones.

## 5. Kernel implementation comparisons (not physical skill)

| Comparison | Data | Result | Report |
|---|---|---|---|
| 6 analytic cases | Uniform flow, circular flow, pure diffusion, windage drift, Stokes drift, batched release | 6/6 pass | `pipeline_output/benchmark_scorecard.md` |
| Parcels 3.1.4 | Synthetic shear and sinusoidal fields, 12 h, 50 particles | Median separation about 0.025–0.12 km, shrinking as the time step shrinks | `pipeline_output/oracle_crossval_report.md` |
| OpenDrift 1.14.10 | The same synthetic fields; plus a coastal field with land NaN | Median separation 0.0003–0.0005 km on the synthetic fields; about 2.21 km on the coastal field (the two sides use different coastal algorithms — about half a cell) | `pipeline_output/opendrift_crossval_report.md` |

OpenDrift is GPL-2.0 and is only invoked as a separate process outside the repository; it does not enter this package.

## 6. Current-field ingestion, not yet skill-scored

NOAA CO-OPS FVCOM NGOFS2 (northern Gulf of Mexico) was read in via THREDDS and advected on: grid coverage about 83%, mean surface speed 0.18 m/s, 6 h drift about 4.3 km, exit code 0. This is an ingestion smoke test, not drifter skill.

The SCHISM parser has only been tested on synthetic fields; there is not yet a public real output file.

CMEMS GLORYS is available as `--currents glorys` (a Copernicus account is required). `crosssource_loop.py` uses GLORYS as "truth" and HYCOM as the forecast, so what it compares is the disagreement between two models, not observations.

ECCO is used for the upstream examples and the offline sample path; it is not in the 75-drifter campaign above.

## 7. Pearl River registry box: 24-hour shelf drift

| Item | Content |
|---|---|
| Region | Pearl River registry box, 112.5–116°E, 20.5–23.5°N |
| Observations | NOAA AOML GDP 6-hour QC, 2019-10 to 2024-03, n=11. At least 20 fixes inside the box, and one continuous track with gaps ≤12 h and duration ≥24 h |
| Currents | HYCOM GLBy0.08/expt_93.0 surface analysis, a separate 36 h subset around each forecast start, per drifter |
| Configuration | Pure currents, windage = 0. The kernel, time step, and skill definition are the same as the 75-drifter campaign in section 1 |
| Report | `pipeline_output/pearl_gdp_skill_2026-10-20.md` |

The 24 h forecast is computed from the **first in-box fix** of that continuous track. These 11 origins are 116–282 km from the nearest registered release source, hugging the edge of the registry box — not the Pearl River mouth or Modaomen.

| Metric | Value |
|---|---|
| Median skill | 0.076 |
| Mean skill | −0.182 |
| Skill > 0 | 6/11 |
| Median separation / median actual drift | 19.7 km / 24.4 km |

The median is what is quoted externally. The mean is pulled down by one nearly stationary drifter (actual drift 3.9 km, skill −2.846).

Among the same drifters, restarting from the fix that is "closest to a registered source and still has 24 h remaining after it" gives median skill 0.479, but the median distance of these closest fixes is still 126 km. Five are within 100 km, with median skill 0.363. One is within 50 km (48 km off Modaomen, 2024-03-25), with skill −0.095. There are not enough samples at the mouth.

## 8. Yangtze registry box: a 24-hour one-drifter case study

| Item | Content |
|---|---|
| Region | Yangtze Estuary–Hangzhou Bay registry box, 121–125°E, 29.5–33°N |
| Observations | NOAA AOML GDP, ID `300534061044640`, 2021-09-16 to 2021-10-14, drogue on. Inside the GLBy window this box has only this one drifter |
| Currents | HYCOM GLBy0.08/expt_93.0 surface analysis, 36 h around the forecast start |
| Configuration | Same as section 7: pure currents, windage = 0 |
| Report | `pipeline_output/yangtze_gdp_skill_2026-10-20.md` |

Starting from the first fix that enters the box, the origin is on the eastern edge (124.86°E), 244 km from the Yangtze mouth: skill −0.020, separation 69.8 km, actual drift 68.4 km.

The fix closest to a registered source with at least 24 h remaining after it is 49 km off the Subei mouth (2021-10-12 18:00): skill 0.302, separation 9.5 km, actual drift 13.6 km. The closest approach of the whole track, 31 km, occurs at the last fix; there is no 24 h left after it to score.

## Summary

Scored against observations: 75 NOAA GDP drifters on HYCOM GLBy0.08, with 24 h median skill 0.225 (59% beat a no-motion baseline). Skill is positive in the Kuroshio Extension, the Gulf Stream, the North Atlantic Drift, and the US East Coast shelf; negative in the California Current; marginal in the Agulhas (n=3). In the two largest samples, skill is near zero by 72 h. Adding windage hurts drogued-drifter skill. OSPAR Southern North Sea beach litter (12 beaches, 2024) does not rank with the beaching model (Spearman about −0.11, not significant). The Yangtze closed-loop run is a software loop on real HYCOM and ERA5 with simulated truth. The one-drifter Yangtze score is in section 8. The Parcels and OpenDrift comparisons measure implementation agreement on synthetic fields.

The nine registered estuaries are demo configurations. The Pearl River box has a shelf-drifter score (n=11, 24 h median skill 0.076, origins 116–282 km from the registered sources). One Yangtze-box drifter (drogue on, 2021-09-16 to 2021-10-14) scores −0.020 from the eastern edge of the box and 0.302 from 49 km off the Subei mouth. The river mouths and the other seven estuaries are not in the skill campaign.

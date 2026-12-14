# Technical route

> English version. 中文原文: [TECHNICAL_ROUTE_zh.md](TECHNICAL_ROUTE_zh.md)
>
> This file is what this open-source repository does next. Scope covers software only.
> Validated seas and datasets: [VALIDATION.md](VALIDATION.md).

## What this repository is

Flotsam is marine-debris drift-prediction software, built on The Ocean Cleanup's ADVECT V1.0 (MIT).

The repository contains:

1. A 2D NumPy drift kernel, plus the upstream OpenCL 2D/3D kernels.
2. Forcing-field readers: HYCOM, ECCO, ERA5 (Open-Meteo), Stokes, precipitation–river, and optional GLORYS and FVCOM. Offline it falls back to climatological wind and a synthetic sample field.
3. A software closed loop: probability field → mission planning → **simulated** survey, or replay of uploaded JSON observations → Bayesian assimilation → Markdown / NetCDF / PDF report → intercept-point **advice**.
4. Reverse tracking, seasonal statistics, beaching parameterisation, Mission Console, an offline Docker demo.

Surveying exists in the repository only as `DroneSimulator`. External observations come in only through `flotsam.observations/v1`. `satellite_io.py` only does format mapping; it contains no remote-sensing classifier.

## What this repository does not include

The following are not in this open-source version, and patches that add them to this repository are not accepted:

- Flight control, ground-station protocols, route upload
- Onboard cameras, visual detection, training data and model weights
- Airspace approval, flight operations, customer SLAs
- Control programs for barrier or recovery hardware

What the recovery module writes is siting advice and an accounting JSON contract. There is no executor implementation.

## What comes next (still software)

In this order. Every step must leave a reproducible report; negative results get written up just the same.

1. **Draw a hard line between "configurable" and "scored".**
   The 9 estuary registry entries are demo configurations. The skill numbers come from 75 GDP drifters in another 6 seas. The next step is separate skill reports from drifters or nearshore grids for the registered regions such as the Yangtze and Pearl mouths. Until a report exists, the estuary maps in the console are called demos only.

2. **Beaching keeps following the negative result; do not tune parameters until the correlation turns positive.**
   The 12 OSPAR beaches in the Southern North Sea are already a non-significant negative correlation. The next item is source attribution (separating river from local sources) plus existing public nearshore currents (FVCOM and the like). The SCHISM parser still lacks a real output file; do the end-to-end test once a file exists, and make no support claim without one.

3. **Windage keeps the literature prior until there is same-site GPS.**
   On drogued GDP drifters, 0–0.5% windage is better than the 2–5% of the plastic literature. `windage_field_experiment.py` only fits paired trajectories that others have already recorded. This repository does not organise deployments and does not interface with aircraft.

4. **Move the default forecast window to match the evidence.**
   Median skill for the Gulf Stream (n=29) and the US East Coast shelf (n=11) is close to 0 by 72 h. Product copy and new demos should be based on 24–48 h. If 72 h figures are kept, they must be labelled extrapolation and point to `docs/VALIDATION.md`.

5. **Unify the name before releasing to PyPI.**
   The install package name is still `ADVECTOR` 0.1.0, and the pipeline version is `flotsam_pipeline` 0.3.0. The public GitHub release does not depend on this step. Before uploading to PyPI, merge the name and the version number into one.

## Extension direction: from land to estuary

> This section is a direction, not an existing capability. For the current state, see [CAPABILITY_AUDIT.md](CAPABILITY_AUDIT.md): land and river-channel transport currently have not one line of code.

The goal is to carry the same "probability field → go and take a look → correct → where to intercept" loop from the sea surface upstream into river channels and land. Most plastic stops before it reaches the ocean: Meijer et al. (2021) estimate that less than 2% of the mismanaged plastic generated within river basins each year reaches the ocean. The cheap places to intercept are upstream.

### L1 Land: initiation and transport

Literature basis:

- Mellink et al. (2022), Plastic Pathfinder: wind and surface runoff are the driving forces, surface friction is the resistance; friction is determined by slope and land use, and is converted into the wind-speed and runoff thresholds needed for initiation. The authors state themselves that this is a conceptual model, not yet calibrated or validated.
- Mellink, van Emmerik, Mani (2024, Scientific Reports), the artificial-slope experiment: four categories — bottle, cup, food packaging, bag — on concrete and grass, at slopes of 0°/10°/20°. At wind force 3, plastic bags start moving 100% of the time, the rest under 50%; measured initiation probabilities are 1.4 times (grass) to 5 times (paved surfaces) what existing models assume; with no surface runoff to float the litter, rain alone cannot move it.

What to do:

1. Gridded-input reading: DEM (slope, flow direction), land use (friction class), hourly wind and precipitation. All of these have public global datasets.
2. Initiation: a threshold table by item category × surface type, taking the numbers directly from the experiment above, with the source and range noted in the code.
3. Transport: wind-driven particles move with the wind direction, runoff-driven particles with the DEM flow direction, and they stop at high-friction cells. The output is the same kind of probability field as the ocean part, so the console needs no changes.
4. Validation targets: first reproduce the initiation probabilities from the experiment (the only thing that has been measured), then find a small catchment with clean-up records and compare spatial ordering. **Until there is a comparison, this module is marked as unscored in the console.**

### L2 River channel: transport and retention

Literature basis:

- van Emmerik et al. (2022), "rivers are plastic reservoirs": retention happens at infrastructure, vegetation, banks and river mouths.
- Newbould et al.'s probabilistic travel model: transport as a chain of "trapped—released" events, with trapping and release probabilities depending on vegetation type, channel width and sinuosity; calibrated on tracer experiments in 1.1 km reaches.
- Schreyers et al.: water hyacinth can trap nearly 80% of floating plastic.
- Huthoff et al. (2024): water exchange between the main channel and the floodplain determines where deposition occurs; matched measured accumulation zones after a flood on the Meuse.
- A mass balance for two Dutch reaches: 98% of the plastic mass is stored in the floodplain.

What to do:

1. Read the river network (HydroRIVERS and the like) and discharge time series.
2. Particle transport on a one-dimensional river network, where each reach has a trapping probability and a release probability, and the release probability rises during floods.
3. Connect estuary outflow to the existing ocean release sources, replacing the current linear reservoir that modulates strength by precipitation.
4. Validation targets: both The Ocean Cleanup and Wageningen have published reach-scale tracer and count data.

### L3 Interception siting: with cost

The current "intercept points" are only positions downstream of a confirmed blob, with no cost. To become a real siting tool, it needs:

- An objective function: mass intercepted per unit cost, not mass intercepted.
- Channel constraints: navigation, throughflow during floods, accessibility. The Ocean Cleanup's published approach is to place barriers along natural accumulation lines rather than across the whole river.
- Route optimisation can draw on den Hertog et al. (2025, Operations Research): they treat cleanup-system routes as path optimisation in a flow field, and report collecting more than 60% more than current strategies. That is an open-ocean result; the method can be borrowed for estuaries.
- No peer-reviewed in-channel interception siting model that jointly optimises cost has been found so far. This is a real gap.

### L4 Observations entering

Survey route design is already in the repository (`mission_planner.py`, `vrp_planner.py`, `eig_planner.py`), and the output is mission files. Interfacing with a flight controller is out of scope for this repository, and that does not change.

What needs adding is making real observations easier to bring in: a few converters into `flotsam.observations/v1` for common sources (detections from drone orthophotos, bridge-camera counts, the output format of products such as The Ocean Cleanup's ADIS shipboard camera). Converters only do format mapping and contain no detection model.

### Ordering

L2 before L1. River channels have more public measured data to compare against, and they connect directly to the existing estuary release sources. L3 depends on L2. L4 can run in parallel.

## "Next steps" we explicitly do not do

Do not write flight control or onboard vision into the roadmap as open-source milestones. If observations come from a boat, the shore or an existing detection product, just submit them to the assimilation layer as `flotsam.observations/v1`. Detection models and aircraft stay outside this repository.

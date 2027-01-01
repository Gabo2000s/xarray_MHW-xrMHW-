---
title: 'xrMHW: parallel, out-of-core detection of surface and subsurface marine heatwaves'
tags:
  - Python
  - oceanography
  - marine heatwaves
  - climate extremes
  - xarray
  - dask
authors:
  - name: Gabriel S. Gutiérrez-Cárdenas
    orcid: 0000-0002-3915-7684
    affiliation: "1, 2, 3"
  - name: Frédéric Cyr
    orcid: 0000-0002-1581-7502
    affiliation: 1
  - name: Eric C. J. Oliver
    orcid: 0000-0002-4006-2826
    affiliation: 2
  - name: Nancy Soontiens
    orcid: 0000-0003-2880-8717
    affiliation: 4
affiliations:
  - name: Centre for Fisheries Ecosystems Research, Fisheries and Marine Institute of Memorial University of Newfoundland, St. John's, NL, Canada
    index: 1
  - name: Department of Oceanography, Dalhousie University, Halifax, NS, Canada
    index: 2
  - name: The Nippon Foundation–POGO Centre of Excellence in Observational Oceanography, Ocean Frontier Institute, Dalhousie University, Halifax, NS, Canada
    index: 3
  - name: Northwest Atlantic Fisheries Centre, Fisheries and Oceans Canada, St. John's, NL, Canada
    index: 4
date: 1 January 2027
bibliography: paper.bib
---

# Summary

xrMHW is a Python package that provides an efficient, parallel, out-of-core implementation of a marine heatwaves (MHWs) detection algorithm. xrMHW is designed for four-dimensional (time, depth, latitude, longitude) ocean fields, such as large volumes of output from global ocean circulation models and reanalyses: it applies the definition to the time series of every grid cell, returns the metrics on the native grid, and runs with the same call on lower-dimensional inputs, such as a single time series, an observational (time, depth) mooring or a (time, latitude, longitude) sea-surface field. Built on xarray [@Hoyer2017] and Dask [@Dask2016], it detects surface and subsurface MHWs in datasets larger than available memory without high-performance computing (HPC) clusters.

# Statement of need

Prolonged extreme warm events known as MHWs have been widely studied over the past decade [@Hobday2016; @Holbrook2019; @Oliver2021], with recent attention extended to the subsurface ocean [@Sun2023]. MHWs can have dramatic ecological consequences, including coral bleaching [@Rodrigues2025], changes in fishery productivity [@Cheung2020], impacts on coastal foundation species [@Smith2024], and effects on biodiversity and ecosystem services [@Wernberg2025]. They are also of high importance in the context of climate change [@Capotondi2024].

The most widely used definition [@Hobday2016] describes an MHW as a period of at least five days when the temperature exceeds a seasonally varying 90th-percentile threshold based on a climatological baseline. Metrics such as intensity, cumulative intensity, maximum intensity, duration, and category [@Hobday2018] have been predominantly applied to surface MHWs [@Oliver2018], largely because satellite sea surface temperature data are widely available [@Sun2023]. However, model-based studies have rarely examined MHWs beyond the surface [e.g., @Amaya2023].

Characterizing the vertical structure of MHWs as they evolve remains challenging. Most MHW studies identify events from the time series at each location, which projects events occurring in four-dimensional space-time onto the time axis and loses their spatial structure [@Sun2023]. That structure is lost only when the per-location results are reduced to event lists; if the detection is kept on the native grid, it can be rebuilt afterwards. Köhn et al. [-@Kohn2024], grouping adjacent extreme grid cells in each water column, found that about 78% of water-column MHWs in the upper 500 m of the Eastern Pacific never reach the surface. Studying them requires applying the full definition at every depth of reanalysis-scale fields, which often exceed the available memory of a personal computer, and keeping the result on the grid.

# State of the field

Existing tools have three main limitations in detecting the subsurface and vertical structures of MHWs. First, most established packages were designed for a scalar temperature time series or a sea surface (time, latitude, longitude) grid (e.g., marineHeatWaves [@Oliver_mhw], xmhw [@Petrelli2023], heatwaveR [@Schlegel2018], and the MATLAB toolbox of @Zhao2019). Second, the data often exceed the memory of a personal computer and require HPC resources. Third, the results are typically reduced to per-cell event lists, which lose the features needed to describe MHWs in four dimensions (three-dimensional structure, vertical profiles, morphology, and propagation) [@Sun2023; @Kohn2024; @Yu2025; @Wang2026]. heatwave3 [@Schlegel2024], a C++ reimplementation of heatwaveR, detects events on depth-resolved grids and labels connected objects in four dimensions, but it loads the selected region into memory and writes its results to files. xrMHW addresses these three limitations: it detects MHWs natively on the 4-D grid, processes datasets larger than memory out of core, and retains the original dimensions of the dataset in an xarray object that combines directly with other gridded variables. Object-based tools such as Ocetrac [@Scannell2024; @Cai2025] and marEx [@marEx] track events over time, and Ocetrac's DeepTrack module also tracks them in depth; marEx flags exceedances of a seasonal percentile on depth levels, but applies no per-cell minimum duration or gap rule, computes no Hobday metrics, and does not track in depth. xrMHW is complementary to these trackers: it produces the grid-native detection field they consume. We built a new package rather than extending an existing one because the change replaces their core: marineHeatWaves is the single-series reference against which xrMHW is validated, xmhw processes each cell as a separate pandas task and returns event-indexed output, and heatwave3 is a file-based C++ engine that follows the conventions of heatwaveR (e.g., a rounded climatology), whereas grid-native, time-resolved fields computed blockwise over Dask chunks need a different data model and execution engine.

# Software design

**xarray extension and Dask integration.** xrMHW works on xarray [@Hoyer2017] objects read from NetCDF [@Rew1990] and maps one per-cell kernel over Dask [@Dask2016] chunks with `apply_ufunc`, so fields larger than available memory are processed chunk by chunk. Dask splits the work over the non-time dimensions; each chunk holds the full time axis, because the climatology and the event detection use each cell's complete record, and if the time axis is split across chunks, xrMHW merges it into one chunk and issues a warning. The climatology and the detection are separate functions (`xrMHW_clim` and `xrMHW_events`), so a threshold computed once can be applied to other fields, such as projections or forecasts; `xrMHW_func` runs both in one call, which reproduces the reference definition.

**Verified reproduction of the Hobday et al. [-@Hobday2016] definition.** It reproduces this definition while allowing the user to modify its parameters, as marineHeatWaves [@Oliver_mhw] does. An automated test suite checks that the climatology, threshold, event start/end dates, durations, intensities, and categories match marineHeatWaves [@Oliver_mhw] to floating-point precision.

**Output kept on the original grid.** To study the vertical and temporal structure of events, xrMHW returns results as masked metric fields on the input (e.g., time, depth, latitude, longitude) grid, rather than collapsing the time axis into an event index as tools such as xmhw [@Petrelli2023] do. An event list is more compact, and its dates can be rasterized back onto the grid, but it keeps only per-event summaries. xrMHW keeps the daily intensity and severity of every cell, so the fields feed connected-component labeling and tracking of MHWs as three- and four-dimensional objects (volume, vertical extent, centroid, propagation) directly and combine with other gridded variables; `output_vars` and chunk compression limit the storage cost.

**Functionality.** xrMHW accepts any xarray-readable dataset with a daily time axis; depth and the horizontal dimensions are optional, and any other dimension (e.g., station) is handled the same way. It computes a seasonally varying climatology and percentile threshold over any of the five baselines described by Smith et al. [-@Smith2025] (fixed, periodically updated, detrended, shifting or adaptation-adjusted), detects events with a minimum duration, joins short gaps, and assigns Hobday et al. [-@Hobday2018] categories; parameters default to Hobday et al. [-@Hobday2016] and can be changed, and a marine cold-spell mode (temperature below a seasonally varying 10th-percentile threshold) [@Schlegel2021] is available. Results are returned as a masked `xarray.Dataset` on the input grid.

**Severity index.** Alongside the discrete categories of Hobday et al. [-@Hobday2018], xrMHW returns the dimensionless severity index $S = (T - T_\mathrm{clim}) / (T_\mathrm{thr} - T_\mathrm{clim})$ (where $T_\mathrm{thr}$ is the percentile threshold) introduced by Sen Gupta et al. [-@SenGupta2020] and used for vertical structure by Malan et al. [-@Malan2025]. Normalizing the anomaly by the local distance between the seasonal mean and the percentile threshold makes magnitudes comparable across depths and regions, which an anomaly in degrees Celsius is not: where variability is weak, a modest anomaly can represent more extreme conditions than a larger anomaly in the surface layer. $S$ is returned for every event day, including gap days joined to an event, where $S < 1$. The category is a property of the event: $\lfloor S \rfloor$ at its severity peak, between 1 and 4, repeated over all its days, as are duration and maximum and cumulative intensity.

# Performance

xrMHW applies the same per-cell kernel across the grid, so runtime scales linearly with the number of grid cells, depth levels and time steps: mean single-core throughput is 2.44 million grid-cell time steps per second, with a coefficient of variation of 10% across subsets from one to 33 depth levels (\autoref{fig:efficiency}B). On the same 256 surface cells, in memory, xrMHW is 15.6 times faster than the reference implementation [@Oliver_mhw] applied cell by cell, and 93.6 times faster than xmhw [@Petrelli2023] run on one thread; xmhw spends 91% of its runtime computing the threshold.

**Memory limits 4-D computation.** In memory, xrMHW holds the input together with the climatology, threshold and output fields, and peak usage is 7.25 times the decoded input ($R^2 = 0.9999$). A 64 GB machine therefore cannot process more than 8.8 GiB of input, whereas the Grand Banks test domain described in Figure 1 is 31 GiB and would need about 226 GiB (\autoref{fig:efficiency}A). Out of core, Dask processes the domain chunk by chunk, so peak memory depends on chunk size and on how many chunks are processed at once, not on domain size. With Dask's default threaded scheduler and 46 MiB chunks, detection over the full domain took 11.5 min and writing the severity field added 1.4 min, with a 3.8 GiB peak. With 14 worker processes and 176 MiB chunks, detection took 4.1 min (17.0 million grid-cell time steps per second, 6.95 times the single-core rate) and writing added only a few seconds, with a 22.5 GiB peak.

![xrMHW 3.0.0 performance (versions 3.1.0 and 3.2.0 give the same results) on daily potential temperature from the Global Ocean Physics Reanalysis, GLORYS12V1 [@Lellouche2021; @GLORYS12V1], 1993–2025, over the Grand Banks of Newfoundland (42–50°N, 54–45°W; 97 × 109 cells at 1/12°; 33 levels to 644 m), climatology 1993–2022, on an Intel Core i7-13700H laptop (14 cores, 64 GB RAM) reading from an external USB drive. (A) Peak memory against input size; in-memory fit on inputs of at least 64 MiB; full-domain out-of-core runs labeled with their peak. (B) Detection throughput; the first group compares the three implementations on the same 256 surface cells, with xmhw both on one thread and on its default threaded scheduler.\label{fig:efficiency}](fig_performance_v3_memory.png)

# Research impact statement

xrMHW is archived on Zenodo [@xrMHW] and PyPI (<https://pypi.org/project/xrMHW/>), and validated against marineHeatWaves [@Oliver_mhw] to floating-point precision, with reproducible benchmarks (\autoref{fig:efficiency}). It is in active research use: it is the detection engine of a study of subsurface MHWs on the Grand Banks of Newfoundland (manuscript in preparation); of a study of the upwelling system and its relation with marine heatwaves and cold spells in Baja California (manuscript in preparation); of the first author's doctoral thesis and NF-POGO research project; and of an accepted project of the 13th Colombian Antarctic Expedition (SECIHTI–IPN, Mexico) on the three-dimensional structure of MHWs in coastal waters of the Antarctic Peninsula. By returning detection results on the native four-dimensional grid, it provides the input for three-dimensional structural and tracking analyses [@Sun2023; @Kohn2024; @Yu2025; @Wang2026].

# AI usage disclosure

Paperpal (Cactus Communications) was used in May 2026 for language editing of the first draft of the manuscript. Claude Opus 5.5, 5.6, and Fable 5.2 (Anthropic) assisted in the refactoring of xrMHW for version 3.0.0. Their contributions included the implementation of version 3.1 and 3.2, code debugging, the addition of comments, the establishment of test scaffolding, the creation of benchmark scripts, and the enhancement of the language of the documentation. The authors reviewed, edited and validated all AI-assisted output and made all the scientific and implementation decisions of the code; numerical correctness is verified by automated tests against the reference implementation [@Oliver_mhw].

# Acknowledgements

This work was funded through The Nippon Foundation–POGO Centre of Excellence in Observational Oceanography, a program of The Nippon Foundation and the Partnership for Observation of the Global Ocean (POGO). Gabriel S. Gutiérrez-Cárdenas's doctoral studies are funded by the Transforming Climate Action (Canada First Research Excellence Fund) and by Frédéric Cyr's Natural Sciences and Engineering Research Council of Canada (NSERC) Discovery Grant award (RGPIN-2026-06433). This study has been conducted using E.U. Copernicus Marine Service Information; <https://doi.org/10.48670/moi-00021>. The funders had no role in the design of the software or the preparation of the manuscript. The authors declare no competing interests.

# References

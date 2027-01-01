# xrMHW: parallel, out-of-core detection of surface and subsurface marine heatwaves

Detect marine heatwaves and cold spells in any xarray dataset, from a single time series
to a daily ocean reanalysis with depth.

[![Tests](https://github.com/Gabo2000s/xarray_MHW-xrMHW-/actions/workflows/tests.yml/badge.svg)](https://github.com/Gabo2000s/xarray_MHW-xrMHW-/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18343767.svg)](https://doi.org/10.5281/zenodo.18343767)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-GPL--3.0-green)

Developed by Gabriel S. Gutiérrez-Cárdenas ([ORCID 0000-0002-3915-7684](https://orcid.org/0000-0002-3915-7684)),
with Frédéric Cyr ([ORCID 0000-0002-1581-7502](https://orcid.org/0000-0002-1581-7502)),
Eric C. J. Oliver ([ORCID 0000-0002-4006-2826](https://orcid.org/0000-0002-4006-2826)) and
Nancy Soontiens ([ORCID 0000-0003-2880-8717](https://orcid.org/0000-0003-2880-8717)).
The detection logic is adapted from
[`marineHeatWaves`](https://github.com/ecjoliver/marineHeatWaves) by Eric C. J. Oliver.

---

## Why use xrMHW

Marine heatwaves below the surface can be more intense and last longer than at the
surface (Sun et al., 2023; Malan et al., 2025). Finding them on a four-dimensional grid
(time, depth, latitude and longitude) requires the analysis of hundreds of thousands of
time series, and the data often do not fit in memory.

We wrote xrMHW for these datasets. It applies the definition of
[Hobday et al. (2016)](https://doi.org/10.1016/j.pocean.2015.12.014) to every grid cell.
Dask loads the data in chunks and processes them in parallel, and the results come back
on the input grid, with depth included. On a laptop, detection over 31 GiB of daily
temperature (348,909 cells, 33 years) took 11.5 minutes and 3.8 GiB of memory.

## Features

- The same call accepts a time series, a surface map or a grid with depth.
- Datasets can be larger than the memory of the computer.
- A dimensionless severity index allows comparisons between depths and regions.
- Marine cold spells are detected with `cold_spells=True`.
- Five climatological baselines are available for studies in a warming ocean.
- With the default settings and a complete series, the events are identical to those of
  the reference implementation ([Validation](#validation)).

| What you need | Function | What it returns |
|---|---|---|
| Daily event fields | `xrMHW_func` | Anomaly, severity, duration, category, maximum and cumulative intensity, climatology and threshold; onset and decline rates on request |
| Climatology and threshold | `xrMHW_clim` | Values for each day of the year |
| Events from a stored threshold | `xrMHW_events` | The same event fields; climatology and threshold on request |
| Annual or monthly metrics | `xrMHW_annual`, `xrMHW_monthly` | Number of events, event days, duration, intensities, rates and days per category |
| Trends | `xrMHW_trend` | Slope, confidence interval, p-value and field significance |
| Detrended temperature | `xrMHW_detrend` | Temperature without its long-term trend |

## Installation

### With pip

```bash
pip install xrMHW
```

For the development version:

```bash
pip install git+https://github.com/Gabo2000s/xarray_MHW-xrMHW-.git
```

### With conda

Install the dependencies with conda first, and then only xrMHW with pip. The `--no-deps`
flag keeps pip from replacing the packages that conda manages.

```bash
conda install -c conda-forge xarray dask netcdf4 scipy pandas numpy
pip install --no-deps xrMHW
```

### From a clone

```bash
git clone https://github.com/Gabo2000s/xarray_MHW-xrMHW-.git
cd xarray_MHW-xrMHW-
pip install .                # or: pip install -e ".[test]" for development
```

With conda, `environment.yml` creates an environment with the dependencies:

```bash
conda env create -f environment.yml
conda activate xrmhw
pip install --no-deps .      # add -e for development
```

The tests also need `conda install -c conda-forge pytest pymannkendall cftime`.

xrMHW requires Python 3.10 or later and is tested on Python 3.10 to 3.13. With pip, the
dependencies (`xarray`, `dask`, `netCDF4`, `scipy`, `pandas` and `numpy`) are installed
automatically.

## Quick start

```python
import xarray as xr
import xrMHW

# Keep time in one chunk and divide the data over space
ds = xr.open_dataset(
    "GLORYS12V1_thetao_1993-2022.nc",
    chunks={"time": -1, "latitude": 50, "longitude": 50},
)

mhw = xrMHW.xrMHW_func(
    ds,
    temp_var_name="thetao",
    clim_period=(1993, 2022),   # climatological baseline; required
)

mhw.to_netcdf("MHW_output.nc")
```

The code does not change if the dataset has a `depth` dimension.

To detect marine cold spells, add `cold_spells=True`. The threshold becomes the 10th
percentile and the output names start with `mcs_`:

```python
mcs = xrMHW.xrMHW_func(ds, "thetao", (1993, 2022), cold_spells=True)
```

You can also request only some of the outputs. This run skips the calculation of
duration, category and event intensities:

```python
sev = xrMHW.xrMHW_func(
    ds, "thetao", (1993, 2022),
    output_vars=["severity", "climatology", "threshold"],
)
```

## Detection options

### Climatology and events in two steps

`xrMHW_clim` computes the climatology and the threshold on a 366-day `doy` axis, and
`xrMHW_events` applies them to a temperature field. The event fields are the same as those
of `xrMHW_func`. Use the two steps to store a climatology, or to apply it to another
period or dataset:

```python
clim = xrMHW.xrMHW_clim(ds, "thetao", (1993, 2022))      # dims (..., doy)
clim.to_netcdf("climatology_1993-2022.nc")

mhw = xrMHW.xrMHW_events(ds, "thetao", clim)              # same events as xrMHW_func
new = xrMHW.xrMHW_events(ds_2023, "thetao", clim)         # new data, same baseline
```

You can also supply your own threshold for each day of the year (`doy`, length 366, see
`xrMHW.xrMHW_doy`) or for each date (`time`). Name it `mhw_threshold` for heatwaves or
`mcs_threshold` for cold spells. For a single analysis `xrMHW_func` is faster, because the
two steps read the data twice.

### Baselines

The choice of baseline changes the results in a warming ocean (Smith et al., 2025).
Select it with `baseline=` in `xrMHW_clim` or `xrMHW_func`:

| `baseline` | Threshold | Options |
|---|---|---|
| `"fixed"` (default) | One reference period for the whole record | `clim_period` |
| `"detrended"` | Follows the long-term trend of the anomaly, fitted over the whole record | `trend="linear"` or `"polynomial"` with `degree` |
| `"adaptation"` | A fixed threshold that rises at `rate` °C per decade from the centre of the reference period; the climatology stays fixed | `rate` |
| `"periodic"` | Each period of `update_every` years (10) uses the `ref_length` years (30) before it, as the WMO recommends | `ref_length`, `update_every` |
| `"shifting"` | Each year uses the `window` years (30) before it (`align="lagged"`) or around it (`"centred"`); the trend is removed first by default | `window`, `align`, `detrend_first`, `trend`, `degree` |

```python
detr = xrMHW.xrMHW_func(ds, "thetao", (1993, 2022), baseline="detrended")
adapt = xrMHW.xrMHW_func(ds, "thetao", (1993, 2022), baseline="adaptation", rate=0.1)
```

- If the warming accelerates and you remove a linear trend, too many events appear at both
  ends of the record (Smith et al., 2025, Box 1).
- With `"periodic"` and `"shifting"`, years without a complete reference window use the
  nearest complete one. The baseline is fixed for those years, and a warning lists them.
- Without detrending, a lagged `"shifting"` baseline places more than 10 % of the days
  above the 90th percentile in a warming record. The default `detrend_first=True` avoids
  this. With 60 years of data and 30-year windows, its climatology takes about 25 times as
  long as the fixed one.

### Gaps between events

By default, events separated by two days or fewer are joined after the minimum-duration
filter, as in Hobday et al. (2016). With `join_method="pre-filter"` they are joined
before it ([Methodology](#event-definition-and-gap-handling)):

```python
joined = xrMHW.xrMHW_func(ds, "thetao", (1993, 2022), join_method="pre-filter")
```

## Annual and monthly metrics

`xrMHW_annual` and `xrMHW_monthly` summarise the daily fields of each cell by year or by
month. The result is small enough to keep in memory.

```python
ann = xrMHW.xrMHW_annual(mhw)                          # year in place of time
ann["mhw_days"].mean(("latitude", "longitude")).plot()  # event days per year
dec = xrMHW.xrMHW_annual(mhw, block_length=10)          # blocks of 10 years
mon = xrMHW.xrMHW_monthly(mhw)                          # monthly time, with year and month
mon["mhw_days"].groupby("month").mean()                 # seasonal cycle
```

| Variable | Meaning |
|---|---|
| `mhw_count` | Events that start in the year |
| `mhw_days` | Event days in the calendar year |
| `mhw_ndays` | Days of the record in the year (fewer in a partial first or last year); `mhw_days / mhw_ndays` is the fraction of days in events |
| `mhw_duration` | Mean duration of the events that start in the year |
| `mhw_intensity_mean`, `mhw_intensity_max`, `mhw_intensity_var`, `mhw_intensity_cumulative` | Averages over those events of their mean, peak, standard deviation and cumulative intensity |
| `mhw_intensity_max_max` | Largest peak among them |
| `mhw_total_icum` | Total cumulative intensity of the year |
| `mhw_intensity_max_relThresh` … `mhw_intensity_cumulative_relThresh` | The same intensities relative to the threshold (needs `climatology` and `mhw_threshold` in the input) |
| `mhw_rate_onset`, `mhw_rate_decline` | Mean onset and decline rates (needs `output_vars=[..., "rate_onset", "rate_decline"]` in the detection) |
| `mhw_moderate_days` … `mhw_extreme_days` | Event days in each category in the calendar year (needs `mhw_severity`) |

An event belongs to the year in which it starts, and each event day to its own calendar
year. For an event that crosses a year, `cum_by` decides where `mhw_total_icum` counts its
cumulative intensity: `"start_year"` (default) assigns it to the first year, and
`"calendar_year"` divides it by day between the years. The options for `xrMHW_monthly`
are `"start_month"` and `"calendar_month"`.

The metrics follow `blockAverage` in `marineHeatWaves` and match it, with two exceptions.
`blockAverage` adds the cumulative intensity of an event that crosses a year to the year
in which it ends, although its documentation says the first. For cold spells, its
`intensity_max_max` is the weakest peak of the year, and ours is the strongest.

Cells without data are NaN if the input has the threshold or the climatology. Otherwise,
pass `valid=`, for example `ds["thetao"].notnull().any("time")`; if you do not, those
cells show zero events and a warning says so.

## Trends

`xrMHW_trend` computes the trend of each cell along a dimension such as `year` or `time`, with
its confidence interval and significance. With `fdr`, it also controls the false discovery rate over the
field:

```python
tr = xrMHW.xrMHW_trend(ann["mhw_days"], method="sen", test="mk", fdr=0.10)
# slope (per decade), slope_low, slope_high, p_value, significant, significant_fdr, n_valid
trs = xrMHW.xrMHW_trend(ann, test="hamed_rao")   # every variable: mhw_days_slope, ...
```

| Option | Values |
|---|---|
| `method` | `"sen"` (Theil-Sen, default) or `"ols"` (least squares) |
| `test` | `"mk"` (Mann-Kendall with tie correction, default), `"hamed_rao"` (corrected for autocorrelation; Hamed & Rao, 1998), `"t"` (t-test of the least-squares slope) or `None` |
| `alpha` | Significance level; the confidence level of the interval is `1 - alpha` (default 0.05) |
| `fdr` | `None` or the false discovery rate of Benjamini-Hochberg (Wilks, 2016, recommends 0.10) |
| `fdr_by` | Where the rate is applied: `"auto"` (default; each `depth` level if there is one, otherwise the whole field), dimension names, or `None` (whole field) |
| `lag` | Hamed-Rao only: largest autocorrelation lag (all by default; Hamed & Rao suggest 3) |
| `per` | `"decade"` (default), `"year"` or a number of coordinate units |
| `min_valid` | Cells with fewer non-missing values are NaN |

- Annual counts and event days contain many zeros and ties. The Theil-Sen slope, or one
  limit of its interval, can then be exactly 0 while Mann-Kendall is significant. In one
  of our surface datasets this happened in 28 % of the cells for the annual event count.
  Report the test, or use `method="ols"` for counts.
- The Theil-Sen interval is that of Sen (1968) with the variance of the chosen test, so
  `"hamed_rao"` takes the autocorrelation into account. Least squares uses the t interval.
- The Hamed-Rao p-value and its interval are NaN where the corrected variance is negative:
  about 1.3 % of white-noise series of 33 values, or 0.4 % with `lag=3`.
- Missing values are skipped.
- Theil-Sen and Mann-Kendall compare every pair of values. For long daily series use
  `method="ols", test="t"`.

For series without missing values, the results equal those of `pymannkendall` and
`scipy.stats`. With missing values only Hamed-Rao differs, because xrMHW keeps the true
times of the remaining values.

## Example notebooks

The [`examples/`](https://github.com/Gabo2000s/xarray_MHW-xrMHW-/tree/main/examples) folder has seven short notebooks. They use real data, which are
downloaded automatically from Zenodo
([10.5281/zenodo.22909109](https://doi.org/10.5281/zenodo.22909109)).

| Notebook | What it covers |
|---|---|
| [00 · Setup and example data](https://github.com/Gabo2000s/xarray_MHW-xrMHW-/blob/main/examples/00_setup_and_data.ipynb) | Installation check, example data, input requirements |
| [01 · A single time series](https://github.com/Gabo2000s/xarray_MHW-xrMHW-/blob/main/examples/01_single_point_1D.ipynb) | Detection at one point, the outputs, an event table, validation against `marineHeatWaves` |
| [02 · Sea surface maps](https://github.com/Gabo2000s/xarray_MHW-xrMHW-/blob/main/examples/02_sea_surface_3D.ipynb) | Maps of a day, event days per year, marine cold spells |
| [03 · Subsurface marine heatwaves](https://github.com/Gabo2000s/xarray_MHW-xrMHW-/blob/main/examples/03_subsurface_4D.ipynb) | Profiles, depth–time diagrams, sections, events hidden below the surface, 3-D view |
| [04 · Many files, Dask and Zarr](https://github.com/Gabo2000s/xarray_MHW-xrMHW-/blob/main/examples/04_many_files_and_scaling.ipynb) | `open_mfdataset`, chunk planning from memory, a local cluster, Zarr output |
| [05 · Troubleshooting](https://github.com/Gabo2000s/xarray_MHW-xrMHW-/blob/main/examples/05_troubleshooting.ipynb) | Common errors and silent pitfalls, with fixes |
| [06 · Choosing a baseline](https://github.com/Gabo2000s/xarray_MHW-xrMHW-/blob/main/examples/06_baselines.ipynb) | The five baselines of Smith et al. (2025) on a synthetic warming series and on a GLORYS cell; annual and monthly metrics and trends with confidence intervals |

To install their extra dependencies, run `pip install ".[examples]"` from a clone. With
conda, create the environment in [`examples/environment.yml`](https://github.com/Gabo2000s/xarray_MHW-xrMHW-/blob/main/examples/environment.yml) and then run
`pip install --no-deps -e .`.

## Input requirements

| Input | Requirement |
| :--- | :--- |
| Time | A datetime coordinate named `time`, in the standard calendar, with one value per day, in order and without missing dates. A missing day must be present as NaN. Any other axis raises a `ValueError` that explains how to fix it. |
| Space | Any combination of latitude, longitude and depth, with any names. Depth is optional. |
| Temperature | Sea surface or potential temperature, in °C or K. The outputs take the units of the input (its `units` attribute; °C without one). |

Cells without data, such as land, are skipped and returned as NaN. Gaps of up to two days
are filled by linear interpolation before detection (`max_gap_interp`). Longer gaps stay
NaN and never count as exceedances.

Model output often uses a `noleap` or `360_day` calendar. Convert it first:

```python
ds = ds.convert_calendar("standard", align_on="year", missing=np.nan)
```

The days that the original calendar lacks become NaN, and the short gaps are then
interpolated.

## Outputs

`xrMHW_func` returns an `xarray.Dataset` on the input grid, with the dimensions in the
order of the input. `{prefix}` is `mhw`, or `mcs` with `cold_spells=True`. The event
fields are NaN outside events; the climatology and the threshold have a value every day.

| Variable | Description | Units |
| :--- | :--- | :--- |
| `{prefix}_intensity` | Temperature anomaly relative to the seasonal climatology | °C |
| `{prefix}_severity` | Severity index, S = (T − T_clim) / (T_pctile − T_clim) | 1 |
| `{prefix}_duration` | Duration of the event in this cell | days |
| `{prefix}_category` | 1 = Moderate, 2 = Strong, 3 = Severe, 4 = Extreme (Hobday et al., 2018) | 1 |
| `{prefix}_max_intensity` | Peak anomaly of the event | °C |
| `{prefix}_cum_intensity` | Sum of the daily anomalies of the event | °C days |
| `climatology` | Smoothed mean for each day of the year over the baseline | °C |
| `{prefix}_threshold` | Smoothed percentile for each day of the year over the baseline | °C |
| `{prefix}_rate_onset`, `{prefix}_rate_decline` | Onset and decline rates of the event; only if named in `output_vars` | °C day⁻¹ |

Each cell is analysed on its own, so neighbouring cells can have different durations for
the same physical event ([Scope and limitations](#scope-and-limitations)).

Heatwave and cold-spell results can be merged, because their variables have different
prefixes and share only `climatology`. Each variable has `long_name`, `units` and
`description` attributes. The dataset also stores the detection settings and the version
of xrMHW, so a saved file shows how it was produced.

`output_vars` accepts the full names (`"mhw_severity"`) or short ones: `"intensity"`,
`"severity"`, `"duration"`, `"category"`, `"max_intensity"`, `"cum_intensity"`,
`"climatology"` (or `"clim"`), `"threshold"` (or `"thresh"`), `"rate_onset"` and
`"rate_decline"`.

## Writing results efficiently

Each output has the size of the input grid, and the event fields are mostly NaN. Choose
the variables you need and compress them:

```python
out = xrMHW.xrMHW_func(ds, "thetao", (1993, 2022), output_vars=["severity", "category"])

# netCDF-4 with compression
enc = {v: {"zlib": True, "complevel": 1} for v in out.data_vars}
out.to_netcdf("mhw_severity.nc", encoding=enc)

# or Zarr, compressed by default
out.to_zarr("mhw_severity.zarr", mode="w")
```

- In our [benchmark](https://github.com/Gabo2000s/xarray_MHW-xrMHW-/tree/main/benchmarks), the severity of a four-dimensional domain took 17.2 GiB as
  uncompressed netCDF and 1.13 GiB as Zarr.
- Use Zarr with `dask.distributed` worker processes. Each chunk is written on its own,
  whereas a large netCDF file failed after about 5 GB in our benchmarks.
- Divide the data over space and keep time in one chunk. The detection needs the complete
  record of each cell; if time is split, xrMHW joins it and gives a warning, and the new
  chunks can need more memory than you planned.
- Put time last before you write `climatology` or the threshold for every day:
  `out.transpose(..., "time").to_zarr(...)`. They change slowly from day to day and then
  compress several times better. The order matters little for the event fields.
- To keep only the seasonal cycle, store the result of `xrMHW_clim`, which has 366 values
  per cell.

## Parameters

These are the keyword arguments of `xrMHW_func`. Those of each baseline are listed in
[Baselines](#baselines).

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `clim_period` | *(required)* | `(start_year, end_year)` of the climatology baseline, inclusive. If the record has only some of these years, those are used, with a warning. |
| `output_vars` | `None` (all) | Which output variables to compute and return. |
| `cold_spells` | `False` | Detect marine cold spells instead of heatwaves. |
| `pctile` | `90` / `10` | Percentile threshold; defaults to 10 when `cold_spells=True`. |
| `min_duration` | `5` | Minimum event length, in days. |
| `window_half_width` | `5` | Half-width of the climatology window (total 2w + 1 = 11 days). |
| `smooth_pctile` | `True` | Smooth climatology and threshold with a moving average. |
| `smooth_width` | `31` | Width of that smoothing window, in days. |
| `max_gap_interp` | `2` | Longest run of missing values filled by interpolation before detection. |
| `join_across_gaps` | `True` | Join events separated by a short gap. |
| `max_gap` | `2` | Longest gap that is joined, in days. |
| `join_method` | `'post-filter'` | Whether the gaps are joined after or before the duration filter (see [Methodology](#event-definition-and-gap-handling)). |

## Methodology

### Climatology and threshold

For each day of the year, we pool the days within ±`window_half_width` of that date in
all the baseline years, and compute their mean and percentile. Both are then smoothed
with a moving average of `smooth_width` days. All years are aligned to a 366-day grid, so
a date always has the same index. The values for 29 February are interpolated from its
neighbours, because it has about four times fewer samples.

The window contains consecutive calendar days, including 29 February, as in the reference
implementation.

### Event definition and gap handling

A day is an exceedance when its temperature is above the threshold, or below it for cold
spells. By default, runs shorter than `min_duration` are discarded first, and the
remaining events separated by `max_gap` days or fewer are then joined. This is the order
of Hobday et al. (2016) and of the reference implementation.

`join_method="pre-filter"` joins the runs before the duration filter. Two short runs
separated by a brief interruption can then form one event, where the default discards
both. This departs from the standard definition. Use it when you know that the
interruptions are an artefact of the data, and report it in your methods.

### Severity index and categories

The severity index follows Sen Gupta et al. (2020) and Malan et al. (2025):

> S = (T − T_clim) / (T_pctile − T_clim)

It divides the anomaly by the local distance between the threshold and the climatology,
so its values are comparable between depths and regions. Where variability is small, a
modest anomaly can represent more extreme conditions than a larger one in a variable
surface layer. For cold spells, numerator and denominator are both negative and S stays
positive.

The category of an event is `floor(S)` at its severity peak, with a maximum of 4 (Extreme;
Hobday et al., 2018). The day of the severity peak can differ from that of the largest
anomaly, because the distance between the threshold and the climatology changes during
the event.

## Validation

We compared xrMHW with [`marineHeatWaves`](https://github.com/ecjoliver/marineHeatWaves) on a synthetic 30-year daily series that contains
events of known length. With the default settings:

| Quantity | Agreement with the reference |
| :--- | :--- |
| Percentile threshold | Identical |
| Seasonal climatology | Maximum difference of about 7 × 10⁻¹⁵ °C |
| Number of events, start and end dates | Identical |
| Duration and category | Identical |
| Peak and cumulative intensity | Differences below 10⁻⁸ °C |

The test suite repeats these comparisons on GitHub for every pull request. Two details
apply:

- If days are missing, the default settings differ. xrMHW fills gaps of up to two days
  (`max_gap_interp=2`) and `marineHeatWaves` fills none. To obtain the same events, set
  `maxPadLength=2` in `marineHeatWaves` or `max_gap_interp=0` in xrMHW. A day that stays
  missing inside an event counts in its duration and adds nothing to its intensity, as in
  the reference.
- The table refers to the calculation in float64. The output fields are stored as
  float32, and agree with the reference to about 10⁻⁶ °C.

## Performance

We measured xrMHW 3.0.0 on a laptop (Intel Core i7-13700H, 14 cores, 64 GB of memory)
with daily temperature on a four-dimensional grid: 348,909 cells and 33 years, or 31 GiB
in memory. The data were read from an external USB drive.

| Run | Detection | Peak memory |
|---|---|---|
| Dask threads, chunks of 46 MiB | 11.5 min | 3.8 GiB |
| 14 worker processes, chunks of 176 MiB | 4.1 min | 22.5 GiB |

Peak memory depends on the size of the chunks and on how many are processed at once. On
256 surface cells in memory and one core, xrMHW took about 5 ms per cell and was 15.6
times faster than `marineHeatWaves` applied cell by cell. The climatology needs no loop
over the days of the year, and the calendar is computed once for all the cells.

Times depend on the computer, the length of the record and the chunks, so test a small
part of your domain before a large run. The scripts and results are in
[`benchmarks/`](https://github.com/Gabo2000s/xarray_MHW-xrMHW-/tree/main/benchmarks).

## Related software

| Package | Language | Data | Notes |
| :--- | :--- | :--- | :--- |
| [`marineHeatWaves`](https://github.com/ecjoliver/marineHeatWaves) | Python | Single time series | Reference implementation of Hobday et al. (2016) |
| [`heatwaveR`](https://github.com/robwschlegel/heatwaveR) | R / C++ | Single time series | R implementation with event statistics and plots (Schlegel & Smit, 2018) |
| [`xmhw`](https://github.com/coecms/xmhw) | Python | Gridded, xarray | Based on `marineHeatWaves`; oriented to sea surface temperature |
| xrMHW | Python | Time series to 4-D grids, xarray and Dask | Datasets larger than memory, severity index, five baselines, metrics and trends |

xrMHW is most useful for grids with depth, for datasets larger than memory, and for
studies that need baselines, metrics and trends in the same workflow.

## Scope and limitations

- Each grid cell is an independent time series, as in the reference implementation.
  `mhw_duration` is the time that the event lasts in that cell. It does not describe the
  lifetime of a connected three-dimensional structure. xrMHW does not label or track
  objects, and its fields can be the input for tools that do.
- Regional averages, event catalogues and composites are left to your own analysis.
- The data must be daily, because the climatology windows and the minimum duration are
  defined in days.
- Only the standard calendar is supported. Other calendars must be converted first
  ([Input requirements](#input-requirements)).

If you used version 2.x, read the
[upgrade notes](https://github.com/Gabo2000s/xarray_MHW-xrMHW-/blob/main/CHANGELOG.md#upgrading-from-2x) before you repeat an analysis: one output
was renamed and some results change.

## Testing

```bash
pip install -e ".[test]"
pytest -v
```

The tests cover the agreement with the reference implementation, the xarray and Dask
interface, missing data, land masks, cold spells, baselines, metrics and trends.
`tests/marineHeatWaves.py` is a copy of the reference implementation, used only for
comparison.

## Contributing

Bug reports, numerical discrepancies and feature requests are welcome in the
[issue tracker](https://github.com/Gabo2000s/xarray_MHW-xrMHW-/issues). See
[CONTRIBUTING.md](https://github.com/Gabo2000s/xarray_MHW-xrMHW-/blob/main/CONTRIBUTING.md) for the development workflow, coding conventions and
test requirements.

## How to cite

If you use xrMHW in a publication, please cite the software. This DOI always resolves to
the latest version, and Zenodo lists one for each version:

> Gutiérrez-Cárdenas, G. S., Cyr, F., Oliver, E. C. J., & Soontiens, N. (2026). *xrMHW:
> parallel, out-of-core detection of surface and subsurface marine heatwaves*. Zenodo.
> https://doi.org/10.5281/zenodo.18343767

Please cite also the definition (Hobday et al., 2016), and consider citing
`marineHeatWaves`, from which the detection logic is adapted. GitHub's "Cite this
repository" button gives the same reference from
[CITATION.cff](https://github.com/Gabo2000s/xarray_MHW-xrMHW-/blob/main/CITATION.cff).

## License

Distributed under the GPL-3.0 license; see [LICENSE](https://github.com/Gabo2000s/xarray_MHW-xrMHW-/blob/main/LICENSE). `tests/marineHeatWaves.py`
is redistributed from Eric C. J. Oliver's `marineHeatWaves` under the same license, with
small compatibility edits for NumPy ≥ 1.25, and is used only to validate xrMHW
against it.

## References

Hamed, K. H., & Rao, A. R. (1998). A modified Mann-Kendall trend test for autocorrelated
data. *Journal of Hydrology*, 204(1–4), 182–196.
https://doi.org/10.1016/S0022-1694(97)00125-X

Hobday, A. J., Alexander, L. V., Perkins, S. E., Smale, D. A., Straub, S. C.,
Oliver, E. C. J., et al. (2016). A hierarchical approach to defining marine heatwaves.
*Progress in Oceanography*, 141, 227–238. https://doi.org/10.1016/j.pocean.2015.12.014

Hobday, A. J., Oliver, E. C. J., Sen Gupta, A., Benthuysen, J. A., Burrows, M. T.,
Donat, M. G., et al. (2018). Categorizing and naming marine heatwaves. *Oceanography*,
31(2), 162–173. https://doi.org/10.5670/oceanog.2018.205

Malan, N., Sen Gupta, A., Schaeffer, A., Zhang, S., Doblin, M. A., Pilo, G. S., et al.
(2025). Lifting the lid on marine heatwaves. *Progress in Oceanography*, 239, 103539.
https://doi.org/10.1016/j.pocean.2025.103539

Schlegel, R. W., & Smit, A. J. (2018). heatwaveR: A central algorithm for the detection
of heatwaves and cold-spells. *Journal of Open Source Software*, 3(27), 821.
https://doi.org/10.21105/joss.00821

Sen, P. K. (1968). Estimates of the regression coefficient based on Kendall's tau.
*Journal of the American Statistical Association*, 63(324), 1379–1389.
https://doi.org/10.1080/01621459.1968.10480934

Sen Gupta, A., Thomsen, M., Benthuysen, J. A., Hobday, A. J., Oliver, E. C. J.,
Alexander, L. V., et al. (2020). Drivers and impacts of the most extreme marine heatwave
events. *Scientific Reports*, 10, 19359. https://doi.org/10.1038/s41598-020-75445-3

Smith, K. E., Sen Gupta, A., Amaya, D., Benthuysen, J. A., Burrows, M. T.,
Capotondi, A., et al. (2025). Baseline matters: Challenges and implications of different
marine heatwave baselines. *Progress in Oceanography*, 231, 103404.
https://doi.org/10.1016/j.pocean.2024.103404

Sun, D., Li, F., Jing, Z., Hu, S., & Zhang, B. (2023). Frequent marine heatwaves hidden
below the surface of the global ocean. *Nature Geoscience*, 16, 1099–1104.
https://doi.org/10.1038/s41561-023-01325-w

Wilks, D. S. (2016). "The stippling shows statistically significant grid points": How
research results are routinely overstated and overinterpreted, and what to do about it.
*Bulletin of the American Meteorological Society*, 97(12), 2263–2273.
https://doi.org/10.1175/BAMS-D-15-00267.1

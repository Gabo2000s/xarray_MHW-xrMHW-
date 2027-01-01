# Changelog

All notable changes to xrMHW are listed here. Versions follow
[semantic versioning](https://semver.org/). Each release is archived on Zenodo under the
concept DOI [10.5281/zenodo.18343767](https://doi.org/10.5281/zenodo.18343767).

## [3.2.1] - 2027-01-01

### Fixed
- The package metadata lists the four authors, so PyPI shows all of them. The first author
  was missing from the list because the entry included an email address.

The code and the results are the same as in 3.2.0.

## [3.2.0] - 2027-01-01

### Added
- Installation with conda: `environment.yml` with the dependencies of xrMHW, and
  instructions in the README and CONTRIBUTING to install xrMHW with
  `pip install --no-deps`, so pip does not replace packages managed by conda. The
  examples instructions use `--no-deps` as well.
- `publish.yml` uploads each GitHub release to PyPI.

### Fixed
- Days that are still missing after `max_gap_interp`, but inside an event joined across
  them by `max_gap`, made `max_intensity` and `cum_intensity` (and the optional onset and
  decline rates) NaN for the whole event. They now count as a zero anomaly in the event
  metrics, as in marineHeatWaves; the daily anomaly stays NaN. Only runs with
  `max_gap_interp` smaller than `max_gap` were affected, not the defaults (2 and 2).
- The `units` of the outputs follow the `units` attribute of the input: with kelvin, the
  climatology and the threshold were in kelvin but labelled `degC`. Without the attribute
  the outputs are labelled `degC`, as before.
- The periodic and shifting baselines, which do not use `clim_period`, no longer record
  one that was passed to them as the reference period of the results.
- `xrMHW_events` raises a `ValueError` when the `doy` coordinate of the climatology is not
  1 to 366 in order; the values used to be taken by position, which gave wrong events. It
  also accepts a climatology split in Dask chunks along `doy`.
- `xrMHW_trend(..., fdr_by="depth")` works on the Dataset of `xrMHW_annual` and
  `xrMHW_monthly`, where the days per year or month have no depth; it used to raise an
  error.
- Outputs keep the dimension order of the input. `xrMHW_func`, `xrMHW_events`,
  `xrMHW_clim`, `xrMHW_annual`, `xrMHW_monthly` and the `trend_coef` of `xrMHW_detrend`
  returned the time dimension (or the one that replaces it: `doy`, `period`, `year`,
  `coef`) last, for example `(latitude, longitude, time)` for an input in
  `(time, latitude, longitude)`. Code that selects by dimension name is not affected;
  code that indexes `.values` by position must be updated. With time first, compressed
  files of the daily `climatology` and threshold are several times larger than with time
  last; `out.transpose(..., "time")` before writing gives the previous layout (see
  "Writing results efficiently" in the README).
- A time axis that is not daily, sorted and without missing or repeated dates now raises
  a `ValueError` that says how to fix it. Previously such an axis was processed without
  any error and gave wrong results (windows, minimum duration and gaps count time
  steps), and two different irregular axes with the same first day, last day and length
  could reuse each other's calendar in the same session.
- A wrong `join_method` (for example `"pre_filter"` instead of `"pre-filter"`) raises a
  `ValueError`; it used to run the default method and record the wrong value in the
  attributes. `pctile` outside 0 to 100, and `min_duration`, `max_gap`, `max_gap_interp`,
  `window_half_width` or `smooth_width` that are not whole numbers in range, also raise;
  `pctile` below 1 warns, since it is a percentage (90, not 0.9).
- `xrMHW_func` with the fixed baseline checks the keyword names and `clim_period` when it
  is called; with Dask, a misspelled keyword used to fail only at compute time.
  `xrMHW_clim` and `xrMHW_detrend` check `clim_period` too, and `pctile=None` gives the
  default in `xrMHW_func`. `ref_length`, `update_every` and `window` must be whole years,
  `fdr` a rate between 0 and 1, and the variable must have the `time` dimension.

### Changed
- A `clim_period` that is only partly inside the record gives a warning with the years
  used, which are also stored in the attributes (`mhw_clim_years_used`). The results are
  the same as before.
- README and docstrings state when the defaults reproduce marineHeatWaves: on series
  without missing days, and with `maxPadLength=2` in the reference when days are missing
  (xrMHW fills gaps of up to two days by default; `max_gap_interp=0` gives the
  reference's default). A test covers both cases.
- Links in the README are absolute, so they work on PyPI; installation from PyPI is
  documented; new package summary.
- The README starts with what xrMHW offers and how to use it. The notes for users of 2.x
  are now under version 3.0.0 in this file.
- The `examples` extra installs JupyterLab.
- Example notebooks re-run with this version; `examples/README.md` lists all seven.

### Unchanged
- On a daily time axis, the values of every output are the same as in 3.1.0, except the
  event metrics that were NaN because of a missing day (see above).

## [3.1.0] - 2026-11-26

Archived as [10.5281/zenodo.24593295](https://doi.org/10.5281/zenodo.24593295).

### Added
- `xrMHW_clim` computes the climatology and threshold on their own; `xrMHW_events`
  applies a precomputed threshold (from `xrMHW_clim` or built by hand, on a `doy` or
  `time` axis) to a temperature field. `xrMHW_func` still runs both in one pass.
- Five baselines (Smith et al., 2025) through `baseline=`: `"fixed"` (default, as
  before), `"periodic"`, `"detrended"` (linear or polynomial), `"shifting"` (lagged or
  centred, optionally detrended first) and `"adaptation"`.
- `xrMHW_detrend` (per-cell trend removal) and `xrMHW_doy` (day of year on the 366-day
  grid used by xrMHW).
- `xrMHW_annual` and `xrMHW_monthly`: per-cell summaries per year (or block of years)
  and per month, following marineHeatWaves' `blockAverage`, with two conventions for
  cumulative intensity.
- `xrMHW_trend`: per-cell Theil–Sen or least-squares trends with confidence intervals,
  Mann–Kendall (optionally Hamed–Rao corrected) or t tests, and false-discovery-rate
  control over the field or per depth level.
- Onset and decline rates as optional daily outputs.
- Example notebook `06_baselines.ipynb`.

### Changed
- A time axis decoded with cftime in the standard calendar is now accepted; any other
  calendar (`noleap`, `360_day`, `julian`, …) raises a clear `ValueError`. Previously a
  `noleap` axis was processed without any error, with its dates misread as Gregorian,
  and a cftime axis in the standard calendar failed with a misleading message.
- CI also covers Python 3.13, runs on every pull request and installs `pymannkendall`
  and `cftime`, so the independent trend checks and the calendar tests run.
- The `examples` extra and `examples/environment.yml` require xarray 2025.6.0 or later:
  older versions fail to open Zarr stores written with zarr 3.1 or later
  (`xr.open_zarr` in notebook 04).
- `CITATION.cff`, `CHANGELOG.md` and a code of conduct; "Getting help" and a support
  statement in CONTRIBUTING.

### Unchanged
- `xrMHW_func` with the fixed baseline, `detect_mhw_core` and `mhw_1d_wrapper` give the
  same results as in 3.0.0.

## [3.0.0] - 2026-11-22

Archived as [10.5281/zenodo.24432046](https://doi.org/10.5281/zenodo.24432046).

### Added
- Severity index `{prefix}_severity`, returned by default.
- `output_vars` to select the returned fields.
- Packaging with `pyproject.toml`; `test` and `examples` extras.
- Test suite in `tests/`, validated against a vendored copy of marineHeatWaves; CI on
  GitHub Actions, including a clean install from the built wheel.
- Six example notebooks with data downloaded from Zenodo, benchmark scripts, results
  and the performance figure.
- A time axis split over several Dask chunks is rechunked with a warning instead of
  failing.
- Four software authors and Zenodo metadata (`.zenodo.json`).

### Changed (results may differ from 2.x)
- Python 3.10 or later (Python 3.9 is past end of life); CI on Python 3.10–3.12.
- `threshold` is renamed `{prefix}_threshold`; `detect_mhw_core` and `mhw_1d_wrapper`
  return nine arrays (severity last).
- The climatology pools consecutive calendar days around each occurrence, as the
  reference implementation does.
- Categories are evaluated at the severity peak and capped at 4 (Extreme).
- Days with an undefined threshold no longer count as exceedances.

### Upgrading from 2.x

- Replace `out["threshold"]` with `out["mhw_threshold"]` or `out["mcs_threshold"]`. The
  prefix lets you merge heatwave and cold-spell results. `output_vars=["threshold"]`
  still works.
- Update any code that unpacks the tuple of `detect_mhw_core` or `mhw_1d_wrapper`: it has
  nine arrays instead of eight, with severity last.
- The new climatology changes the thresholds by a few thousandths of a degree. This can
  move the start or the end of an event when a day is very close to the threshold.
- Version 2 took the category at the peak of the raw anomaly and could report category 5
  or higher. Version 3 takes it at the peak of the severity index, with a maximum of 4
  (Hobday et al., 2018).
- A baseline without variance no longer produces spurious events from rounding noise.
- Repeat the detection for catalogues produced with 2.x. Do not mix them with results of
  version 3.

## [2.0.0] - 2026-02-04

### Added
- `join_method` (`"post-filter"`, default, or `"pre-filter"`) to choose whether short
  gaps are joined after or before the minimum-duration filter.

### Changed
- The climatology smoothing wraps around the year (circular running mean).
- The license header of `xrMHW.py` now says GPL-3.0, matching the LICENSE file (it
  still said MIT in 1.0.0).

## [1.0.0] - 2026-01-22

First release: detection of marine heatwaves and cold spells following Hobday et al.
(2016) on xarray datasets of any dimensionality, parallelised with Dask
(`xrMHW_func`, `mhw_1d_wrapper`, `detect_mhw_core`).

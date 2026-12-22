"""
Checks on the input and on the layout of the output.

* The output keeps the dimension order of the input.
* The time axis must be daily, sorted and without missing or repeated dates.
* Parameter values and names are checked when the function is called.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import xrMHW

REF = (1990, 2019)


def make(order=("time", "depth", "lat", "lon"), dask=False, seed=0):
    """Red noise on a seasonal cycle, 30 years, on a small 4-D grid."""
    rng = np.random.default_rng(seed)
    time = pd.date_range("1990-01-01", "2019-12-31", freq="D")
    shape = (len(time), 2, 2, 3)
    noise = rng.normal(0, 0.6, shape)
    for i in range(1, len(time)):
        noise[i] += 0.9 * noise[i - 1]
    season = 5 * np.sin(2 * np.pi * time.day_of_year.values / 365.25)
    data = 15 + season[:, None, None, None] + noise
    ds = xr.Dataset(
        {"temp": (("time", "depth", "lat", "lon"), data)},
        coords={"time": time, "depth": [0.5, 50.0], "lat": [44.0, 45.0],
                "lon": [-50.0, -49.0, -48.0]})
    ds = ds.transpose(*order)
    if dask:
        ds = ds.chunk({"time": -1, "lat": 1})
    return ds


def series(time, seed=0):
    rng = np.random.default_rng(seed)
    return xr.Dataset({"temp": ("time", 15 + rng.normal(0, 1, len(time)))},
                      coords={"time": time})


# --------------------------------------------------------------------------
# Dimension order
# --------------------------------------------------------------------------

ORDERS = [("time", "depth", "lat", "lon"), ("lat", "time", "lon", "depth"),
          ("depth", "lat", "lon", "time")]


def swap(order, new):
    out = []
    for d in order:
        out += list(new) if d == "time" else [d]
    return tuple(out)


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("dask", [False, True])
def test_outputs_keep_the_input_dimension_order(order, dask):
    ds = make(order, dask)
    res = xrMHW.xrMHW_func(ds, "temp", REF)
    for name in res.data_vars:
        assert res[name].dims == order, name

    clim = xrMHW.xrMHW_clim(ds, "temp", REF)
    assert clim["climatology"].dims == swap(order, ["doy"])
    assert clim["mhw_threshold"].dims == swap(order, ["doy"])
    events = xrMHW.xrMHW_events(
        ds, "temp", clim,
        output_vars=["intensity", "duration", "climatology", "threshold",
                     "mhw_rate_onset", "mhw_rate_decline"])
    for name in events.data_vars:
        assert events[name].dims == order, name

    annual = xrMHW.xrMHW_annual(res)
    assert annual["mhw_days"].dims == swap(order, ["year"])
    monthly = xrMHW.xrMHW_monthly(res)
    assert monthly["mhw_days"].dims == order

    det = xrMHW.xrMHW_detrend(ds, "temp", REF)
    assert det["temp"].dims == order
    assert det["trend_coef"].dims == swap(order, ["coef"])


def test_other_baselines_keep_the_input_dimension_order():
    order = ("lat", "time", "lon", "depth")
    ds = make(order)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        periodic = xrMHW.xrMHW_clim(ds, "temp", baseline="periodic",
                                    ref_length=10, update_every=10)
        detrended = xrMHW.xrMHW_clim(ds, "temp", REF, baseline="detrended")
    assert periodic["mhw_threshold"].dims == swap(order, ["period", "doy"])
    assert detrended["mhw_threshold"].dims == swap(order, ["doy"])
    assert detrended["offset_coef"].dims == swap(order, ["coef"])
    for clim in (periodic, detrended):
        events = xrMHW.xrMHW_events(ds, "temp", clim)
        assert events["mhw_intensity"].dims == order


def test_results_do_not_depend_on_the_input_dimension_order():
    ref = xrMHW.xrMHW_func(make(ORDERS[0]), "temp", REF)
    for order in ORDERS[1:]:
        res = xrMHW.xrMHW_func(make(order), "temp", REF)
        for name in ref.data_vars:
            np.testing.assert_array_equal(
                res[name].transpose(*ORDERS[0]).values, ref[name].values)


# --------------------------------------------------------------------------
# Time axis
# --------------------------------------------------------------------------

DAILY = pd.date_range("1990-01-01", "2019-12-31", freq="D")


def bad_axes():
    rng = np.random.default_rng(1)
    shuffled = DAILY[rng.permutation(len(DAILY))]
    missing = DAILY[~((DAILY.year == 2005) & (DAILY.month == 6))]
    repeated = DAILY.insert(100, DAILY[100])
    six_hourly = pd.date_range("1990-01-01", periods=4000, freq="6h")
    monthly = pd.date_range("1990-01-01", "2019-12-01", freq="MS")
    return [(shuffled, "not sorted"), (missing, "missing dates"),
            (repeated, "more than one value per day"),
            (six_hourly, "more than one value per day"),
            (monthly, "missing dates")]


@pytest.mark.parametrize("time,message", bad_axes())
def test_time_axis_that_is_not_daily_raises(time, message):
    ds = series(time)
    with pytest.raises(ValueError, match=message):
        xrMHW.xrMHW_func(ds, "temp", REF)
    with pytest.raises(ValueError, match=message):
        xrMHW.xrMHW_clim(ds, "temp", REF)
    with pytest.raises(ValueError, match=message):
        xrMHW.xrMHW_detrend(ds, "temp", REF)


def test_time_axis_is_checked_in_events_and_in_the_core():
    good = series(DAILY)
    clim = xrMHW.xrMHW_clim(good, "temp", REF)
    missing = DAILY[~((DAILY.year == 2005) & (DAILY.month == 6))]
    with pytest.raises(ValueError, match="missing dates"):
        xrMHW.xrMHW_events(series(missing), "temp", clim)

    # Same first day, last day and length as the daily axis, but not in order:
    # it must not be taken for the daily axis already seen.
    t_ord = np.array([d.toordinal() for d in DAILY])
    temp = good["temp"].values
    xrMHW.detect_mhw_core(t_ord, temp, clim_period=REF)
    mixed = t_ord.copy()
    mixed[[10, 20]] = mixed[[20, 10]]
    with pytest.raises(ValueError, match="not sorted"):
        xrMHW.detect_mhw_core(mixed, temp, clim_period=REF)


def test_daily_axis_at_noon_and_single_day_gap_as_nan_are_accepted():
    ds = series(DAILY + pd.Timedelta("12h"))
    ds["temp"][500] = np.nan
    res = xrMHW.xrMHW_func(ds, "temp", REF)
    assert res["mhw_threshold"].notnull().all()


# --------------------------------------------------------------------------
# Parameter values and names
# --------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs,message", [
    ({"join_method": "pre_filter"}, "join_method"),
    ({"pctile": 150}, "pctile"),
    ({"pctile": 0}, "pctile"),
    ({"min_duration": 0}, "min_duration"),
    ({"max_gap": -1}, "max_gap"),
    ({"smooth_width": 2.5}, "smooth_width"),
    ({"window_half_width": "5"}, "window_half_width"),
    ({"max_gap_interp": -2}, "max_gap_interp"),
])
def test_wrong_parameter_values_raise(kwargs, message):
    ds = series(DAILY)
    with pytest.raises(ValueError, match=message):
        xrMHW.xrMHW_func(ds, "temp", REF, **kwargs)
    with pytest.raises(ValueError, match=message):
        xrMHW.xrMHW_func(ds, "temp", REF, baseline="detrended", **kwargs)


def test_wrong_join_method_raises_in_events_and_in_the_core():
    ds = series(DAILY)
    clim = xrMHW.xrMHW_clim(ds, "temp", REF)
    with pytest.raises(ValueError, match="join_method"):
        xrMHW.xrMHW_events(ds, "temp", clim, join_method="prefilter")
    t_ord = np.array([d.toordinal() for d in DAILY])
    with pytest.raises(ValueError, match="join_method"):
        xrMHW.detect_mhw_core(t_ord, ds["temp"].values, clim_period=REF,
                              join_method="prefilter")


def test_pctile_given_as_a_fraction_warns():
    ds = series(DAILY)
    with pytest.warns(UserWarning, match="percentage"):
        xrMHW.xrMHW_func(ds, "temp", REF, pctile=0.9)
    with pytest.warns(UserWarning, match="percentage"):
        xrMHW.xrMHW_clim(ds, "temp", REF, pctile=0.9)


def test_valid_values_are_recorded_and_do_not_warn():
    ds = series(DAILY)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = xrMHW.xrMHW_func(ds, "temp", REF, join_method="pre-filter",
                               pctile=95, min_duration=3, max_gap=1,
                               smooth_width=np.int64(15))
    assert res.attrs["mhw_join_method"] == "pre-filter"
    assert res.attrs["mhw_percentile"] == 95


def test_unknown_keyword_raises_when_called_even_with_dask():
    ds = make(dask=True)
    with pytest.raises(TypeError, match="min_duraton"):
        xrMHW.xrMHW_func(ds, "temp", REF, min_duraton=5)
    # A parameter of another baseline, without baseline=
    with pytest.raises(TypeError, match="baseline="):
        xrMHW.xrMHW_func(ds, "temp", REF, rate=0.2)


@pytest.mark.parametrize("clim_period", [None, (None, None), (1990,)])
def test_missing_clim_period_raises(clim_period):
    with pytest.raises(ValueError, match="clim_period"):
        xrMHW.xrMHW_func(series(DAILY), "temp", clim_period)


@pytest.mark.parametrize("kwargs", [{"ref_length": 0}, {"update_every": 0},
                                    {"ref_length": 10.5}])
def test_baseline_lengths_must_be_whole_years(kwargs):
    with pytest.raises(ValueError, match="whole number of years"):
        xrMHW.xrMHW_clim(series(DAILY), "temp", baseline="periodic", **kwargs)


def test_clim_period_and_pctile_are_checked_everywhere():
    ds = series(DAILY)
    for func in (xrMHW.xrMHW_func, xrMHW.xrMHW_clim, xrMHW.xrMHW_detrend):
        with pytest.raises(ValueError, match="ends before it starts"):
            func(ds, "temp", (2019, 1990))
        with pytest.raises(ValueError, match="clim_period"):
            func(ds, "temp", (None, None))
    with pytest.raises(ValueError, match="window_half_width"):
        xrMHW.xrMHW_detrend(ds, "temp", REF, window_half_width=-1)
    res = xrMHW.xrMHW_func(ds, "temp", REF, pctile=None)
    assert res.attrs["mhw_percentile"] == 90


def test_variable_without_time_raises():
    ds = series(DAILY).assign(mask=("lat", [1.0, 0.0]))
    with pytest.raises(ValueError, match="no 'time' dimension"):
        xrMHW.xrMHW_func(ds, "mask", REF)


# --------------------------------------------------------------------------
# Baseline years
# --------------------------------------------------------------------------

def test_baseline_partly_outside_the_record_warns_and_is_recorded():
    ds = series(DAILY)
    with pytest.warns(UserWarning, match="uses only 1990-2010"):
        res = xrMHW.xrMHW_func(ds, "temp", (1981, 2010))
    assert res.attrs["mhw_clim_years_used"] == "(1990, 2010)"
    assert res.attrs["mhw_detection_period"] == "(1981, 2010)"
    with pytest.warns(UserWarning, match="uses only 1990-2010"):
        clim = xrMHW.xrMHW_clim(ds, "temp", (1981, 2010))
    events = xrMHW.xrMHW_events(ds, "temp", clim)
    assert events.attrs["mhw_clim_years_used"] == "(1990, 2010)"
    np.testing.assert_array_equal(events["mhw_severity"], res["mhw_severity"])
    with pytest.warns(UserWarning, match="uses only 1990-2010"):
        xrMHW.xrMHW_detrend(ds, "temp", (1981, 2010))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        full = xrMHW.xrMHW_func(ds, "temp", REF)
    assert "mhw_clim_years_used" not in full.attrs


@pytest.mark.parametrize("baseline,kwargs", [
    ("periodic", {"ref_length": 10}), ("shifting", {"window": 10})])
def test_moving_baselines_do_not_record_an_unused_clim_period(baseline, kwargs):
    ds = series(DAILY)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        given = xrMHW.xrMHW_func(ds, "temp", REF, baseline=baseline, **kwargs)
        none = xrMHW.xrMHW_func(ds, "temp", None, baseline=baseline, **kwargs)
    assert given.attrs == none.attrs
    assert "1990, 2019" not in given.attrs["mhw_detection_period"]
    assert "mhw_period_baselines" in given.attrs["mhw_detection_period"]
    assert "mhw_period_baselines" in given.attrs
    xr.testing.assert_equal(given, none)


# --------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------

@pytest.mark.parametrize("units,expected", [
    (None, "degC"), ("degrees_C", "degC"), ("\N{DEGREE SIGN}C", "degC"),
    ("Celsius", "degC"), ("kelvin", "K"), ("K", "K")])
def test_outputs_take_the_temperature_units_of_the_input(units, expected):
    ds = series(DAILY)
    if units is not None:
        ds["temp"].attrs["units"] = units
    clim = xrMHW.xrMHW_clim(ds, "temp", REF)
    for res in (xrMHW.xrMHW_func(ds, "temp", REF),
                xrMHW.xrMHW_events(ds, "temp", clim)):
        assert res["mhw_intensity"].attrs["units"] == expected
        assert res["mhw_cum_intensity"].attrs["units"].startswith(expected + " ")
        assert res["mhw_severity"].attrs["units"] == "1"
        assert res["mhw_duration"].attrs["units"] == "days"
    assert clim["climatology"].attrs["units"] == expected
    assert clim["mhw_threshold"].attrs["units"] == expected


# --------------------------------------------------------------------------
# User-supplied climatology
# --------------------------------------------------------------------------

def test_climatology_with_doy_out_of_order_raises():
    ds = series(DAILY)
    clim = xrMHW.xrMHW_clim(ds, "temp", REF)
    mixed = clim.isel(doy=slice(None, None, -1))
    with pytest.raises(ValueError, match="from 1 to 366"):
        xrMHW.xrMHW_events(ds, "temp", mixed)
    ref = xrMHW.xrMHW_events(ds, "temp", clim)
    xr.testing.assert_identical(
        xrMHW.xrMHW_events(ds, "temp", mixed.sortby("doy")), ref)
    # 366 values without a doy coordinate are still accepted
    xr.testing.assert_equal(
        xrMHW.xrMHW_events(ds, "temp", clim.drop_vars("doy")), ref)


def test_climatology_chunked_along_doy():
    ds = make(dask=True)
    clim = xrMHW.xrMHW_clim(ds, "temp", REF)
    xr.testing.assert_equal(
        xrMHW.xrMHW_events(ds, "temp", clim.chunk({"doy": 100})).compute(),
        xrMHW.xrMHW_events(ds, "temp", clim).compute())

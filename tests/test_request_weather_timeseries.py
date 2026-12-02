"""
Module Name: test_request_weather_timeseries.py
Description: Test ERA5-Land time-series functions of copernicus building block.

Note: 'download_timeseries_data' (download from CDS API) is not tested here. The end-to-end test
builds a time-series archive from the GRIB test files (same grid points and data) and checks that
the time-series path reproduces the GRIB reference outputs.

Licensed under the EUPL, Version 1.2 or - as soon they will be approved
by the European Commission - subsequent versions of the EUPL (the "Licence").
"""

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from copernicus.get_weather_data import DATA_VAR_SPECS
from copernicus.request_weather_data import (
    accumulate_since_utc_day_start,
    configure_timeseries_request,
    construct_months_list,
    construct_timeseries_request,
    get_timeseries_date_range,
    read_timeseries_archive,
    timeseries_to_hourly,
    weather_timeseries_to_txt_file,
)
from copernicus.utils import get_area_coordinates

TEST_FILES = Path("weatherDataTestFiles")
COORDINATES = {"lat": 51.3919, "lon": 11.8787}
AREA = {"lat_start": 51.3, "lat_end": 51.4, "lon_start": 11.8, "lon_end": 11.9}


def _write_archive(path, frames):
    """Write {csv name: dataframe} as CSV files into a ZIP archive, as returned by CDS."""
    with zipfile.ZipFile(path, "w") as archive:
        for name, frame in frames.items():
            archive.writestr(name, frame.to_csv(index=False))


def _grid_frame(times, short_name, value_function):
    """Long-format area CSV (valid_time, latitude, longitude, value) for the four test grid points."""
    rows = []
    for time in times:
        for lat in (AREA["lat_start"], AREA["lat_end"]):
            for lon in (AREA["lon_start"], AREA["lon_end"]):
                rows.append(
                    (
                        time.strftime("%Y-%m-%d %H:%M:%S"),
                        lat,
                        lon,
                        value_function(time, lat, lon),
                    )
                )
    return pd.DataFrame(
        rows, columns=["valid_time", "latitude", "longitude", short_name]
    )


def test_get_timeseries_date_range():
    assert get_timeseries_date_range(construct_months_list([2024])) == (
        "2023-11-30",
        "2025-01-31",
    )
    assert get_timeseries_date_range(construct_months_list([2023, 2024])) == (
        "2022-11-30",
        "2025-01-31",
    )
    assert get_timeseries_date_range(construct_months_list([2024], [3, 4])) == (
        "2024-01-31",
        "2024-05-31",
    )


def test_construct_timeseries_request():
    request = construct_timeseries_request(
        AREA, "2023-11-30", "2025-01-31", ["2m_temperature"]
    )

    assert request == {
        "variable": ["2m_temperature"],
        "area": [51.45, 11.75, 51.25, 11.95],
        "date": ["2023-11-30/2025-01-31"],
        "data_format": "csv",
    }


def test_configure_timeseries_request(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    request, file_name = configure_timeseries_request(
        DATA_VAR_SPECS,
        get_area_coordinates([COORDINATES]),
        construct_months_list([2024]),
    )

    assert request["variable"] == [
        specs["long_name"] for specs in DATA_VAR_SPECS.values()
    ]
    assert file_name == Path(
        "weatherDataRaw",
        "lat51.3_51.4_lon11.8_11.9__2023-11-30_2025-01-31__hourly__timeseries.zip",
    )


def test_accumulate_since_utc_day_start():
    times = pd.date_range("2024-01-01 01:00", "2024-01-03 00:00", freq="h")
    accumulated = accumulate_since_utc_day_start(np.ones(len(times)), times)

    # Value at 00:00 UTC is the total of the previous day, then accumulation restarts
    assert accumulated[0] == 1
    assert accumulated[22] == 23  # 2024-01-01 23:00
    assert accumulated[23] == 24  # 2024-01-02 00:00
    assert accumulated[24] == 1  # 2024-01-02 01:00
    assert accumulated[-1] == 24  # 2024-01-03 00:00


def test_read_timeseries_archive_point_and_area_layouts(tmp_path):
    archive = tmp_path / "series.zip"
    _write_archive(
        archive,
        {
            "point.csv": pd.DataFrame(
                {
                    "valid_time": ["2024-01-01 00:00:00"],
                    "t2m": [273.15],
                    "latitude": [51.4],
                    "longitude": [11.9],
                }
            ),
            "area.csv": pd.DataFrame(
                {
                    "valid_time": ["2024-01-01 00:00:00"],
                    "latitude": [51.4],
                    "longitude": [11.9],
                    "tp": [0.001],
                }
            ),
        },
    )
    series = read_timeseries_archive(archive, ["t2m", "tp"])

    assert series["t2m"]["value"].tolist() == [273.15]
    assert series["tp"]["value"].tolist() == [0.001]
    with pytest.raises(ValueError, match="does not contain variable"):
        read_timeseries_archive(archive, ["ssrd"])


def test_timeseries_to_hourly_interpolates_and_accumulates(tmp_path):
    months_list = construct_months_list([2024], [6])
    start, end = get_timeseries_date_range(months_list)
    times = pd.date_range(
        pd.Timestamp(start) + pd.Timedelta(hours=1),
        pd.Timestamp(end) + pd.Timedelta(hours=23),
        freq="h",
    )
    # Linear field in latitude and longitude: bilinear interpolation reproduces it exactly
    series = {
        "t2m": _grid_frame(
            times,
            "t2m",
            lambda t, lat, lon: 280 + 10 * (lat - 51.3) + 20 * (lon - 11.8),
        ),
        "tp": _grid_frame(times, "tp", lambda t, lat, lon: 0.001),
        "ssrd": _grid_frame(times, "ssrd", lambda t, lat, lon: 3600.0),
    }
    series = {
        name: frame.rename(columns={name: "value"}).assign(
            valid_time=lambda f: pd.to_datetime(f["valid_time"])
        )
        for name, frame in series.items()
    }

    hourly = timeseries_to_hourly(
        series, DATA_VAR_SPECS, COORDINATES, AREA, months_list, pd.Timedelta(hours=1)
    )

    expected_temperature = (
        280
        + 10 * (COORDINATES["lat"] - 51.3)
        + 20 * (COORDINATES["lon"] - 11.8)
        - 273.15
    )
    assert hourly["Valid time"].iloc[0] == "2024-05-01T00:00+00:00"
    assert hourly["Local time"].iloc[0] == "2024-05-01T01:00+01:00"
    assert hourly["Valid time"].iloc[-1] == "2024-07-31T23:00+00:00"
    np.testing.assert_allclose(hourly["Temperature[degC]"], expected_temperature)
    # 1 mm per hour, accumulated since previous 00:00 UTC: 24 mm at 00:00, 1 mm at 01:00
    assert hourly["Precipitation[mm] (acc.)"].iloc[0] == pytest.approx(24)
    assert hourly["Precipitation[mm] (acc.)"].iloc[1] == pytest.approx(1)

    # A missing corner grid point or missing hours are reported instead of interpolating wrongly
    incomplete = dict(series, t2m=series["t2m"][series["t2m"]["longitude"] != 11.9])
    with pytest.raises(ValueError, match="grid points around the location"):
        timeseries_to_hourly(
            incomplete,
            DATA_VAR_SPECS,
            COORDINATES,
            AREA,
            months_list,
            pd.Timedelta(hours=1),
        )
    short = dict(
        series, tp=series["tp"][series["tp"]["valid_time"] < pd.Timestamp("2024-07-15")]
    )
    with pytest.raises(ValueError, match="incomplete"):
        timeseries_to_hourly(
            short, DATA_VAR_SPECS, COORDINATES, AREA, months_list, pd.Timedelta(hours=1)
        )


def _timeseries_archive_from_grib(archive_path, months_list):
    """
    Build a time-series archive from the GRIB test files: same grid points and values, with
    accumulated variables converted to hourly amounts (hour ending at valid time).
    """
    frames = {}

    for specs in DATA_VAR_SPECS.values():
        short_name = specs["short_name"]
        pieces = []

        for year, month_str in months_list:
            grib_file = (
                TEST_FILES
                / f"lat51.3_51.4_lon11.8_11.9__{year}_{month_str}__hourly.grib"
            )
            with xr.open_dataset(
                grib_file,
                engine="cfgrib",
                decode_timedelta=xr.coders.CFDatetimeCoder,
                backend_kwargs={
                    "indexpath": ""
                },  # do not write .idx files next to the test data
            ) as data:
                values = data[short_name].values.reshape(
                    -1, data.sizes["latitude"], data.sizes["longitude"]
                )
                valid = pd.to_datetime(data["valid_time"].values.flatten())
                pieces.append(
                    xr.DataArray(
                        values[
                            23:-1
                        ],  # same valid range as the GRIB reader (first day 00:00 to last 23:00)
                        coords={
                            "valid_time": valid[23:-1],
                            "latitude": data["latitude"].values,
                            "longitude": data["longitude"].values,
                        },
                        dims=["valid_time", "latitude", "longitude"],
                    )
                )

        grid = xr.concat(pieces, dim="valid_time").astype("float64")

        if "(acc.)" in specs["col_name_hourly"]:
            # De-accumulate: amount for the hour ending at t
            hourly = grid.diff("valid_time")
            restart = grid["valid_time"].dt.hour[1:] == 1
            hourly = xr.where(restart, grid.isel(valid_time=slice(1, None)), hourly)
            # The first value (00:00 UTC of the first day) is the previous day's total: put it into the
            # hour ending at 00:00 and add zero amounts for the earlier hours of that previous day.
            previous_day = pd.date_range(
                grid["valid_time"].values[0] - pd.Timedelta(hours=23),
                periods=23,
                freq="h",
            )
            zeros = xr.zeros_like(grid.isel(valid_time=slice(0, 23))).assign_coords(
                valid_time=previous_day
            )
            grid = xr.concat(
                [zeros, grid.isel(valid_time=slice(0, 1)), hourly], dim="valid_time"
            )
        else:
            previous_day = pd.date_range(
                grid["valid_time"].values[0] - pd.Timedelta(hours=23),
                periods=23,
                freq="h",
            )
            filler = grid.isel(valid_time=[0] * 23).assign_coords(
                valid_time=previous_day
            )
            grid = xr.concat([filler, grid], dim="valid_time")

        frame = grid.to_dataframe(name=short_name).reset_index()
        frame["valid_time"] = frame["valid_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
        frames[f"reanalysis-era5-land-timeseries-{short_name}.csv"] = frame[
            ["valid_time", "latitude", "longitude", short_name]
        ]

    _write_archive(archive_path, frames)


def test_weather_timeseries_to_txt_file_reproduces_grib_reference(tmp_path):
    months_list = construct_months_list([1998])
    archive = tmp_path / "timeseries.zip"
    _timeseries_archive_from_grib(archive, months_list)

    weather_timeseries_to_txt_file(
        DATA_VAR_SPECS,
        COORDINATES,
        months_list,
        archive,
        get_area_coordinates([COORDINATES]),
        target_folder=tmp_path,
    )

    stem = "lat51.391900_lon11.878700__1998-01-01_1998-12-31"
    for generated, reference in [
        (f"{stem}__weather.txt", f"example_grib_area__{stem}__weather.txt"),
        (
            f"{stem}__hourly__timeseries.txt",
            f"example_grib_area__{stem}__hourly__grib.txt",
        ),
    ]:
        new = pd.read_csv(tmp_path / generated, sep="\t", encoding="utf-8")
        ref = pd.read_csv(TEST_FILES / reference, sep="\t", encoding="utf-8")
        assert list(new.columns) == list(ref.columns)
        assert len(new) == len(ref)
        for column in ref.columns:
            if ref[column].dtype == object:
                assert new[column].tolist() == ref[column].tolist()
            else:
                # Identical source values; only float rounding of the (re-)accumulation may differ
                np.testing.assert_allclose(
                    new[column], ref[column], rtol=1e-6, atol=2e-5
                )

    protocol = pd.read_csv(
        tmp_path / f"{stem}__hourly__timeseries__data_query_protocol.txt", sep="\t"
    )
    assert len(protocol) == len(months_list)
    assert protocol["info"].str.contains("reanalysis-era5-land-timeseries").all()

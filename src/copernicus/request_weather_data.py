"""
Module Name: request_weather_data.py
Description: Functions for downloading and extracting selected weather data at given location
             (0.1° x 0.1° spatial resolution) for desired time periods, at hourly
             resolution, from Copernicus ERA5-Land dataset.

Developed in the BioDT project by Thomas Banitz (UFZ) with contributions by Franziska Taubert (UFZ)
and Tuomas Rossi (CSC).

Copyright (C) 2024
- Helmholtz Centre for Environmental Research GmbH - UFZ, Germany
- CSC - IT Center for Science Ltd., Finland

Licensed under the EUPL, Version 1.2 or - as soon they will be approved
by the European Commission - subsequent versions of the EUPL (the "Licence").
You may not use this work except in compliance with the Licence.

You may obtain a copy of the Licence at:
https://joinup.ec.europa.eu/software/page/eupl

This project has received funding from the European Union's Horizon Europe Research and Innovation
Programme under grant agreement No 101057437 (BioDT project, https://doi.org/10.3030/101057437).
The authors acknowledge the EuroHPC Joint Undertaking and CSC - IT Center for Science Ltd., Finland
for awarding this project access to the EuroHPC supercomputer LUMI, hosted by CSC - IT Center for
Science Ltd., Finland and the LUMI consortium through a EuroHPC Development Access call.

Data source:
    ERA5-Land hourly data from 1950 to present:
    - Muñoz Sabater, J. (2019):
      ERA5-Land hourly data from 1950 to present.
      Copernicus Climate Change Service (C3S) Climate Data Store (CDS). https://doi.org/10.24381/cds.e2161bac
    - Website: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land
    - Documentation: https://confluence.ecmwf.int/display/CKB/ERA5-Land%3A+data+documentation
    - Full Licence to Use Copernicus Products: https://apps.ecmwf.int/datasets/licences/copernicus/
    - Access via Climate Data Store (CDS) Application Program Interface (API):
        - URL: https://cds.climate.copernicus.eu/api
        - Documentation: https://cds.climate.copernicus.eu/how-to-api
        - Python package 'cdsapi': https://pypi.org/project/cdsapi/
        - Access to the CDS API requires:
            - An ECMWF account (https://www.ecmwf.int/)
            - Agreement to the Terms of Use of the "ERA5-Land hourly data from 1950 to present" data set
            - A CDS API personal access token (usually put in a '$HOME/.cdsapirc' file)
            - See detailed instructions at: https://cds.climate.copernicus.eu/how-to-api
"""

import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import cdsapi
import netCDF4
import numpy as np
import pandas as pd
import xarray as xr
from netCDF4 import num2date
from scipy.interpolate import griddata

from copernicus import convert_weather_data as cwd
from copernicus import utils as ut
from copernicus.logger_config import logger


def construct_months_list(years, months=list(range(1, 13))):
    """
    Construct a list of year-month pairs.

    Parameters:
        years (list of int): List of years.
        months (list of int): List of months (default is 1 to 12, no other option if more than one year).

    Returns:
        list of tuples: List of (year, month_string) tuples representing all combinations
            of years and months in the input lists, plus months before first and after last month,
            with ranges of four months for each full year ('01-04', '05-08', '09-12').
    """
    months_list = []

    # Check years and months input lists for correctness and for gaps
    years = list(np.unique(years))
    months = list(np.unique(months))

    if months[0] < 1 or months[-1] > 12:
        try:
            raise ValueError(
                f"Month has invalid entries ({months}). Please provide only values between 1 and 12!"
            )
        except ValueError as e:
            logger.error(e)
            raise

    if years != list(range(years[0], years[-1] + 1)):
        try:
            raise ValueError(
                f"Years list has gaps ({years}). Please provide consecutive years!"
            )
        except ValueError as e:
            logger.error(e)
            raise

    if len(years) > 1:
        # Force complete months list if more than one year
        if months != list(range(1, 13)):
            logger.info(
                f"All months required for multiple years. Replacing months list ({months}) by [1, 2, ... 12]."
            )
            months = list(range(1, 13))
    else:
        if months != list(range(months[0], months[-1] + 1)):
            try:
                raise ValueError(
                    f"Month list has gaps ({months}). Please provide consecutive months!"
                )
            except ValueError as e:
                logger.error(e)
                raise

    for year in years:
        # Add month before first month of first year (can be December of previous year)
        if year == years[0]:
            if months[0] > 1:
                months_list.append((year, f"{months[0] - 1:02}"))
            else:
                months_list.append((year - 1, "12"))

        # Add all months, combine always 4 months if full year
        if months == list(range(1, 13)):
            for month in range(1, 13, 4):
                months_list.append((year, f"{month:02}-{month + 3:02}"))
        else:
            for month in months:
                months_list.append((year, f"{month:02}"))

        # Add month after last month of last year (can be January of next year)
        if year == years[-1]:
            if months[-1] < 12:
                months_list.append((year, f"{months[-1] + 1:02}"))
            else:
                months_list.append((year + 1, "01"))

    return months_list


def construct_request(
    area_coordinates,
    year,
    month_str,
    variables,
    *,
    data_format="grib",
):
    """
    Construct data request.

    Parameters:
        area_coordinates (dict): Dictionary with 'lat_start', 'lat_end', 'lon_start', and 'lon_end' keys
          ({'lat_start': float, 'lat_end': float, 'lon_start': float, 'lon_end': float}).
        year (int): Year for the data request.
        month_str (str): Month(s) for the data request, can be one (e.g. '03')
            or a range of months (e.g. '01-04').
        variables (list): List of variables to request.
        data_format (str): Data format ('grib' (default), 'netcdf' (netCDF4), or 'netcdf_legacy' to get
            output in the format of the CDS API before their update in 24-09).

    Returns:
        dict: Dictionary representing the data request parameters.
    """
    # Fragments for daily requests in commits before 2023-11-08.

    # Notes on GRIB versus NetCDF data format:
    # - download/queuing times seem similar
    # - max number of items per request is the same
    # - raw data files are larger for GRIB
    # - GRIB is recommended option by CDS,
    #   cf. https://confluence.ecmwf.int/display/CKB/GRIB+to+netCDF+conversion+on+new+CDS+and+ADS+systems
    # - GRIB data use a reduced Gaussian grid for quasi-uniform spacing around the globe,
    #   cf. https://confluence.ecmwf.int/display/CKB/ERA5%3A+What+is+the+spatial+reference
    # - NetCDF area data already come mapped to a regular grid by interpolation,
    #   this means we then interpolate again for single points (double interpolation)
    # - NetCDF single point data get interpolated directly from the reduced Gaussian grid,
    #   but this needs separate requests for each point (not efficient for many clustered points)

    month_formatted = ut.format_month_str(month_str)
    request = {
        "variable": variables,
        "product_type": "reanalysis",
        "grid": "0.1/0.1",
        "area": [  # works also with exact location as lower and upper bounds of area
            area_coordinates["lat_start"],
            area_coordinates["lon_start"],
            area_coordinates["lat_end"],
            area_coordinates["lon_end"],
        ],
        "data_format": data_format,
        "day": [f"{d:02}" for d in range(1, 32)],  # works also for shorter months
        "year": str(year),
        "month": month_formatted,
        "time": [f"{index:02}:00" for index in range(24)],
        "download_format": "unarchived",
    }

    return request


def configure_data_requests(
    data_var_specs,
    area_coordinates,
    months_list,
    *,
    data_format="grib",
    coordinate_digits=6,
):
    """
    Configure data requests.

    Parameters:
        data_var_specs (dict): Dictionary of variable specifications.
        area_coordinates (dict): Dictionary with 'lat_start', 'lat_end', 'lon_start', and 'lon_end' keys
          ({'lat_start': float, 'lat_end': float, 'lon_start': float, 'lon_end': float}).
        months_list (list): List of (year, month_str) pairs, 'month_str' can be one (e.g. '03')
            or range of months (e.g. '01-04').
        data_format (str): Data format ('grib' or 'netcdf', default is 'grib').
        coordinate_digits (int): Number of digits for coordinates in file name (default is 6).

    Returns:
        list: List of data requests and corresponding file names.
    """
    # Fragments for daily requests in commits before 2023-11-08.

    data_requests = []
    var_names = list(data_var_specs.keys())
    long_names = [data_var_specs[key]["long_name"] for key in var_names]

    for year, month_str in months_list:
        request = construct_request(
            area_coordinates,
            year,
            month_str,
            long_names,  # requested variables
            data_format=data_format,
        )
        file_name = ut.construct_weather_data_file_name(
            area_coordinates,
            folder="weatherDataRaw",
            data_format=data_format,
            time_specifier=f"{year}_{month_str}",
            data_specifier="hourly",
            precision=coordinate_digits,
        )
        data_requests.append((request, file_name))

    return data_requests


def download_weather_data(
    data_requests, *, force_request=False, date_cutoff="2025-01-01", upload_opendap=True
):
    """
    Download weather data from CDS API.

    Parameters:
        data_requests (list): List of tuples, each containing a data request dictionary and the corresponding file name.
        force_request (bool): Force download of data even if file already exists (default is False).
        date_cutoff (str): Earliest valid date for existing data to be used, in 'YYYY-MM-DD' format
            (default is '2025-01-01').
        upload_opendap (bool): Upload the newly requested file to opendap server (requires permission, default is True).

    Returns:
        str: URL of CDS API client.
    """
    # Fragments for daily requests in commits before 2023-11-08.

    # Create folder for raw data if missing (all files in request list have the same folder)
    Path(data_requests[0][1]).parent.mkdir(parents=True, exist_ok=True)

    # Parse date_cutoff to datetime timestamp
    try:
        date_cutoff = datetime.strptime(date_cutoff, "%Y-%m-%d").timestamp()
    except ValueError:
        try:
            raise ValueError(
                f"Invalid format ('{date_cutoff}'). Please provide earliest valid date for "
                "existing weather data files as 'YYYY-MM-DD'!"
            )
        except ValueError as e:
            logger.error(e)
            raise

    client = cdsapi.Client()

    for request, file_name in data_requests:
        # Try download data from opendap if local file not found or is older than cutoff date
        if not force_request and (
            not file_name.is_file() or os.path.getmtime(file_name) < date_cutoff
        ):
            ut.download_file_opendap(
                file_name.name, file_name.parent.name, file_name.parent
            )

        # Request data from CDS API if forced or file still not found or is older than cutoff date
        if (
            force_request
            or not file_name.is_file()
            or os.path.getmtime(file_name) < date_cutoff
        ):
            client.retrieve("reanalysis-era5-land", request, file_name)

            if upload_opendap:
                # Try upload the newly requested file to opendap server (requires permission)
                ut.upload_file_opendap(file_name, file_name.parent.name)

    return client.url


def weather_data_to_txt_file(
    data_var_specs,
    coordinates,
    months_list,
    *,
    area_coordinates=None,
    coordinate_digits=6,
    final_time_resolution="daily",
    target_folder="weatherDataPrepared",
    data_format="grib",
    data_source="https://cds.climate.copernicus.eu/api",
):
    """
    Process and write weather data to .txt files, considering time zone shifts (full hours only).

    Parameters:
        data_var_specs (dict): Dictionary of variable specifications.
        coordinates (dict): Location as dictionary with 'lat' and 'lon' keys ({'lat': float, 'lon': float}).
        months_list (list): List of (year, month_str) pairs, 'month_str' can be one (e.g. '03')
            or a range of months (e.g. '01-04').
        area_coordinates (dict): Area of raw weather data with 'lat_start', 'lat_end', 'lon_start', and
            'lon_end' keys ({'lat_start': float, 'lat_end': float, 'lon_start': float, 'lon_end': float}).
            If None, the area is defined by the location coordinates. (default is None).
        grid_resolution (float): Spatial grid resolution for area data (default is 0.1).
        final_time_resolution (str): Temporal resolution for final .txt file ('hourly' or 'daily', default is 'daily').
        target_folder (str or Path): Target folder for .txt files (default is 'weatherDataPrepared').
        data_format (str): Data format ('grib' or 'netcdf', default is 'grib').
        data_source (str): URL used in data requests (default is 'https://cds.climate.copernicus.eu/api').
    """
    # Fragments for daily requests (toolbox version before CDS update) in commits before 2023-11-08.
    # Requests from dataset "reanalysis-era5-single-levels" in commits before 2024-01.
    # PET reading from CDS in commits before 2024-01.
    # PET calculation by FAO-56 Penman-Monteith equation in commits before 2024-10.

    col_names = [entries["col_name_hourly"] for entries in data_var_specs.values()]
    data_hourly = pd.DataFrame(columns=["Valid time", "Local time"] + col_names)
    var_names = list(data_var_specs.keys())
    data_query_protocol = []
    years_to_check = np.unique([item[0] for item in months_list])
    tz_offset = ut.get_time_zone(
        coordinates, return_as_offset=True, years=years_to_check
    )
    tz_label = ut.format_offset(tz_offset, add_utc=False)
    single_point_data = False

    if area_coordinates is None:
        # Single point data (no area coordinates provided)
        single_point_data = True
        area_coordinates = ut.get_area_coordinates(
            [coordinates], resolution=0, map_to_grid=False
        )

    if data_format == "netcdf":
        for year, month_str in months_list:
            file_name = ut.construct_weather_data_file_name(
                area_coordinates,
                folder="weatherDataRaw",
                data_format=data_format,
                time_specifier=f"{year}_{month_str}",
                data_specifier="hourly",
                precision=coordinate_digits,
            )

            # Open netCDF4 file and extract variables
            with netCDF4.Dataset(file_name) as data_raw:
                history = getattr(data_raw, "history")
                time_stamp, extra_info = history.split(" ", 1)
                data_query_protocol.append(
                    [year, month_str, data_source, time_stamp + "+00:00", extra_info]
                )

                # Init data frame with time data
                valid_time = data_raw.variables["valid_time"]
                valid_time = num2date(
                    valid_time[:], valid_time.units
                )  # CDS times are UTC
                local_time = (
                    valid_time + tz_offset
                )  # local time, but w/o daylight saving time
                data_temp = pd.DataFrame(
                    {
                        "Valid time": [
                            t.isoformat(timespec="minutes") + "+00:00"
                            for t in valid_time
                        ],
                        "Local time": [
                            t.isoformat(timespec="minutes") + tz_label
                            for t in local_time
                        ],
                    }
                )

                if not single_point_data:
                    # Meshgrid of latitude and longitude
                    # (works for increasing and decreasing latitudes and longitudes,
                    # but should be obtained from data file to get correct order)
                    lon_values = data_raw.variables["longitude"][:]
                    lat_values = data_raw.variables["latitude"][:]
                    lon_grid, lat_grid = np.meshgrid(lon_values, lat_values)
                    grid_points = (lat_grid.flatten(), lon_grid.flatten())

                # Collect and convert hourly data from data_raw
                for var_name in var_names:
                    # Extract the data for the variable of interest
                    data_var = data_raw.variables[
                        data_var_specs[var_name]["short_name"]
                    ][:]

                    if single_point_data:
                        data_values = data_var.flatten()
                    else:
                        # Perform bilinear interpolation for each time step
                        data_values = []

                        for time_step in range(data_var.shape[0]):
                            data_slice = data_var[time_step, :, :]
                            interpolated_value = griddata(
                                grid_points,  # points
                                data_slice.flatten(),  # values
                                (
                                    coordinates["lat"],
                                    coordinates["lon"],
                                ),  # point of interest
                                method="linear",
                            )
                            data_values.append(interpolated_value)

                    # Convert values to numpy array, and to target units
                    data_values = np.array(data_values)
                    converted_values = cwd.convert_units(
                        data_values, data_var_specs[var_name]["unit_conversion"]
                    )
                    data_temp[data_var_specs[var_name]["col_name_hourly"]] = (
                        converted_values
                    )

            if not data_hourly.empty:
                data_hourly = pd.concat([data_hourly, data_temp], ignore_index=True)
            else:
                data_hourly = data_temp

    elif data_format == "grib":
        # Note: GRIB data come with last day of previous month as first entry,
        #       but contain NANs for:
        #       - all hourly values of first day except last value
        #       - last value of last day
        #       --> omitting these values for consistent concatenation of time series
        # Option: consider xr.merge or xr.open_mfdataset to combine several files to one time series?
        start_hours_skipped = 23
        end_hours_skipped = 1
        nan_warn_threshold = 50

        for year, month_str in months_list:
            file_name = ut.construct_weather_data_file_name(
                area_coordinates,
                folder="weatherDataRaw",
                data_format=data_format,
                time_specifier=f"{year}_{month_str}",
                data_specifier="hourly",
                precision=coordinate_digits,
            )

            # Get file creation time (or modification time if creation time is not available)
            time_stamp = (
                datetime.fromtimestamp(os.path.getctime(file_name))
                .astimezone(timezone.utc)  # convert to UTC
                .isoformat(timespec="seconds")
            )

            # Open GRIB file and extract variables
            with xr.open_dataset(
                file_name, engine="cfgrib", decode_timedelta=xr.coders.CFDatetimeCoder
            ) as data_raw:
                # Get extra info from history attribute
                extra_info = getattr(data_raw, "history").split(" ", 1)[1]
                data_query_protocol.append(
                    [year, month_str, data_source, time_stamp, extra_info]
                )

                # Init data frame with time data flattened to one-dimensional array
                valid_time = data_raw.variables["valid_time"].values.flatten()[
                    start_hours_skipped:-end_hours_skipped
                ]
                data_temp = pd.DataFrame(
                    {
                        "Valid time": [
                            pd.to_datetime(t).isoformat(timespec="minutes") + "+00:00"
                            for t in valid_time  # CDS times are UTC
                        ],
                        "Local time": [
                            (pd.to_datetime(t) + tz_offset).isoformat(
                                timespec="minutes"
                            )
                            + tz_label  # local time, but w/o daylight saving time
                            for t in valid_time
                        ],
                    }
                )

                # Extract data for the variable of interest, and the coordinates
                for var_name in var_names:
                    data_var = getattr(data_raw, data_var_specs[var_name]["short_name"])
                    data_values = data_var.interp(
                        latitude=coordinates["lat"], longitude=coordinates["lon"]
                    ).values.flatten()  # default linear interpolation, enough points for cubic is not guaranteed

                    # Check for non-NaN values, should be equal to range used for valid time, but NaNs may occur in raw data
                    nan_indexes = np.isnan(data_values)

                    if any(nan_indexes[start_hours_skipped:-end_hours_skipped]):
                        nan_times = data_temp["Valid time"][
                            np.where(
                                nan_indexes[start_hours_skipped:-end_hours_skipped]
                            )[0]
                        ]

                        if len(nan_times) < nan_warn_threshold:
                            logger.warning(
                                f"Data values for '{var_name}' in {month_str} {year} contain NaNs at time points for which values were expected "
                                f"({len(nan_times)} time points: {', '.join([t for t in nan_times])}).",
                            )
                        else:
                            logger.warning(
                                f"Data values for '{var_name}' in {month_str} {year} contain NaNs at time points for which values were expected "
                                f"({len(nan_times)} time points).",
                            )

                    if not (
                        all(nan_indexes[:start_hours_skipped])
                        and all(nan_indexes[-end_hours_skipped:])
                    ):
                        try:
                            raise ValueError(
                                f"Data values for '{var_name}' in {month_str} {year} contain values at time points for which NaNs were expected."
                            )
                        except ValueError as e:
                            logger.error(e)
                            raise

                    # Convert values to numpy array, and to target units
                    data_values = np.array(
                        data_values[start_hours_skipped:-end_hours_skipped]
                    )
                    converted_values = cwd.convert_units(
                        data_values, data_var_specs[var_name]["unit_conversion"]
                    )
                    data_temp[data_var_specs[var_name]["col_name_hourly"]] = (
                        converted_values
                    )

            if not data_hourly.empty:
                data_hourly = pd.concat([data_hourly, data_temp], ignore_index=True)
            else:
                data_hourly = data_temp

    write_prepared_weather_data(
        data_hourly,
        data_var_specs,
        coordinates,
        months_list,
        tz_offset,
        data_query_protocol=data_query_protocol,
        final_time_resolution=final_time_resolution,
        target_folder=target_folder,
        data_specifier="hourly__" + data_format,
    )


def write_prepared_weather_data(
    data_hourly,
    data_var_specs,
    coordinates,
    months_list,
    tz_offset,
    *,
    data_query_protocol=None,
    final_time_resolution="daily",
    target_folder="weatherDataPrepared",
    data_specifier="hourly__grib",
):
    """
    Trim hourly data to complete local days, write hourly .txt file (and data query protocol),
    and convert to daily data if needed.

    Parameters:
        data_hourly (dataframe): Hourly data from 00:00 UTC of the first day of the first entry of
            'months_list' to 23:00 UTC of the last day of the last entry, with accumulated variables
            as accumulated since the previous 00:00 UTC (value at 00:00 UTC = total of the previous day).
        data_var_specs (dict): Dictionary of variable specifications.
        coordinates (dict): Location as dictionary with 'lat' and 'lon' keys ({'lat': float, 'lon': float}).
        months_list (list): List of (year, month_str) pairs used for the data.
        tz_offset (timedelta): Offset of local time zone to UTC (full hours only).
        data_query_protocol (list): Rows for the data query protocol file (default is None).
        final_time_resolution (str): Temporal resolution for final .txt file ('hourly' or 'daily', default is 'daily').
        target_folder (str or Path): Target folder for .txt files (default is 'weatherDataPrepared').
        data_specifier (str): Data specifier for the hourly file name (default is 'hourly__grib').
    """
    # Remove all data before 00:00 local time at first day (no time gaps in data was checked in construct_months_list)
    tz_offset_hours = int(tz_offset.total_seconds() / 3600)
    len_month_start = ut.get_days_in_month(months_list[0][0], int(months_list[0][1]))
    data_hourly = data_hourly.iloc[len_month_start * 24 - tz_offset_hours :]

    # Remove all data after 00:00 local time at last day + 1 (no time gaps in data was checked in construct_months_list)
    len_month_end = ut.get_days_in_month(months_list[-1][0], int(months_list[-1][1]))
    data_hourly = data_hourly.iloc[: -len_month_end * 24 + 1 - tz_offset_hours]

    # Save DataFrame to .txt file, create data directory if missing
    time_range = (
        f"{data_hourly['Local time'].values[0].split('T')[0]}"
        f"_{data_hourly['Local time'].values[-2].split('T')[0]}"
    )
    file_name = ut.construct_weather_data_file_name(
        coordinates,
        folder=target_folder,
        data_format="txt",
        time_specifier=time_range,
        data_specifier=data_specifier,
    )
    data_hourly.to_csv(
        file_name, sep="\t", index=False, float_format="%.6f", na_rep="nan"
    )
    logger.info("Text file with hourly resolution prepared.")

    # Save data query protocal if existing
    if data_query_protocol:
        file_name = file_name.with_name(
            file_name.stem + "__data_query_protocol" + file_name.suffix
        )
        ut.list_to_file(
            data_query_protocol,
            file_name,
            column_names=["year", "month", "data_source", "time_stamp", "info"],
        )

    # Convert hourly to daily data if needed (e.g. for grassland model)
    if final_time_resolution == "daily":
        cwd.hourly_to_daily(
            data_hourly,
            data_var_specs,
            coordinates,
            tz_offset_hours=tz_offset_hours,
            target_folder=target_folder,
        )


# ---------------------------------------------------------------------------------------------
# ERA5-Land hourly time-series (dataset "reanalysis-era5-land-timeseries")
#
# The time-series dataset serves complete hourly series for single grid points from an
# optimised store, typically within a minute for several years, instead of the queued
# gridded requests above (3N + 2 requests for N years). Requesting the grid cell around a
# location returns its corner grid points, which are interpolated exactly as the gridded data
# (bilinear, xarray .interp). Differences to the gridded data:
# - accumulated variables come as hourly amounts for the hour ending at 'valid_time'; they are
#   re-accumulated since the previous 00:00 UTC to match the gridded data layout;
# - one request covers the full time range, data come as CSV inside a ZIP archive.
# ---------------------------------------------------------------------------------------------

TIMESERIES_DATASET = "reanalysis-era5-land-timeseries"
TIMESERIES_GRID_RESOLUTION = 0.1


def get_timeseries_date_range(months_list):
    """
    Get the date range to request from the time-series dataset for a months list.

    Parameters:
        months_list (list): List of (year, month_str) pairs, 'month_str' can be one (e.g. '03')
            or a range of months (e.g. '01-04').

    Returns:
        tuple: (start_date, end_date) as 'YYYY-MM-DD' strings. The start date is the day before the
            first month, so that the accumulated values at 00:00 UTC of the first day can be formed.
    """
    first_year, first_month_str = months_list[0]
    last_year, last_month_str = months_list[-1]
    first_month = int(first_month_str.split("-")[0])
    last_month = int(last_month_str.split("-")[-1])
    start_date = pd.Timestamp(year=first_year, month=first_month, day=1) - pd.Timedelta(
        days=1
    )
    end_date = pd.Timestamp(
        year=last_year,
        month=last_month,
        day=ut.get_days_in_month(last_year, last_month),
    )

    return start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")


def construct_timeseries_request(area_coordinates, start_date, end_date, variables):
    """
    Construct a request for the ERA5-Land time-series dataset.

    Parameters:
        area_coordinates (dict): Grid cell with 'lat_start', 'lat_end', 'lon_start', and 'lon_end' keys
            (grid point coordinates, e.g. from utils.get_area_coordinates with map_to_grid=True).
        start_date (str): First date ('YYYY-MM-DD').
        end_date (str): Last date ('YYYY-MM-DD').
        variables (list): List of variables to request.

    Returns:
        dict: Dictionary representing the data request parameters.
    """
    # The area is extended by half a grid step in each direction, so that the requested box
    # contains the corner grid points regardless of how the service treats its boundaries.
    margin = TIMESERIES_GRID_RESOLUTION / 2
    lat_values = [area_coordinates["lat_start"], area_coordinates["lat_end"]]
    lon_values = [area_coordinates["lon_start"], area_coordinates["lon_end"]]
    request = {
        "variable": variables,
        "area": [  # north, west, south, east
            round(max(lat_values) + margin, 2),
            round(min(lon_values) - margin, 2),
            round(min(lat_values) - margin, 2),
            round(max(lon_values) + margin, 2),
        ],
        "date": [f"{start_date}/{end_date}"],
        "data_format": "csv",
    }

    return request


def configure_timeseries_request(data_var_specs, area_coordinates, months_list):
    """
    Configure the time-series request and the raw data file name for a grid cell and months list.

    Parameters:
        data_var_specs (dict): Dictionary of variable specifications.
        area_coordinates (dict): Grid cell with 'lat_start', 'lat_end', 'lon_start', and 'lon_end' keys.
        months_list (list): List of (year, month_str) pairs.

    Returns:
        tuple: (request dictionary, file name of the raw ZIP archive).
    """
    start_date, end_date = get_timeseries_date_range(months_list)
    long_names = [entries["long_name"] for entries in data_var_specs.values()]
    request = construct_timeseries_request(
        area_coordinates, start_date, end_date, long_names
    )
    file_name = ut.construct_weather_data_file_name(
        area_coordinates,
        folder="weatherDataRaw",
        data_format="zip",
        time_specifier=f"{start_date}_{end_date}",
        data_specifier="hourly__timeseries",
        precision=1,
    )

    return request, file_name


def download_timeseries_data(request, file_name, *, client=None):
    """
    Download data from the ERA5-Land time-series dataset via CDS API.

    Parameters:
        request (dict): Request from construct_timeseries_request.
        file_name (str or Path): Target ZIP file.
        client (cdsapi.Client): Client to use (default is None, i.e. a new client).

    Returns:
        str: URL of CDS API client.
    """
    Path(file_name).parent.mkdir(parents=True, exist_ok=True)

    if client is None:
        client = cdsapi.Client()

    client.retrieve(TIMESERIES_DATASET, request, file_name)

    return client.url


def read_timeseries_archive(file_name, short_names):
    """
    Read hourly grid point series for the given variables from a time-series ZIP archive.

    Parameters:
        file_name (str or Path): ZIP archive returned by the time-series dataset.
        short_names (list): Short variable names (CSV column names, e.g. 'tp', 't2m', 'ssrd').

    Returns:
        dict: For each short name a dataframe with 'valid_time' (UTC), 'latitude', 'longitude',
            and 'value' columns.
    """
    series = {}

    with zipfile.ZipFile(file_name) as archive:
        for member in archive.namelist():
            if not member.endswith(".csv"):
                continue

            with archive.open(member) as csv_file:
                data = pd.read_csv(csv_file)

            for short_name in short_names:
                if short_name in data.columns:
                    series[short_name] = pd.DataFrame(
                        {
                            "valid_time": pd.to_datetime(data["valid_time"]),
                            "latitude": data["latitude"].round(4),
                            "longitude": data["longitude"].round(4),
                            "value": data[short_name].astype(float),
                        }
                    )

    missing = [name for name in short_names if name not in series]

    if missing:
        try:
            raise ValueError(
                f"Time-series archive '{file_name}' does not contain variable(s): {', '.join(missing)}."
            )
        except ValueError as e:
            logger.error(e)
            raise

    return series


def accumulate_since_utc_day_start(values, valid_times):
    """
    Re-accumulate hourly amounts as in the gridded ERA5-Land data: accumulated since the previous
    00:00 UTC, so that the value at 00:00 UTC is the total of the previous day.

    Parameters:
        values (numpy.ndarray): Hourly amounts, each for the hour ending at the corresponding valid time.
        valid_times (pandas.DatetimeIndex or array-like): Valid times (UTC), consecutive hours.

    Returns:
        numpy.ndarray: Accumulated values.
    """
    valid_times = pd.DatetimeIndex(valid_times)
    # Each hour ending at valid time t belongs to the accumulation period of the UTC day of t - 1 h.
    accumulation_day = (valid_times - pd.Timedelta(hours=1)).normalize()

    return (
        pd.Series(np.asarray(values, dtype=float))
        .groupby(np.asarray(accumulation_day))
        .cumsum()
        .to_numpy()
    )


def timeseries_to_hourly(
    series,
    data_var_specs,
    coordinates,
    area_coordinates,
    months_list,
    tz_offset,
):
    """
    Build hourly data at a location from grid point time series, in the same layout as obtained
    from the gridded data (bilinear interpolation, accumulated variables since 00:00 UTC).

    Parameters:
        series (dict): Output of read_timeseries_archive.
        data_var_specs (dict): Dictionary of variable specifications.
        coordinates (dict): Location as dictionary with 'lat' and 'lon' keys.
        area_coordinates (dict): Grid cell with 'lat_start', 'lat_end', 'lon_start', and 'lon_end' keys.
        months_list (list): List of (year, month_str) pairs.
        tz_offset (timedelta): Offset of local time zone to UTC (full hours only).

    Returns:
        dataframe: Hourly data from 00:00 UTC of the first day of the first entry of 'months_list'
            to 23:00 UTC of the last day of the last entry.
    """
    start_date, end_date = get_timeseries_date_range(months_list)
    first_time = pd.Timestamp(start_date) + pd.Timedelta(days=1)
    last_time = pd.Timestamp(end_date) + pd.Timedelta(hours=23)
    expected_times = pd.date_range(first_time, last_time, freq="h")
    tz_label = ut.format_offset(tz_offset, add_utc=False)
    expected_lats = sorted(
        {round(area_coordinates[k], 4) for k in ("lat_start", "lat_end")}
    )
    expected_lons = sorted(
        {round(area_coordinates[k], 4) for k in ("lon_start", "lon_end")}
    )

    data_hourly = pd.DataFrame(
        {
            "Valid time": [
                t.isoformat(timespec="minutes") + "+00:00" for t in expected_times
            ],  # CDS times are UTC
            "Local time": [
                (t + tz_offset).isoformat(timespec="minutes") + tz_label
                for t in expected_times  # local time, but w/o daylight saving time
            ],
        }
    )

    for var_name, specs in data_var_specs.items():
        data = series[specs["short_name"]]
        data = data[
            data["latitude"].isin(expected_lats) & data["longitude"].isin(expected_lons)
        ]
        grid = (
            data.set_index(["valid_time", "latitude", "longitude"])["value"]
            .sort_index()
            .to_xarray()
        )
        found_lats = sorted(grid["latitude"].values.round(4).tolist())
        found_lons = sorted(grid["longitude"].values.round(4).tolist())

        if found_lats != expected_lats or found_lons != expected_lons:
            try:
                raise ValueError(
                    f"Time-series data for '{var_name}' do not contain the grid points around the location "
                    f"(expected latitudes {expected_lats} and longitudes {expected_lons}, "
                    f"found {found_lats} and {found_lons})."
                )
            except ValueError as e:
                logger.error(e)
                raise

        if "(acc.)" in specs["col_name_hourly"]:
            # Hourly amounts -> accumulated since previous 00:00 UTC, separately for each grid point
            grid = xr.apply_ufunc(
                accumulate_since_utc_day_start,
                grid,
                grid["valid_time"],
                input_core_dims=[["valid_time"], ["valid_time"]],
                output_core_dims=[["valid_time"]],
                vectorize=True,
            ).transpose("valid_time", "latitude", "longitude")

        grid = grid.sel(valid_time=slice(first_time, last_time))

        if grid.sizes["valid_time"] != len(expected_times):
            try:
                raise ValueError(
                    f"Time-series data for '{var_name}' are incomplete ({grid.sizes['valid_time']} of "
                    f"{len(expected_times)} hours from {first_time} to {last_time})."
                )
            except ValueError as e:
                logger.error(e)
                raise

        # Same interpolation as for gridded data (default linear, i.e. bilinear in latitude and longitude)
        data_values = grid.interp(
            latitude=coordinates["lat"], longitude=coordinates["lon"]
        ).values.flatten()
        nan_count = int(np.isnan(data_values).sum())

        if nan_count:
            logger.warning(
                f"Interpolated time-series values for '{var_name}' contain NaNs ({nan_count} time points)."
            )

        data_hourly[specs["col_name_hourly"]] = cwd.convert_units(
            data_values, specs["unit_conversion"]
        )

    return data_hourly


def weather_timeseries_to_txt_file(
    data_var_specs,
    coordinates,
    months_list,
    raw_file_name,
    area_coordinates,
    *,
    final_time_resolution="daily",
    target_folder="weatherDataPrepared",
    data_source="https://cds.climate.copernicus.eu/api",
):
    """
    Process ERA5-Land time-series data for a location and write the same .txt files as for gridded data.

    Parameters:
        data_var_specs (dict): Dictionary of variable specifications.
        coordinates (dict): Location as dictionary with 'lat' and 'lon' keys ({'lat': float, 'lon': float}).
        months_list (list): List of (year, month_str) pairs.
        raw_file_name (str or Path): ZIP archive downloaded from the time-series dataset.
        area_coordinates (dict): Grid cell with 'lat_start', 'lat_end', 'lon_start', and 'lon_end' keys.
        final_time_resolution (str): Temporal resolution for final .txt file ('hourly' or 'daily', default is 'daily').
        target_folder (str or Path): Target folder for .txt files (default is 'weatherDataPrepared').
        data_source (str): URL used in data requests (default is 'https://cds.climate.copernicus.eu/api').
    """
    years_to_check = np.unique([item[0] for item in months_list])
    tz_offset = ut.get_time_zone(
        coordinates, return_as_offset=True, years=years_to_check
    )
    short_names = [entries["short_name"] for entries in data_var_specs.values()]
    series = read_timeseries_archive(raw_file_name, short_names)
    data_hourly = timeseries_to_hourly(
        series,
        data_var_specs,
        coordinates,
        area_coordinates,
        months_list,
        tz_offset,
    )

    # Get file creation time (or modification time if creation time is not available)
    time_stamp = (
        datetime.fromtimestamp(os.path.getctime(raw_file_name))
        .astimezone(timezone.utc)  # convert to UTC
        .isoformat(timespec="seconds")
    )
    start_date, end_date = get_timeseries_date_range(months_list)
    extra_info = (
        f"{TIMESERIES_DATASET} {start_date}/{end_date}, grid points "
        f"lat {area_coordinates['lat_start']}-{area_coordinates['lat_end']}, "
        f"lon {area_coordinates['lon_start']}-{area_coordinates['lon_end']}, bilinear interpolation"
    )
    data_query_protocol = [
        [year, month_str, data_source, time_stamp, extra_info]
        for year, month_str in months_list
    ]

    write_prepared_weather_data(
        data_hourly,
        data_var_specs,
        coordinates,
        months_list,
        tz_offset,
        data_query_protocol=data_query_protocol,
        final_time_resolution=final_time_resolution,
        target_folder=target_folder,
        data_specifier="hourly__timeseries",
    )

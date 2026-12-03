import xarray as xr
import pandas as pd
import numpy as np
import os
import warnings

import config as cfg



def earth_radius(lat):
    '''
    calculate radius of Earth assuming oblate spheroid
    defined by WGS84
    
    Input
    ---------
    lat: vector or latitudes in degrees  
    
    Output
    ----------
    r: vector of radius in meters
    
    Notes
    -----------
    WGS84: https://earth-info.nga.mil/GandG/publications/tr8350.2/tr8350.2-a/Chapter%203.pdf

    Code from Kevin Schwarzwald https://github.com/ks905383
    '''
    from numpy import deg2rad, sin, cos

    # define oblate spheroid from WGS84
    a = 6378137
    b = 6356752.3142
    e2 = 1 - (b**2/a**2)
    
    # convert from geodecic to geocentric
    # see equation 3-110 in WGS84
    lat = deg2rad(lat)
    lat_gc = np.arctan( (1-e2)*np.tan(lat) )

    # radius equation
    # see equation 3-107 in WGS84
    r = (
        (a * (1 - e2)**0.5) 
         / (1 - (e2 * np.cos(lat_gc)**2))**0.5 
        )

    return r

def area_grid(lat, lon):
    """
    Calculate the area of each grid cell
    Area is in square meters
    
    Input
    -----------
    lat: vector of latitude in degrees
    lon: vector of longitude in degrees
    
    Output
    -----------
    area: grid-cell area in square-meters with dimensions, [lat,lon]
    
    Notes
    -----------
    Based on the function in
    https://github.com/chadagreene/CDT/blob/master/cdt/cdtarea.m

    Code from Kevin Schwarzwald https://github.com/ks905383
    """
    from numpy import meshgrid, deg2rad, gradient, cos
    from xarray import DataArray

    xlon, ylat = meshgrid(lon, lat)
    R = earth_radius(ylat)

    dlat = deg2rad(gradient(ylat, axis=0))
    dlon = deg2rad(gradient(xlon, axis=1))

    dy = dlat * R
    dx = dlon * R * cos(deg2rad(ylat))

    area = dy * dx

    xda = DataArray(
        area,
        dims=["lat", "lon"],
        coords={"lat": lat, "lon": lon},
        attrs={
            "long_name": "area_per_pixel",
            "description": "area per pixel",
            "units": "m^2",
        },
    )
    return xda

def area_mean(ds):
    """
    Calculate area-weighted mean for all variables in an xarray dataset.

    Parameters:
    ds (xarray.Dataset): The input dataset.
    Returns:
    xarray.Dataset: A dataset with the weighted means of the original variables.

    Code from Kevin Schwarzwald https://github.com/ks905383
    """
    
    # Calculate area in each pixel
    weights = area_grid(ds.lat,ds.lon)

    # Remove nans, to make weight sum have the right magnitude
    weights = weights.where(~np.isnan(ds))
    
    # Calculate mean
    weighted_means = ((ds*weights).sum(('lat','lon'))/weights.sum(('lat','lon')))
    
    # Return 
    return weighted_means
    
    # ds = ds.copy()
    
    # lat = ds[get_lat_name(ds)]
    
    # # compute the weights based on the latitude
    # weights = np.cos(np.deg2rad(lat))
    
    # # normalize weights to sum to 1 along the latitude dimension
    # weights = weights / weights.sum()
    
    # # expand dimensions of weights to match the dimensions of the dataset variables
    # weights = weights.broadcast_like(ds)

    # # apply weights and calculate  weighted mean
    # #weighted_means = (ds * weights).sum(dim=['lat', 'lon'])
    # weighted_means = (ds * weights).mean(dim=['lat', 'lon'])
    
    return weighted_means


def global_mean(ds):
    '''
    simplified and fast area weighting, relies on built in xarray functionaility 
    Parmeters:
    ds (xarray.Dataset): input dataset

    Returns:
    weighted means (xarray.Dataset): dataset with area weighted means for all variables in input dataset
    - maintains attributes
    
    '''
    weights = np.cos(np.deg2rad(ds.lat))

    weighted_means = ds.weighted(weights).mean(dim = ['lat','lon'], keep_attrs = True)
    return weighted_means

def fix_lons(ds, lon_range=180):
    """
    This function fixes a few issues that show up when dealing with 
    longitude values. 
    
    Input: an xarray dataset, with a longitude dimension called "lon"
    
    Changes: 
    - The dataset is re-indexed to -180:180 or 0:360 longitude format, 
      depending on the subset_params['lon_range'] parameter
    - the origin (the first longitude value) is changed to the closest 
      lon value to subset_params['lon_origin'], if using a 0:360 range. 
      In other words, the range becomes [lon_origin:360 0:lon_origin]. 
      This is to make sure the subsetting occurs in the 'right' direction, 
      with the longitude indices increasing consecutively (this is to ensure
      that subsetting to, say, [45, 275] doesn't subset to [275, 45] or vice-
      versa). Set lon_origin to a longitude value lower than your first subset 
      value.
    """
    
    if lon_range==180:
        # Switch to -180:180 longitude if necessary
        if any (ds.lon>180):
            ds = ds.assign_coords(lon=(((ds.lon + 180) % 360) - 180))
        # Change origin to half the world over, to allow for the 
        # longitude indexing to cross the prime meridian, but only
        # if the first lon isn't around -180 (using 5deg as an approx
        # biggest grid spacing). This is intended to move [0:180 -180:0]
        # to [-180:0:180].
        if ds.lon[0] > -175:
            ds = ds.roll(lon=(ds.sizes['lon'] // 2),roll_coords=True)
    elif lon_range==360:
        # Switch to 0:360 longitude if necessary
        ds = ds.assign_coords(lon = ds.lon % 360)
        # Change origin to the lon_origin
        ds = ds.roll(lon=-((ds.lon // subset_params['lon_origin'])==1).values.nonzero()[0][0],roll_coords=True)
    return ds

def spi(ds):
    '''
    Calculates Standardized Precipitation Index (SPI)
    returns dataset ds

    for more information on SPI: https://climatedataguide.ucar.edu/climate-data/standardized-precipitation-index-spi 
    '''

    return ds


def GWL_crossing():
    '''
    Return pandas dataframe with:
         start and end years for each global warming level 
         for all CMIP6 models and SSP
    Requires [GWL-crossing_times.csv]
    '''
    
    GWL_xtimes = pd.read_csv(f"{cfg.lpaths['data_dir']}GWL-crossing_times.csv")
    GWL_xtimes['start_year'] = pd.to_datetime(GWL_xtimes['start_year'], format='%Y')
    GWL_xtimes['end_year'] = pd.to_datetime(GWL_xtimes['end_year'], format='%Y')

    
    return GWL_xtimes



def standardized_monthly_anomaly(ds, REF_start='1981', REF_end='2010'):
    '''
    Calculate monthlly zscore or standardized anomaly for an 
    entire xarray dataset. This operation will be performed 
    on all data variables in the dataset.
    
    Returns dataset of same shape but with all variables processed.
    
    'wild pixels' e.g. data that approaches infinity due to the likelihood
    of divide by 0 errors is removed. This is set as values greater than or less 
    than 20 on either side of the mean. 
    '''
    
    ### Choose your baseline, this defaults to a 20-year baseline 
    ### to align with length of Global warming level threshold 
    ### crossing times as used in the IPCC's Working Group 1 
    ### Sixth Assessment Reprort

    ## ensure REF_years are strings 
    if isinstance(REF_start, str) and isinstance(REF_end, str):
        pass
    else:
        #print('converting reference years to strings')
        REF_start = str(REF_start)
        REF_end = str(REF_end)
    
    baseline = ds.sel(time = slice(REF_start, REF_end))
    
    climatology_mean = baseline.groupby("time.month").mean(dim = "time")
    climatology_std = baseline.groupby("time.month").std(dim = "time")

    stand_anomaly = xr.apply_ufunc(
            lambda x, m, s: (x - m) / s,
            ds.groupby("time.month"),
            climatology_mean,
            climatology_std, keep_attrs = True
        )
    
    ## remove wild pixels
    ## this removes any pixels that have an anomaly of less than -20
    ## fills pixels that don't meet criteria with NaNs
    clean_anomaly = stand_anomaly.where(stand_anomaly >= -20)
    
    ## also remove pixels that have an anomaly greater then +20
    clean_anomaly =  clean_anomaly.where(stand_anomaly <= 20)

    
    return clean_anomaly



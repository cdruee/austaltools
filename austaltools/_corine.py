#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Module for querying CORINE land cover classes and calculating mean
roughness.

This module provides functions to query CORINE land cover
classes based on geographic coordinates
and calculate the mean roughness of a specified area.

Two sources are supported:

- ``austal``: the CORINE inventory file ``z0-gk.dmna`` that is
  distributed with AUSTAL (preferred, works offline)
- ``web``: the CORINE Land Cover 2018 map service of the
  European Environment Agency (EEA), used as fallback for users
  that do not have the AUSTAL file installed

``auto`` tries ``austal`` first and falls back to ``web``.

The web service provides CORINE Land Cover 2018 [CLC2018]_.
"""
# postpone evaluation of annotations, so that ``np.ndarray`` in
# signatures does not fail when numpy is not imported (BUILDING_SPHINX)
from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request

if os.environ.get('BUILDING_SPHINX', 'false') == 'false':
    import numpy as np

    import readmet

from ._metadata import __title__
try:
    from ._metadata import __version__
except ImportError:  # pragma: no cover
    __version__ = 'unknown'
from . import _geo
from . import _storage

logging.basicConfig()
logger = logging.getLogger(__name__)

# ----------------------------------------------------
LANDCOVER_CLASSES_Z0_LBM_DE = {
    331: 0.01, 512: 0.01,
    333: 0.02, 421: 0.02, 423: 0.02, 511: 0.02, 522: 0.02,
    131: 0.05, 132: 0.05, 142: 0.05, 335: 0.05, 521: 0.05,
    124: 0.10, 211: 0.10, 231: 0.10, 334: 0.10, 411: 0.10,
    412: 0.10, 523: 0.10,
    122: 0.20, 141: 0.20, 221: 0.20, 321: 0.20, 322: 0.20,
    332: 0.20,
    123: 0.50, 222: 0.50, 324: 0.50,
    112: 1.00, 121: 1.00, 133: 1.00,
    312: 1.50, 313: 1.50,
    111: 2.00, 311: 2.00,
}
"""
Dictionary mapping LBM-DE (Digitales Landbedeckungsmodell für Deutschland)
class codes to roughness lengths [TAL2021]_ (in meters).

:meta hide-value:
"""
LANDCOVER_CLASSES_Z0_CORINE = {
    331: 0.01, 512: 0.01,
    132: 0.02, 231: 0.02, 321: 0.02, 333: 0.02, 421: 0.02,
    423: 0.02, 511: 0.02, 522: 0.02,
    131: 0.05, 142: 0.05, 211: 0.05, 335: 0.05, 521: 0.05,
    124: 0.10, 411: 0.10, 412: 0.10, 523: 0.10,
    122: 0.20, 141: 0.20, 221: 0.20, 242: 0.20, 243: 0.20,
    322: 0.20, 332: 0.20,
    123: 0.50, 222: 0.50, 324: 0.50,
    112: 1.00, 121: 1.00, 133: 1.00, 312: 1.00,
    311: 1.50, 313: 1.50,
    111: 2.00,
}
"""
Dictionary mapping CORINE class codes [JCR07]_
to roughness lengths [TAL2002]_ (in meters).

:meta hide-value:
"""
REST_API_URLS = [
    'https://image.discomap.eea.europa.eu/'
    'arcgis/rest/services/Corine/CLC2018_WM/MapServer/0',
    'https://copernicus.discomap.eea.europa.eu/'
    'arcgis/rest/services/Corine/CLC2018_WM/MapServer/0',
]
"""
URLs of the REST API endpoints (EEA ArcGIS map service, CLC2018 vector
layer) to query CORINE land cover classes. They are tried in order.

:meta hide-value:
"""
REST_API_URL = REST_API_URLS[0]
"""
Primary REST API endpoint (kept for backward compatibility).

:meta hide-value:
"""
CORINE_CODE_FIELD = 'Code_18'
"""
Name of the attribute holding the CORINE class code in the CLC2018 layer.

:meta hide-value:
"""
HTTP_TIMEOUT = 30
"""Timeout for web requests in seconds."""
HTTP_RETRIES = 2
"""Number of attempts per endpoint before trying the next one."""
EEA_OUTAGE_MARKER = 'Temporary disruption to European Environment Agency'
"""Text identifying the EEA's outage page (served with HTTP 503)."""

HTTP_HEADERS = {
    # Many servers reject urllib's default "Python-urllib/3.x"
    # user agent (HTTP 403). Identify the software properly instead.
    'User-Agent': f'{__title__}/{__version__} (Python urllib)',
    'Accept': 'application/json',
}

CORINE_GERMANY = None
_CORINE_GERMANY_UNAVAILABLE = False

# ----------------------------------------------------

def corine_file_help():
    print(f"To use AUSTALs built-in CORINE landuse file, "
          f"you must tell {__title__} where to find the "
          f"AUSTAL installation.")
    print(f"Run `configure-{__title__} austal -p <dir>` to tell {__title__} "
          f"the location.")
    print(f"{__title__} uses the Gauss-Krüger version of "
          f"the land use file, i.e. you need the file "
          f"'z0-gk.dmna' in the directory where the "
          f"AUSTAL executable is stored.")

# ----------------------------------------------------

def corine_file_load():
    conf = _storage.read_config()
    austaldir = conf.get('austaldir', '')
    if austaldir in [None, '']:
        corine_file_help()
        raise RuntimeError("`austaldir` not defined in config.")
    corine_file = os.path.join(austaldir, 'z0-gk.dmna')
    if not os.path.exists(corine_file):
        corine_file_help()
        raise FileNotFoundError(f"z0-gk.dmna not found in {austaldir}.")
    logger.debug(f"loading CORINE file {corine_file}")
    z0gk = readmet.dmna.DataFile(corine_file)
    return z0gk

# ----------------------------------------------------

def roughness_austal(xg: float, yg: float, h: float,
                     fac: float = None) -> float | None:
    """
    Calculates the mean roughness length of an area from the
    CORINE land cover inventory distributed along with AUSTAL.

    :param xg: X-coordinate (Gauss-Krüger) of the center point.
    :type xg: float
    :param yg: Y-coordinate (Gauss-Krüger) of the center point.
    :type yg: float
    :param h: Radius of the area to sample points.
    :type h: float
    :param fac: Factor to determine the density of sample points
               (default is 10).
    :type fac: float, optional
    :return: Mean roughness length in m.
        Returns None if no local CORINE inventory is available
        or the position is outside the inventory.
    :rtype: float | None
    """
    logger.debug('querying CORINE inventory')
    global CORINE_GERMANY, _CORINE_GERMANY_UNAVAILABLE
    if CORINE_GERMANY is None:
        if _CORINE_GERMANY_UNAVAILABLE:
            return None
        logger.debug('loading AUSTALs local CORINE inventory')
        try:
            CORINE_GERMANY = corine_file_load()
        except (FileNotFoundError, RuntimeError) as e:
            logger.info(f"local CORINE inventory not available: {e}")
            _CORINE_GERMANY_UNAVAILABLE = True
            return None

    classes = CORINE_GERMANY.data['Classes']
    xmin = float(CORINE_GERMANY.header['xmin'])
    ymin = float(CORINE_GERMANY.header['ymin'])
    delta = float(CORINE_GERMANY.header['delta'])
    nx = len(classes[0, 0])
    ny = classes.shape[1]
    xmax = xmin + delta * nx
    ymax = ymin + delta * ny

    z0_classes = {k: v for k, v in zip(
        CORINE_GERMANY.header['clsi'].split(),
        [float(x)
         for x in CORINE_GERMANY.header['clsd'].replace(' m', '').split()]
    )}

    logger.debug(f"... for position: {xg}, {yg}")
    if not (xmin <= xg < xmax and ymin <= yg < ymax):
        logger.warning('position outside region of local CORINE inventory')
        return None

    sample = sample_points(xg, yg, h, fac)
    values = []
    for xx, yy in sample:
        ix = int(np.floor((xx - xmin) / delta))
        iy = int(np.floor((yy - ymin) / delta))
        if not (0 <= ix < nx and 0 <= iy < ny):
            logger.debug(f"... grid position {ix} {iy} outside inventory")
            continue
        logger.debug(f"... grid position: {ix} {iy}")
        digit = classes[0, iy][ix]
        if digit not in z0_classes:
            logger.warning(f"Corine land cover class {digit} not defined")
            continue
        z0 = z0_classes[digit]
        if z0 == -999 or np.isnan(z0):
            logger.debug("... roughness length: (no data)")
            continue
        logger.debug(f"... roughness length: {z0} m")
        values.append(z0)
    if len(values) == 0:
        logger.warning('no valid roughness values in local CORINE inventory')
        return None
    return float(np.mean(values))

# ----------------------------------------------------

def _post_json(path: str, params: dict) -> dict | None:
    """
    POST a query to the EEA map service and return the decoded
    JSON response. Tries all endpoints in :data:`REST_API_URLS`,
    each up to :data:`HTTP_RETRIES` times.

    :param path: operation appended to the endpoint URL (e.g. ``query``)
    :param params: form parameters
    :return: decoded JSON or None if all endpoints failed
    """
    data = urllib.parse.urlencode(params).encode('ascii')
    for base in REST_API_URLS:
        url = base.rstrip('/') + '/' + path.lstrip('/')
        for attempt in range(HTTP_RETRIES):
            req = urllib.request.Request(url=url, data=data, method='POST',
                                         headers=HTTP_HEADERS)
            try:
                with urllib.request.urlopen(req,
                                            timeout=HTTP_TIMEOUT) as resp:
                    res_data = json.loads(resp.read().decode('utf-8'))
            except urllib.error.HTTPError as e:
                if e.code == 503:
                    try:
                        body = e.read(2000).decode('utf-8', 'replace')
                    except Exception:
                        body = ''
                    if EEA_OUTAGE_MARKER in body:
                        logger.error("EEA map services are currently down "
                                     "(outage on the EEA side), "
                                     "try again later")
                    else:
                        logger.error(f"CORINE lookup at {url} failed: "
                                     f"service temporarily unavailable "
                                     f"(HTTP 503), try again later")
                    # all endpoints are behind the same infrastructure:
                    # neither retrying nor the next endpoint will help
                    return None
                logger.warning(f"CORINE lookup at {url} failed: the server "
                               f"returned the error code: "
                               f"{e.code} ('{e.reason}')")
                if e.code in (401, 403, 404):
                    break  # retrying the same host will not help
            except urllib.error.URLError as e:
                logger.warning(f"CORINE lookup at {url} failed "
                               f"due to a communication error: {e.reason}")
            except (TimeoutError, json.JSONDecodeError) as e:
                logger.warning(f"CORINE lookup at {url} failed: {e}")
            else:
                if 'error' in res_data:
                    logger.warning(f"CORINE lookup at {url} returned an "
                                   f"error: {res_data['error']}")
                else:
                    return res_data
            time.sleep(1. + attempt)
    logger.error("could not look up CORINE class online")
    return None

# ----------------------------------------------------

def query_corine_class(lat: float, lon: float) -> int:
    """
    Queries the CORINE land cover class for a given latitude and longitude
    from the EEA web API.

    :param lat: Latitude of the location to query.
    :type lat: float
    :param lon: Longitude of the location to query.
    :type lon: float
    :return: CORINE land cover class code for the specified location,
        0 if the lookup failed.
    :rtype: int
    """
    logger.debug(f"querying position: {lon}, {lat}")
    info = {
        'geometry': '%.6f,%.6f' % (lon, lat),
        'geometryType': 'esriGeometryPoint',
        'inSR': '4326',
        'spatialRel': 'esriSpatialRelIntersects',
        'outFields': CORINE_CODE_FIELD,
        'returnGeometry': 'false',
        'f': 'json'
    }
    res_data = _post_json('query', info)
    if res_data is None:
        return 0
    features = res_data.get('features', [])
    if len(features) != 1:
        logger.error(f"looking up CORINE class online did not return "
                     f"one single feature: {features}")
        return 0
    result = int(features[0]['attributes'][CORINE_CODE_FIELD])
    logger.debug(f"... CORINE class: {result}")
    return result

# ----------------------------------------------------

def _points_in_rings(px: np.ndarray, py: np.ndarray,
                     rings: list) -> np.ndarray:
    """
    Even-odd point-in-polygon test for an Esri polygon
    (list of rings; holes are handled by the even-odd rule).

    :param px: x-coordinates of the points
    :param py: y-coordinates of the points
    :param rings: list of rings, each a list of [x, y]
    :return: boolean array, True where the point is inside
    """
    inside = np.zeros(px.shape, dtype=bool)
    for ring in rings:
        r = np.asarray(ring, dtype=float)
        if len(r) < 3:
            continue
        x1, y1 = r[:, 0], r[:, 1]
        x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
        # edges (n_edges) x points (n_points)
        cond = ((y1[:, None] > py[None, :]) !=
                (y2[:, None] > py[None, :]))
        with np.errstate(divide='ignore', invalid='ignore'):
            xcross = (x1[:, None] + (py[None, :] - y1[:, None]) *
                      (x2 - x1)[:, None] / (y2 - y1)[:, None])
        crossings = np.sum(cond & (px[None, :] < xcross), axis=0)
        inside ^= (crossings % 2 == 1)
    return inside

# ----------------------------------------------------

def query_corine_area(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    """
    Looks up the CORINE classes of many points with a single request:
    all polygons intersecting the bounding box of the points are
    downloaded and the points are assigned to them locally.

    :param lats: latitudes of the points
    :param lons: longitudes of the points
    :return: CORINE class code for each point (0 if unknown)
    :rtype: numpy.ndarray of int
    """
    lats = np.asarray(lats, dtype=float)
    lons = np.asarray(lons, dtype=float)
    codes = np.zeros(lats.shape, dtype=int)
    margin = 0.001  # deg, ~100 m
    envelope = {
        'xmin': float(lons.min()) - margin,
        'ymin': float(lats.min()) - margin,
        'xmax': float(lons.max()) + margin,
        'ymax': float(lats.max()) + margin,
        'spatialReference': {'wkid': 4326},
    }
    info = {
        'geometry': json.dumps(envelope),
        'geometryType': 'esriGeometryEnvelope',
        'inSR': '4326',
        'outSR': '4326',
        'spatialRel': 'esriSpatialRelIntersects',
        'outFields': CORINE_CODE_FIELD,
        'returnGeometry': 'true',
        'f': 'json',
    }
    res_data = _post_json('query', info)
    if res_data is None:
        return codes
    if res_data.get('exceededTransferLimit', False):
        logger.warning('area query exceeded the server transfer limit, '
                       'falling back to single-point queries')
        for i, (la, lo) in enumerate(zip(lats, lons)):
            codes[i] = query_corine_class(la, lo)
        return codes
    for feature in res_data.get('features', []):
        rings = feature.get('geometry', {}).get('rings', [])
        try:
            code = int(feature['attributes'][CORINE_CODE_FIELD])
        except (KeyError, TypeError, ValueError):
            continue
        todo = codes == 0
        if not np.any(todo):
            break
        hit = _points_in_rings(lons[todo], lats[todo], rings)
        idx = np.flatnonzero(todo)[hit]
        codes[idx] = code
    n_missing = int(np.sum(codes == 0))
    if n_missing > 0:
        logger.warning(f"{n_missing} of {len(codes)} points could not be "
                       f"assigned a CORINE class")
    return codes

# ----------------------------------------------------

def sample_points(xg: float, yg: float, h: float, fac: float = None) -> list:
    """
    Generates a list of sample points within a specified radius.

    :param xg: X-coordinate of the center point.
    :type xg: float
    :param yg: Y-coordinate of the center point.
    :type yg: float
    :param h: Radius of the area to sample points.
    :type h: float
    :param fac: Factor to determine the density of sample points
               (default is 10).
    :type fac: float, optional
    :return: List of tuples representing the sample points (x, y).
    :rtype: list
    """
    if fac is None:
        fac = 10
    # Edge case: if h is zero or negative, return only the center point
    if h <= 0:
        return [(xg, yg)]
    points = []
    for xm in np.arange(np.floor(-fac), np.ceil(fac + 1)) * h:
        for ym in np.arange(np.floor(-fac), np.ceil(fac + 1)) * h:
            if np.sqrt(xm * xm + ym * ym) <= h * fac:
                points.append((xm + xg, ym + yg))
    return points

# ----------------------------------------------------

def roughness_web(xg: float, yg: float, h: float,
                  fac: float = 10.) -> float:
    """
    Calculates the mean roughness of an area based
    on CORINE land cover classes from the EEA web API.

    :param xg: X-coordinate (Gauss-Krüger) of the center point.
    :type xg: float
    :param yg: Y-coordinate (Gauss-Krüger) of the center point.
    :type yg: float
    :param h: Radius of the area to calculate mean roughness.
    :type h: float
    :param fac: Factor to determine the density of sample points
                (default is 10).
    :type fac: float, optional
    :return: Mean roughness of the specified area,
        NaN if no class could be determined.
    :rtype: float
    """
    points = sample_points(xg, yg, h, fac)
    latlon = [_geo.gk2ll(x, y) for x, y in points]
    lats = np.array([p[0] for p in latlon], dtype=float)
    lons = np.array([p[1] for p in latlon], dtype=float)
    codes = query_corine_area(lats, lons)
    z0_values = []
    for code in codes:
        if code in LANDCOVER_CLASSES_Z0_CORINE:
            z0_values.append(LANDCOVER_CLASSES_Z0_CORINE[code])
        elif code != 0:
            logger.error(f"Unknown corine class {code}")
    if len(z0_values) == 0:
        logger.error('could not determine roughness from CORINE web API')
        return np.nan
    return float(np.mean(z0_values))

# ----------------------------------------------------

def mean_roughness(source: str,
                   xg: float, yg: float, h: float,
                   fac: float = 10.) -> float | None:
    """
    returns the mean roughness of an area based
    on CORINE land cover classes from either source

    - `austal` for CORINE inventory from local austal installation
    - `web` for eea web API
    - `auto` for `austal` if available, `web` otherwise

    :param source: source of CORINE land cover classes.
    :type source: str
    :param xg: X-coordinate of the center point.
    :type xg: float
    :param yg: Y-coordinate of the center point.
    :type yg: float
    :param h: Radius of the area to calculate mean roughness.
    :type h: float
    :param fac: Factor to determine the density of sample points
                (default is 10).
    :type fac: float, optional
    :return: Mean roughness of the specified area.
        `austal` returns None if the local inventory is unavailable,
        `web` returns NaN if the lookup failed.
    :rtype: float | None
    """
    if source == 'web':
        return roughness_web(xg, yg, h, fac)
    elif source == 'austal':
        return roughness_austal(xg, yg, h, fac)
    elif source == 'auto':
        z0 = roughness_austal(xg, yg, h, fac)
        if z0 is None:
            logger.info('falling back to CORINE web API')
            z0 = roughness_web(xg, yg, h, fac)
        return z0
    else:
        raise ValueError("Source must be either 'web', 'austal' or 'auto'")

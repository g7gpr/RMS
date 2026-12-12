# RPi Meteor Station
# Copyright (C) 2026 David Rollinson
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

import argparse
import csv
import json
import math
import os
import re
import tempfile
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import LineCollection

import RMS.ConfigReader as cr
from Utils.StarPipeline.GCVS import GCVS
from Utils.StarPipeline.Query import Query
from Utils.StarPipeline.QueryClient import QueryRemote
from Utils.StarPipeline.LightCurves import encodeOffsetGnomonic
from Utils.StarPipeline.Dispatcher import LIGHT_CURVE_TEMPLATE_PATH
from RMS.Formats.StarCatalogQueries import Catalog


_QUERY_TYPES = (Query, QueryRemote)


DEFAULT_PLOT_DIR = "/archive/lightcurves/plots"
WORLD_COASTLINE_GEOJSON_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
    "master/geojson/ne_110m_coastline.geojson"
)


@lru_cache(maxsize=1)
def _default_gcvs_catalog():
    return GCVS()


@lru_cache(maxsize=1)
def _world_coastline_segments():
    """Download and cache Natural Earth low-resolution coastline segments."""
    with urlopen(WORLD_COASTLINE_GEOJSON_URL, timeout=30) as response:
        coastline = json.load(response)

    if coastline.get("type") != "FeatureCollection":
        raise ValueError("World coastline data is not a GeoJSON FeatureCollection")

    segments = []
    for feature in coastline.get("features", []):
        geometry = feature.get("geometry") or {}
        geometry_type = geometry.get("type")
        coordinates = geometry.get("coordinates", [])
        if geometry_type == "LineString":
            segments.append(coordinates)
        elif geometry_type == "MultiLineString":
            segments.extend(coordinates)

    if not segments:
        raise ValueError("World coastline data contains no coastline segments")
    return segments


def plotStationLocations(
    station_names,
    axis=None,
    output_dir=DEFAULT_PLOT_DIR,
    station_coordinates_json_url=None,
):
    """Plot GMN station locations over a simple world coastline outline.

    When an existing axis is supplied, the map is drawn there and the
    containing figure is returned without saving it. Otherwise a standalone
    figure is created and saved, which also allows this function to be reused
    as a panel in ``plotQueryLayout``.

    Arguments:
        station_names: [list] GMN station identifiers to plot.

    Keyword arguments:
        axis: [matplotlib.axes.Axes or None] Existing axis to draw the map on.
        output_dir: [str or Path] Directory for the standalone map image.
        station_coordinates_json_url: [str or None] Optional URL overriding
            the default station-coordinate JSON source.

    Return:
        [matplotlib.figure.Figure] Figure containing the map.

    Raises:
        TypeError: If station names are not supplied as a list of strings.
        ValueError: If coastline data is invalid.
        OSError: If station or coastline data cannot be retrieved or the
            standalone image cannot be written.
    """
    from Utils.StarPipeline.Cache import getStationCoordinates

    if axis is None:
        figure, axis = plt.subplots(figsize=(12, 6))
        standalone = True
    else:
        figure = axis.figure
        standalone = False

    coordinate_options = {}
    if station_coordinates_json_url is not None:
        coordinate_options["url"] = station_coordinates_json_url
    station_coordinates = getStationCoordinates(
        station_names,
        **coordinate_options
    )
    coastline_segments = _world_coastline_segments()
    axis.add_collection(
        LineCollection(
            coastline_segments,
            colors="0.45",
            linewidths=0.55,
            zorder=1,
        )
    )

    if station_coordinates:
        latitudes, longitudes = zip(*station_coordinates.values())
        axis.scatter(
            longitudes,
            latitudes,
            s=24,
            color="tab:blue",
            edgecolors="white",
            linewidths=0.45,
            zorder=2,
        )

    axis.set_xlim(-180, 180)
    axis.set_ylim(-90, 90)
    axis.set_xlabel("Longitude (deg)")
    axis.set_ylabel("Latitude (deg)")
    axis.set_title("Observation stations")
    axis.grid(True, color="0.85", linewidth=0.5, zorder=0)

    if standalone:
        figure.tight_layout()
        _save_figure(
            figure,
            output_dir,
            "station_locations.png",
        )
    return figure


def _safe_name(name):
    """Convert a star name to a basic filename-safe representation.

    Arguments:
        name: [str] Name to use in a plot filename.

    Return:
        [str] Name with spaces and forward slashes replaced by underscores.
    """
    return name.replace("/", "_").replace(" ", "_")


def _save_figure(figure, output_dir, filename, dpi=150):
    """Save a Matplotlib figure, creating its output directory if required.

    Arguments:
        figure: [matplotlib.figure.Figure] Figure to save.
        output_dir: [str or Path] Destination directory.
        filename: [str] Output image filename.

    Keyword arguments:
        dpi: [int] Resolution in dots per inch.

    Return:
        [Path] Path to the saved figure.

    Raises:
        OSError: If the directory cannot be created or the figure cannot be
            written.
    """
    output_dir = Path(os.path.expanduser(str(output_dir)))
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / filename
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    print(f"Saved {output_path}")
    return output_path


def _station_summary(observations):
    """Format the stations and observation count for a plot subtitle.

    Arguments:
        observations: [np.ndarray] Structured observations containing a
            ``station`` field.

    Return:
        [str] Comma-separated station identifiers, or a compact summary when
        more than ten stations contributed.
    """
    stations = sorted(set(str(station) for station in observations["station"]))
    if len(stations) > 10:
        return "Observed by {} stations with {} individual observations".format(
            len(stations),
            len(observations),
        )
    return ", ".join(stations)


def _require_observations(query):
    """Validate a Query and return its non-empty raw light curve.

    Arguments:
        query: [Query] Query object whose target observations are required.

    Return:
        [np.ndarray] The query's raw target observations.

    Raises:
        TypeError: If ``query`` is not a ``Query`` instance.
        RuntimeError: If the query contains no target observations.
    """
    if not isinstance(query, _QUERY_TYPES):
        raise TypeError("Expected a Query instance")
    observations = query.rawLightCurve()
    if not len(observations):
        raise RuntimeError("No observations available for {}".format(query.target_name))
    return observations


def _bin_curve(x, y, n_bins, n_periods=1):
    """Calculate means and counts for equally spaced bins over the phase range.

    Arguments:
        x: [array-like] Phase or other values to use for bin assignment.
        y: [array-like] Values whose mean is calculated in each populated bin.
        n_bins: [int] Number of equal-width bins per period.
        n_periods: [int] Number of periods in the phase range.

    Return:
        [tuple] Arrays of populated-bin centres, mean values, and sample counts.
    """
    edges = np.linspace(-n_periods / 2.0, n_periods / 2.0, n_bins * n_periods + 1)
    centres = []
    means = []
    counts = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (x >= lower) & (x < upper)
        if np.any(mask):
            centres.append((lower + upper) / 2.0)
            means.append(np.mean(y[mask]))
            counts.append(np.count_nonzero(mask))
    return np.asarray(centres), np.asarray(means), np.asarray(counts)


def _bin_time_series(jd, magnitude, n_bins):
    """Calculate mean Julian dates and magnitudes for equal-width time bins."""
    if (
        isinstance(n_bins, bool)
        or not isinstance(n_bins, (int, np.integer))
        or n_bins <= 0
    ):
        raise ValueError("n_bins must be a positive integer")
    if len(jd) != len(magnitude):
        raise ValueError("jd and magnitude must have the same length")
    if not len(jd):
        empty = np.asarray([], dtype=float)
        return empty, empty, np.asarray([], dtype=int)

    start_jd = np.min(jd)
    end_jd = np.max(jd)
    if start_jd == end_jd:
        return (
            np.asarray([np.mean(jd)]),
            np.asarray([np.mean(magnitude)]),
            np.asarray([len(jd)]),
        )

    bin_indices = np.floor(
        (jd - start_jd) * n_bins / (end_jd - start_jd)
    ).astype(int)
    bin_indices = np.minimum(bin_indices, n_bins - 1)
    populated_bins = np.unique(bin_indices)
    binned_jd = []
    binned_magnitude = []
    counts = []
    for bin_index in populated_bins:
        in_bin = bin_indices == bin_index
        binned_jd.append(np.mean(jd[in_bin]))
        binned_magnitude.append(np.mean(magnitude[in_bin]))
        counts.append(np.count_nonzero(in_bin))
    return (
        np.asarray(binned_jd),
        np.asarray(binned_magnitude),
        np.asarray(counts),
    )


def _duplicate_cycles(phase, values):
    """Repeat phase/value data across three adjacent cycles.

    Arguments:
        phase: [array-like] Phase values in the central cycle.
        values: [array-like] Values corresponding to each phase.

    Return:
        [tuple] Concatenated phases for the previous, central, and next cycles,
        and the correspondingly tiled values.
    """
    return (
        np.concatenate((phase - 1.0, phase, phase + 1.0)),
        np.tile(values, 3),
    )


def _binned_phase_display(phase, magnitude, phase_bins, n_periods):
    half_range = n_periods / 2.0
    in_range = (phase >= -half_range) & (phase <= half_range)
    centres, means, counts = _bin_curve(
        phase[in_range], magnitude[in_range], phase_bins, n_periods
    )
    if n_periods == 1:
        display_phase, display_magnitude = _duplicate_cycles(centres, means)
    else:
        display_phase, display_magnitude = centres, means
    return display_phase, display_magnitude, counts


def _phase_limits(n_periods):
    half_range = 1.0 if n_periods == 1 else n_periods / 2.0
    return -half_range, half_range


def _set_differential_magnitude_axis(
    axis,
    catalog_magnitude,
    method,
    data=None,
):
    """Label the differential residual axis and centre it on the data range.

    Arguments:
        axis: [matplotlib.axes.Axes] Differential magnitude plot axis.
        catalog_magnitude: [float] Target catalogue magnitude used as the
            absolute-magnitude baseline.
        method: [str] Differential strategy shown in the axis label.
        data: [array-like or None] Differential values used to determine the
            centre of the displayed axis.

    Return:
        None
    """
    axis.set_ylabel(
        "{} differential residual".format(
            method.replace("_", " "),
        )
    )
    lower, upper = axis.get_ylim()
    centre = (
        (float(np.min(data)) + float(np.max(data))) / 2.0
        if data is not None and len(data)
        else 0.0
    )
    extent = max(abs(lower - centre), abs(upper - centre))
    if axis.yaxis_inverted():
        axis.set_ylim(centre + extent, centre - extent)
    else:
        axis.set_ylim(centre - extent, centre + extent)


def _save_flattened_pdf_page(pdf_writer, image_path):
    """Save a PNG image to a PDF page.

    Arguments:
        pdf_writer: [PdfPages] Writer for the multipage PDF.
        image_path: [str or Path] Raster image to add to the PDF.

    Return:
        None

    Raises:
        OSError: If the image cannot be read or written to the PDF.
    """
    dpi = 150
    image = plt.imread(image_path, format="png")
    height, width = image.shape[:2]

    flattened_figure = plt.figure(
        figsize=(width / dpi, height / dpi),
        dpi=dpi,
    )
    try:
        axis = flattened_figure.add_axes((0, 0, 1, 1))
        axis.imshow(image, aspect="auto")
        axis.set_axis_off()
        pdf_writer.savefig(flattened_figure, dpi=dpi)
    finally:
        plt.close(flattened_figure)


_GCVS_CONSTELLATIONS = {
    1: "And", 2: "Ant", 3: "Aps", 4: "Aqr", 5: "Aql", 6: "Ara",
    7: "Ari", 8: "Aur", 9: "Boo", 10: "Cae", 11: "Cam", 12: "Cnc",
    13: "CVn", 14: "CMa", 15: "CMi", 16: "Cap", 17: "Car", 18: "Cas",
    19: "Cen", 20: "Cep", 21: "Cet", 22: "Cha", 23: "Cir", 24: "Col",
    25: "Com", 26: "CrA", 27: "CrB", 28: "Crv", 29: "Crt", 30: "Cru",
    31: "Cyg", 32: "Del", 33: "Dor", 34: "Dra", 35: "Equ", 36: "Eri",
    37: "For", 38: "Gem", 39: "Gru", 40: "Her", 41: "Hor", 42: "Hya",
    43: "Hyi", 44: "Ind", 45: "Lac", 46: "Leo", 47: "LMi", 48: "Lep",
    49: "Lib", 50: "Lup", 51: "Lyn", 52: "Lyr", 53: "Men", 54: "Mic",
    55: "Mon", 56: "Mus", 57: "Nor", 58: "Oct", 59: "Oph", 60: "Ori",
    61: "Pav", 62: "Peg", 63: "Per", 64: "Phe", 65: "Pic", 66: "Psc",
    67: "PsA", 68: "Pup", 69: "Pyx", 70: "Ret", 71: "Sge", 72: "Sgr",
    73: "Sco", 74: "Scl", 75: "Sct", 76: "Ser", 77: "Sex", 78: "Tau",
    79: "Tel", 80: "Tri", 81: "TrA", 82: "Tuc", 83: "UMa", 84: "UMi",
    85: "Vel", 86: "Vir", 87: "Vol", 88: "Vul",
}


def _add_pdf_bookmarks(pdf_writer, sections):
    """Add expanded constellation/star outline bookmarks to a PdfPages file."""
    from matplotlib.backends.backend_pdf import Name

    pdf_file = pdf_writer._file
    root_outline = pdf_file.reserveObject("GCVS outline root")
    section_refs = [
        pdf_file.reserveObject("GCVS constellation outline")
        for _ in sections
    ]
    total_items = 0

    for section_index, (section_name, page_entries) in enumerate(sections):
        section_ref = section_refs[section_index]
        star_refs = [
            pdf_file.reserveObject("GCVS star outline")
            for _ in page_entries
        ]
        total_items += 1 + len(star_refs)
        first_page_ref = pdf_file.pageList[page_entries[0][1]]
        for index, (star_name, page_index) in enumerate(page_entries):
            star_outline = {
                "Title": star_name,
                "Parent": section_ref,
                "Dest": [pdf_file.pageList[page_index], Name("Fit")],
            }
            if index:
                star_outline["Prev"] = star_refs[index - 1]
            if index + 1 < len(star_refs):
                star_outline["Next"] = star_refs[index + 1]
            pdf_file.writeObject(star_refs[index], star_outline)

        section_outline = {
            "Title": section_name,
            "Parent": root_outline,
            "First": star_refs[0],
            "Last": star_refs[-1],
            "Count": len(star_refs),
            "Dest": [first_page_ref, Name("Fit")],
        }
        if section_index:
            section_outline["Prev"] = section_refs[section_index - 1]
        if section_index + 1 < len(section_refs):
            section_outline["Next"] = section_refs[section_index + 1]
        pdf_file.writeObject(section_ref, section_outline)

    pdf_file.writeObject(
        root_outline,
        {
            "Type": Name("Outlines"),
            "First": section_refs[0],
            "Last": section_refs[-1],
            "Count": total_items,
        },
    )
    pdf_file.writeObject(
        pdf_file.rootObject,
        {
            "Type": Name("Catalog"),
            "Pages": pdf_file.pagesObject,
            "Outlines": root_outline,
            "PageMode": Name("UseOutlines"),
        },
    )


def simpleMagnitudeScatterPlot(query, output_dir=DEFAULT_PLOT_DIR):
    """Plot the target's observed magnitudes by station and save the figure.

    Arguments:
        query: [Query] Query containing target observations.

    Keyword arguments:
        output_dir: [str or Path] Directory for the generated PNG file.

    Return:
        [matplotlib.figure.Figure] The created figure, left open for the caller.

    Raises:
        TypeError: If ``query`` is not a ``Query`` instance.
        RuntimeError: If the query has no target observations.
    """
    observations = _require_observations(query)
    figure, axis = plt.subplots(figsize=(12, 6))
    stations = sorted(set(str(station) for station in observations["station"]))

    for station in stations:
        mask = observations["station"] == station
        axis.scatter(
            observations["jd"][mask],
            observations["obs_mag"][mask],
            s=5,
            label=station,
        )

    axis.axhline(
        y=observations["cat_mag"][0],
        color="red",
        linestyle=":",
        linewidth=1,
        alpha=0.5,
    )
    axis.invert_yaxis()
    axis.set_xlabel("Julian Date")
    axis.set_ylabel("Magnitude")
    axis.set_title(
        "RA:{:.2f} deg Dec:{:.2f} deg\n{}".format(
            np.mean(observations["ra_cat"]),
            np.mean(observations["dec_cat"]),
            _station_summary(observations),
        ),
        fontsize=8,
        color="gray",
    )
    figure.suptitle("{} magnitude plot".format(query.target_name), fontsize=14)
    axis.ticklabel_format(axis="x", style="plain", useOffset=False)
    axis.grid(True)
    axis.legend(fontsize="small")
    figure.tight_layout()
    _save_figure(
        figure,
        output_dir,
        "{}_light_curves.png".format(_safe_name(query.target_name)),
    )
    return figure


def plotAstrometryRaDec(query, output_dir=DEFAULT_PLOT_DIR):
    """Plot observed RA/Dec positions coloured by photometric residual.

    Arguments:
        query: [Query] Query containing target astrometry and photometry.

    Keyword arguments:
        output_dir: [str or Path] Directory for the generated PNG file.

    Return:
        [matplotlib.figure.Figure] The created figure, left open for the caller.

    Raises:
        TypeError: If ``query`` is not a ``Query`` instance.
        RuntimeError: If the query has no target observations.
    """
    observations = _require_observations(query)
    residual = observations["obs_mag"] - observations["cat_mag"]
    vmin, vmax = np.percentile(residual, [5, 95])
    figure, axis = plt.subplots(figsize=(8, 8))
    points = axis.scatter(
        observations["ra_obs"],
        observations["dec_obs"],
        c=residual,
        s=2,
        cmap="coolwarm",
        vmin=vmin,
        vmax=vmax,
    )
    figure.colorbar(points, ax=axis, label="Obs - Cat Magnitude")
    axis.scatter(
        observations["ra_cat"][0],
        observations["dec_cat"][0],
        color="red",
        marker="+",
        s=80,
        linewidths=1,
        alpha=0.5,
        label="Catalog",
    )
    axis.set_xlabel("RA (deg)")
    axis.set_ylabel("Dec (deg)")
    axis.set_title(
        "{} in RA/Dec\nRA:{:.2f} deg Dec:{:.2f} deg\n{}".format(
            query.target_name,
            np.mean(observations["ra_cat"]),
            np.mean(observations["dec_cat"]),
            _station_summary(observations),
        )
    )
    axis.legend()
    axis.grid(True)
    axis.set_box_aspect(1)

    ra_centre = np.mean(observations["ra_cat"])
    dec_centre = np.mean(observations["dec_cat"])
    radius = max(
        np.max(np.abs(observations["ra_obs"] - ra_centre)),
        np.max(np.abs(observations["dec_obs"] - dec_centre)),
    )
    radius = max(radius * 1.1, 1e-8)
    axis.set_xlim(ra_centre - radius, ra_centre + radius)
    axis.set_ylim(dec_centre - radius, dec_centre + radius)
    figure.tight_layout()
    _save_figure(
        figure,
        output_dir,
        "{}_astrometry_radec.png".format(_safe_name(query.target_name)),
    )
    return figure


def plotAstrometryXiEta(query, output_dir=DEFAULT_PLOT_DIR):
    """Plot observed Xi/Eta offsets coloured by photometric residual.

    Arguments:
        query: [Query] Query containing target astrometry and photometry.

    Keyword arguments:
        output_dir: [str or Path] Directory for the generated PNG file.

    Return:
        [matplotlib.figure.Figure] The created figure, left open for the caller.

    Raises:
        TypeError: If ``query`` is not a ``Query`` instance.
        RuntimeError: If the query has no target observations.
    """
    observations = _require_observations(query)
    residual = observations["obs_mag"] - observations["cat_mag"]
    vmin, vmax = np.percentile(residual, [5, 95])
    figure, axis = plt.subplots(figsize=(8, 8))
    points = axis.scatter(
        observations["xi"],
        observations["eta"],
        c=residual,
        s=2,
        cmap="coolwarm",
        vmin=vmin,
        vmax=vmax,
    )
    figure.colorbar(points, ax=axis, label="Obs - Cat Magnitude")
    axis.axhline(0, color="red", alpha=0.25, linewidth=1)
    axis.axvline(0, color="red", alpha=0.25, linewidth=1)
    axis.scatter(
        0,
        0,
        color="red",
        marker="+",
        s=80,
        linewidths=1,
        alpha=0.5,
        label="Catalog",
    )
    axis.set_xlabel("Xi (arcseconds)")
    axis.set_ylabel("Eta (arcseconds)")
    axis.set_title(
        "{} in Xi/Eta\nRA:{:.2f} deg Dec:{:.2f} deg\n{}".format(
            query.target_name,
            np.mean(observations["ra_cat"]),
            np.mean(observations["dec_cat"]),
            _station_summary(observations),
        )
    )
    axis.grid(True)
    radius = max(
        np.max(np.abs(observations["xi"])),
        np.max(np.abs(observations["eta"])),
    )
    radius = max(radius * 1.1, 1.0)
    axis.set_xlim(-radius, radius)
    axis.set_ylim(-radius, radius)
    axis.set_box_aspect(1)
    figure.tight_layout()
    _save_figure(
        figure,
        output_dir,
        "{}_astrometry_xi_eta.png".format(_safe_name(query.target_name)),
    )
    return figure


def plotAllStars(queries, output_path=None, show=False):
    """Compare raw light curves from one or more coordinate-based queries.

    Arguments:
        queries: [Query or iterable] One query or an iterable of queries whose
            raw target light curves are to be plotted.

    Keyword arguments:
        output_path: [str or Path or None] Optional PNG destination. Its parent
            directory is created when necessary.
        show: [bool] If true, display the figure interactively.

    Return:
        [matplotlib.figure.Figure] The created figure, left open for the caller.

    Raises:
        ValueError: If no queries are supplied.
        TypeError: If an item is not a ``Query`` instance.
        RuntimeError: If any query has no target observations.
    """
    if isinstance(queries, _QUERY_TYPES):
        queries = [queries]
    queries = list(queries)
    if not queries:
        raise ValueError("At least one Query is required")

    figure, axis = plt.subplots(figsize=(16, 10))
    for query in queries:
        observations = _require_observations(query)
        axis.scatter(
            observations["jd"],
            observations["obs_mag"],
            s=1,
            alpha=0.5,
            label=query.target_name,
        )
    axis.invert_yaxis()
    axis.set_xlabel("Julian Date")
    axis.set_ylabel("Observed Magnitude")
    axis.set_title("Queried Stars")
    axis.legend(fontsize="small")
    figure.tight_layout()
    if output_path is not None:
        output_path = Path(os.path.expanduser(str(output_path)))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return figure


def saveBinnedPlots(
    queries,
    bin_seconds=60,
    output_dir="~/RMS_data/plots",
):
    """Save time-binned raw light curves for one or more Query objects.

    Arguments:
        queries: [Query or iterable] One query or an iterable of queries to
            plot.

    Keyword arguments:
        bin_seconds: [float] Width of each time bin in seconds.
        output_dir: [str or Path] Directory where per-target PNG files are
            written.

    Return:
        [list] Paths to the generated plot files.

    Raises:
        ValueError: If ``bin_seconds`` is not positive.
        TypeError: If an item is not a ``Query`` instance.
        RuntimeError: If any query has no target observations.
        OSError: If the output directory or a plot cannot be written.
    """
    if isinstance(queries, _QUERY_TYPES):
        queries = [queries]
    output_dir = Path(os.path.expanduser(str(output_dir)))
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    bin_days = float(bin_seconds) / 86400.0
    if bin_days <= 0:
        raise ValueError("bin_seconds must be greater than zero")

    for query in queries:
        observations = _require_observations(query)
        jd = observations["jd"]
        magnitude = observations["obs_mag"]
        indices = np.floor((jd - np.min(jd)) / bin_days).astype(int)
        binned_jd = np.asarray([
            np.mean(jd[indices == index]) for index in np.unique(indices)
        ])
        binned_magnitude = np.asarray([
            np.mean(magnitude[indices == index]) for index in np.unique(indices)
        ])

        figure, axis = plt.subplots(figsize=(12, 6))
        axis.plot(binned_jd, binned_magnitude, ".", markersize=2)
        axis.invert_yaxis()
        axis.set_xlabel("Julian Date")
        axis.set_ylabel("Observed Magnitude")
        axis.set_title(query.target_name)
        figure.tight_layout()
        saved_paths.append(_save_figure(
            figure,
            output_dir,
            "{}.png".format(_safe_name(query.target_name)),
        ))
        plt.close(figure)
    return saved_paths


def plotPhaseFoldedStar(
    query,
    period_days,
    epoch=None,
    phase_bins=100,
    output_dir=".",
    method=None,
    n_periods=1,
):
    """Plot the target raw or differential light curve folded by period.

    Arguments:
        query: [Query] Query providing the raw or differential light curve.
        period_days: [float] Period used to calculate phase, in days.

    Keyword arguments:
        epoch: [float or None] Julian date corresponding to phase zero. If
            omitted, the query selects an epoch from the data.
        phase_bins: [int] Number of bins over the central phase cycle.
        output_dir: [str or Path] Directory for the generated PNG file.
        method: [str or None] Differential method to plot. ``None`` plots the
            raw target magnitudes.
        n_periods: [int] Distinct periods to display; one repeats the cycle.

    Return:
        [matplotlib.figure.Figure] The created figure, left open for the caller.

    Raises:
        RuntimeError: If the requested light curve has no observations.
        ValueError: If the period or method is invalid.
        OSError: If the figure cannot be saved.
    """
    if method is None:
        phase, magnitude, epoch = query.phaseFold(period_days, epoch, n_periods=n_periods)
        label = "Magnitude"
    else:
        phase, magnitude, epoch = query.phaseFoldDifferential(
            period_days,
            method=method,
            epoch=epoch,
            n_periods=n_periods,
        )
        label = "{} differential magnitude".format(method)

    phase_plot, magnitude_plot, _ = _binned_phase_display(
        phase, magnitude, phase_bins, n_periods
    )

    figure, axis = plt.subplots(figsize=(12, 6))
    axis.plot(phase_plot, magnitude_plot, "o-", markersize=3, linewidth=1)
    axis.invert_yaxis()
    axis.set_xlabel("Phase")
    if method is None:
        axis.set_ylabel(label)
    else:
        _set_differential_magnitude_axis(
            axis,
            query.target_mag,
            method,
            magnitude,
        )
    axis.set_title(
        "{}\nPeriod = {:.6f} d\nBins = {}".format(
            query.target_name,
            period_days,
            phase_bins,
        )
    )
    axis.set_xlim(*_phase_limits(n_periods))
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    _save_figure(
        figure,
        output_dir,
        "{}_phase.png".format(_safe_name(query.target_name)),
    )
    return figure


def plotDifferentialEnsemble(
    query,
    period_days,
    epoch=None,
    phase_bins=100,
    output_dir=".",
    method="ensemble_mean",
    n_periods=1,
):
    """Plot the selected differential light curve folded on a period.

    Arguments:
        query: [Query] Query providing selected reference stars and observations.
        period_days: [float] Period used to calculate phase, in days.

    Keyword arguments:
        epoch: [float or None] Julian date corresponding to phase zero.
        phase_bins: [int] Number of bins over the central phase cycle.
        output_dir: [str or Path] Directory for the generated PNG file.
        method: [str] Differential strategy used to combine the references.
        n_periods: [int] Distinct periods to display; one repeats the cycle.

    Return:
        [matplotlib.figure.Figure] The created figure, left open for the caller.

    Raises:
        RuntimeError: If no differential observations are available.
        ValueError: If the period or method is invalid.
        OSError: If the figure cannot be saved.
    """
    metadata = query.metadata()
    jd, differential = query.differentialLightCurve(method=method)[:2]
    if not len(jd):
        raise RuntimeError(
            "No differential data for {}".format(query.target_name)
        )

    phase, differential, epoch = query.phaseFoldDifferential(
        period_days,
        method=method,
        epoch=epoch,
        n_periods=n_periods,
    )
    phase_plot, magnitude_plot, _ = _binned_phase_display(
        phase, differential, phase_bins, n_periods
    )

    figure, axis = plt.subplots(figsize=(12, 6))
    axis.invert_yaxis()
    axis.plot(phase_plot, magnitude_plot, "o-", markersize=3, linewidth=1)
    axis.axvline(0.0, color="grey", linestyle="--", alpha=0.5)
    axis.set_xlabel(
        "Phase\n(given period of {} days and {} bins)".format(
            period_days,
            phase_bins,
        )
    )
    _set_differential_magnitude_axis(
        axis,
        metadata["target_mag"],
        method,
        differential,
    )
    axis.set_title(
        "{}\nRA={:.4f} Dec={:.4f}\n{} reference stars, {} observations".format(
            query.target_name,
            metadata["target_ra"],
            metadata["target_dec"],
            metadata["reference_count"],
            metadata["observation_count"],
        )
    )
    axis.set_xlim(*_phase_limits(n_periods))
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    _save_figure(
        figure,
        output_dir,
        "{}_differential_phase.png".format(_safe_name(query.target_name)),
    )
    return figure


def plotUnfoldedDifferential(
    query,
    method="ensemble_mean",
    time_bins=100,
    output_dir=".",
    output_filename=None,
):
    """Plot a time-binned unfolded differential light curve against Julian date."""
    if not isinstance(query, _QUERY_TYPES):
        raise TypeError("Expected a Query instance")
    if (
        isinstance(time_bins, bool)
        or not isinstance(time_bins, (int, np.integer))
        or time_bins <= 0
    ):
        raise ValueError("time_bins must be a positive integer")
    jd, differential = query.differentialLightCurve(method=method)[:2]
    if not len(jd):
        raise RuntimeError(
            "No differential observations available for {} using {}".format(
                query.target_name,
                method,
            )
        )
    binned_jd, binned_differential, bin_counts = _bin_time_series(
        jd,
        differential,
        time_bins,
    )

    figure, axis = plt.subplots(figsize=(12, 6))
    axis.plot(binned_jd, binned_differential, "o-", markersize=3, linewidth=1)
    axis.invert_yaxis()
    axis.set_xlabel("Julian Date")
    _set_differential_magnitude_axis(
        axis,
        query.target_mag,
        method,
        binned_differential,
    )
    axis.set_title(
        "{} — unfolded differential light curve ({}; {} time bins, {} populated)".format(
            query.target_name,
            method.replace("_", " "),
            time_bins,
            len(bin_counts),
        )
    )
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    filename = output_filename or "{}_unfolded.png".format(
        _safe_name(query.target_name)
    )
    _save_figure(figure, output_dir, filename)
    return figure


def plotQueryLayout(
    query,
    period_days,
    method="ensemble_mean",
    epoch=None,
    phase_bins=100,
    output_dir=DEFAULT_PLOT_DIR,
    output_filename=None,
    target_title=None,
    include_station_map=False,
    plot_all_raw_data=False,
    gcvs_catalog=None,
    plot_predicted_light_curve=True,
    n_periods=1,
):
    """Create and save a raw, differential, magnitude, and astrometry plot.

    The upper panels show the target raw and differential phase curves. The
    third panel compares the target's catalogue magnitude with its selected
    references. The lower panels show catalogue geometry in degrees and
    target-only observed Xi/Eta positions in arcseconds.

    Arguments:
        query: [Query] Query containing a target and applied reference stars.
        period_days: [float] Period used to calculate phase, in days.

    Keyword arguments:
        method: [str] Differential strategy used for the ensemble panel.
        epoch: [float or None] Julian date corresponding to phase zero. If
            omitted, the earliest raw observation is used.
        phase_bins: [int] Number of bins over the central phase cycle.
        output_dir: [str or Path] Directory for the generated image.
        output_filename: [str or None] Optional output filename. If omitted,
            a name based on the target is used.
        target_title: [str or None] Optional display name for the plot title.
        include_station_map: [bool] If true, add a world map of contributing
            stations beneath the other panels.
        plot_all_raw_data: [bool] If true, draw every target observation in the
            raw phase panel. Otherwise draw a random sample of at most 1,000
            points.
        gcvs_catalog: [GCVS or None] Optional GCVS catalog to use for the
            expected-magnitude overlay. The default loads ``share/gcvs5.txt``.
        plot_predicted_light_curve: [bool] Whether to overlay the GCVS
            estimated light curve.
        n_periods: [int] Distinct periods to display; one repeats the cycle.

    Return:
        [matplotlib.figure.Figure] The created figure, left open for the caller.

    Raises:
        TypeError: If ``query`` is not a ``Query`` instance.
        ValueError: If the period or bin count is not positive.
        RuntimeError: If required raw or differential observations are missing.
        OSError: If the figure cannot be saved.
    """
    if not isinstance(query, _QUERY_TYPES):
        raise TypeError("Expected a Query instance")
    if period_days <= 0:
        raise ValueError("period_days must be greater than zero")
    if phase_bins <= 0:
        raise ValueError("phase_bins must be greater than zero")
    Query._validate_n_periods(n_periods)

    target_observations = _require_observations(query)
    reference_observations = query.usedReferenceLightCurves()
    stars = {query.target_name: target_observations}
    stars.update(reference_observations)

    raw_phase, raw_magnitude, fold_epoch = query.phaseFold(
        period_days, epoch, n_periods=n_periods
    )
    differential_jd, differential_magnitude = query.differentialLightCurve(
        method=method
    )[:2]
    if not len(differential_jd):
        raise RuntimeError(
            "No differential observations available for {} using {}".format(
                query.target_name,
                method,
            )
        )
    differential_phase, differential_magnitude, _ = Query._phase_fold_data(
        differential_jd,
        differential_magnitude,
        period_days,
        epoch=fold_epoch,
        n_periods=n_periods,
    )

    figure_height = 21 if include_station_map else 18
    figure = plt.figure(
        figsize=(15, figure_height),
        constrained_layout=True,
    )
    height_ratios = (1, 1, 0.8, 1.15, 1.15) if include_station_map else (
        1,
        1,
        0.8,
        1.15,
    )
    grid = figure.add_gridspec(
        len(height_ratios),
        2,
        height_ratios=height_ratios,
    )
    raw_axis = figure.add_subplot(grid[0, :])
    differential_axis = figure.add_subplot(grid[1, :])
    magnitude_axis = figure.add_subplot(grid[2, :])
    catalogue_axis = figure.add_subplot(grid[3, 0])
    observed_axis = figure.add_subplot(grid[3, 1])
    if include_station_map:
        station_axis = figure.add_subplot(grid[4, :])

    raw_display_phase, raw_display_magnitude, raw_bin_count = _binned_phase_display(
        raw_phase, raw_magnitude, phase_bins, n_periods
    )
    raw_point_count = len(raw_phase) if plot_all_raw_data else min(1000, len(raw_phase))
    if raw_point_count < len(raw_phase):
        raw_sample_indices = np.random.default_rng().choice(
            len(raw_phase),
            size=raw_point_count,
            replace=False,
        )
        raw_plot_phase = raw_phase[raw_sample_indices]
        raw_plot_magnitude = raw_magnitude[raw_sample_indices]
    else:
        raw_plot_phase = raw_phase
        raw_plot_magnitude = raw_magnitude
    raw_axis.scatter(
        raw_plot_phase,
        raw_plot_magnitude,
        s=3,
        color="0.55",
        alpha=0.12,
        linewidths=0,
        label=(
            "Raw GMN Data"
            if plot_all_raw_data
            else "Random sample of raw GMN data"
        ),
    )
    raw_axis.plot(
        raw_display_phase,
        raw_display_magnitude,
        "ko",
        markersize=2.5,
        linewidth=0,
        label="Binned GMN Data",
    )
    raw_axis.set_xlim(*_phase_limits(n_periods))
    raw_axis.set_xlabel("Phase")
    raw_axis.set_ylabel("Magnitude")
    station_count = len(set(str(station) for station in target_observations["station"]))
    raw_axis.set_title(
        "Total of {} observations, {} bins, {:.1f} measurements per bin".format(
            len(target_observations),
            len(raw_bin_count),
            float(np.mean(raw_bin_count)) if len(raw_bin_count) else 0.0,
        )
    )
    raw_axis.invert_yaxis()
    raw_axis.grid(True, alpha=0.3)
    if plot_predicted_light_curve:
        try:
            gcvs_catalog = (
                gcvs_catalog if gcvs_catalog is not None else _default_gcvs_catalog()
            )
            model_phase = np.linspace(*_phase_limits(n_periods), 1001)
            expected_magnitudes = gcvs_catalog.expectedMagnitude(
                query.target_ra,
                query.target_dec,
                fold_epoch + model_phase * period_days,
            )
        except FileNotFoundError:
            raw_axis.text(
                0.99,
                0.98,
                "GCVS catalog unavailable",
                transform=raw_axis.transAxes,
                ha="right",
                va="top",
                fontsize="small",
            )
        except (LookupError, ValueError) as error:
            raw_axis.text(
                0.99,
                0.98,
                "GCVS prediction unavailable: {}".format(error),
                transform=raw_axis.transAxes,
                ha="right",
                va="top",
                fontsize="x-small",
            )
        else:
            gcvs_star = gcvs_catalog.nearestStar(
                query.target_ra,
                query.target_dec,
            )
            raw_axis.plot(
                model_phase,
                expected_magnitudes,
                color="tab:purple",
                linewidth=1.2,
                label="GCVS estimate ({})".format(gcvs_star.name),
            )
    raw_axis.legend(fontsize="small")

    diff_display_phase, diff_display_magnitude, diff_bin_count = _binned_phase_display(
        differential_phase, differential_magnitude, phase_bins, n_periods
    )
    #differential_axis.scatter(
    #    differential_phase,
    #    differential_magnitude,
    #    s=3,
    #    color="tab:red",
    #    alpha=0.16,
    #    linewidths=0,
    #    label="Differential observations",
    #)
    differential_axis.plot(
        diff_display_phase,
        diff_display_magnitude,
        color="red",
        marker="o",
        markerfacecolor="black",
        markeredgecolor="black",
        markersize=3,
        linewidth=0.8,
    )
    differential_axis.set_xlim(*_phase_limits(n_periods))
    differential_axis.set_xlabel(
        "Phase (given period of {} days)".format(period_days)
    )
    _set_differential_magnitude_axis(
        differential_axis,
        query.target_mag,
        method,
        diff_display_magnitude,
    )
    mean_per_bin = (
        float(np.mean(diff_bin_count)) if len(diff_bin_count) else 0.0
    )
    differential_axis.set_title(
        "{}: {} observations, {} populated bins, {:.1f} measurements per bin".format(
            method.replace("_", " ").title(),
            len(differential_jd),
            len(diff_bin_count),
            mean_per_bin,
        )
    )
    differential_axis.invert_yaxis()
    differential_axis.grid(True, alpha=0.3)

    magnitude_rows = [
        (query.target_name, float(query.target_mag), True),
    ]
    magnitude_rows.extend(
        (star_name, float(observations["cat_mag"][0]), False)
        for star_name, observations in sorted(reference_observations.items())
        if len(observations)
    )
    magnitude_rows.sort(key=lambda row: (-row[1], row[0]))
    magnitude_x = list(range(len(magnitude_rows)))
    for x, (star_name, magnitude, is_target) in zip(
        magnitude_x,
        magnitude_rows,
    ):
        magnitude_axis.scatter(
            x,
            magnitude,
            color="tab:red" if is_target else "tab:blue",
            marker="*" if is_target else "o",
            s=110 if is_target else 45,
            zorder=3,
        )
        magnitude_axis.annotate(
            "{:.2f}".format(magnitude),
            (x, magnitude),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    magnitude_axis.axhline(
        query.target_mag,
        color="tab:red",
        linestyle="--",
        linewidth=1.0,
        alpha=0.7,
    )
    magnitude_axis.set_xticks(magnitude_x)
    magnitude_axis.set_xticklabels(
        [row[0] for row in magnitude_rows],
        rotation=30,
        ha="right",
    )
    magnitude_axis.set_ylabel("Catalogue magnitude")
    magnitude_axis.set_title("Target and selected reference-star magnitudes")
    magnitude_values = [row[1] for row in magnitude_rows]
    magnitude_span = max(magnitude_values) - min(magnitude_values)
    magnitude_padding = max(magnitude_span * 0.12, 0.1)
    magnitude_axis.set_ylim(
        max(magnitude_values) + magnitude_padding,
        min(magnitude_values) - magnitude_padding,
    )
    magnitude_axis.grid(axis="y", alpha=0.25)

    target_ra = query.target_ra
    target_dec = query.target_dec
    annotations = {}
    catalogue_x = []
    catalogue_y = []
    catalogue_names = []
    for star_name, observations in stars.items():
        if not len(observations):
            continue

        cat_ra = float(observations["ra_cat"][0])
        cat_dec = float(observations["dec_cat"][0])
        xi_cat, eta_cat = encodeOffsetGnomonic(
            cat_ra,
            cat_dec,
            target_ra,
            target_dec,
        )
        catalogue_x.append(float(xi_cat) / 3600.0)
        catalogue_y.append(float(eta_cat) / 3600.0)
        catalogue_names.append(star_name)

        annotations[star_name] = {
            "mag": float(observations["cat_mag"][0]),
            "count": len(observations),
        }

    catalogue_axis.set_title("Reference geometry")
    catalogue_axis.set_xlabel("Xi from target (degrees)")
    catalogue_axis.set_ylabel("Eta from target (degrees)")
    catalogue_axis.grid(True, alpha=0.3)
    catalogue_axis.set_aspect("equal", adjustable="datalim")

    catalogue_axis.scatter(
        catalogue_x,
        catalogue_y,
        s=30,
        marker="o",
        color="tab:blue",
    )
    observed_axis.set_title(
        "Observed target positions\nCatalogue RA={:.3f}, Dec={:.3f}, n={}".format(
            target_ra,
            target_dec,
            len(target_observations),
        )
    )
    observed_axis.set_xlabel("Xi (arcseconds)")
    observed_axis.set_ylabel("Eta (arcseconds)")
    observed_axis.grid(True, alpha=0.3)
    observed_axis.set_aspect("equal", adjustable="datalim")
    observed_axis.scatter(
        target_observations["xi"],
        target_observations["eta"],
        s=8,
        marker=".",
        color="tab:blue",
        alpha=0.25,
        label="Target observations",
    )
    observed_axis.scatter(
        0,
        0,
        marker="+",
        s=60,
        color="red",
        label="Catalogue position",
    )
    observed_radius = max(
        float(np.max(np.abs(target_observations["xi"]))),
        float(np.max(np.abs(target_observations["eta"]))),
    )
    observed_radius = max(observed_radius * 1.1, 1e-3)
    observed_axis.set_xlim(-observed_radius, observed_radius)
    observed_axis.set_ylim(-observed_radius, observed_radius)

    for x, y, star_name in zip(catalogue_x, catalogue_y, catalogue_names):
        info = annotations[star_name]
        label = "{}\nmag {:.2f}, n={}".format(
            star_name,
            info["mag"],
            info["count"],
        )
        catalogue_axis.annotate(label, (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7)

    catalogue_axis.scatter(
        0,
        0,
        marker="*",
        s=100,
        color="red",
        label=query.target_name,
    )
    catalogue_radius = max(
        max((abs(value) for value in catalogue_x), default=0.0),
        max((abs(value) for value in catalogue_y), default=0.0),
    )
    catalogue_radius = max(catalogue_radius * 1.3, 1e-8)
    catalogue_axis.set_xlim(-catalogue_radius, catalogue_radius)
    catalogue_axis.set_ylim(-catalogue_radius, catalogue_radius)
    observed_axis.legend(fontsize="small", loc="best")

    if include_station_map:
        station_names = sorted(
            set(str(station) for station in target_observations["station"])
        )
        plotStationLocations(station_names, axis=station_axis)

    figure.suptitle(
        "{} from {} GMN station{} | period {:.6f} d | epoch {:.6f} | method {}".format(
            target_title or query.target_name,
            station_count,
            "" if station_count == 1 else "s",
            period_days,
            fold_epoch,
            method,
        )
    )
    _save_figure(
        figure,
        output_dir,
        output_filename or "{}_query_layout.png".format(_safe_name(query.target_name)),
    )
    return figure


def _reference_coordinates_from_row(row):
    """Read one or more reference RA/Dec pairs from a CSV record.

    Reference columns use ``reference_ra``/``reference_dec`` for the first
    pair, with optional numeric suffixes for additional pairs.

    Arguments:
        row: [dict] CSV row keyed by column name.

    Return:
        [list] Ordered pairs of floating-point RA and Dec coordinates.

    Raises:
        ValueError: If an RA/Dec pair is incomplete or contains invalid
            coordinates.
    """
    indexed_columns = {}
    for column in row:
        match = re.fullmatch(r"reference_(ra|dec)(?:_(\d+))?", column)
        if match:
            index = int(match.group(2) or 1)
            indexed_columns.setdefault(index, {})[match.group(1)] = column

    coordinates = []
    for index, columns in sorted(indexed_columns.items()):
        if set(columns) != {"ra", "dec"}:
            raise ValueError(
                "Reference coordinate columns must provide both RA and Dec "
                "for reference {}".format(index)
            )
        ra = row[columns["ra"]].strip()
        dec = row[columns["dec"]].strip()
        if not ra and not dec:
            continue
        if not ra or not dec:
            raise ValueError(
                "Reference RA and Dec must both be provided for reference {}".format(index)
            )
        coordinates.append((float(ra), float(dec)))
    return coordinates


def plotQueriesFromCsv(
    csv_path,
    catalog,
    output_dir=DEFAULT_PLOT_DIR,
    method=None,
    show=False,
    pdf_path=None,
    include_station_map=False,
    host=None,
    port=None,
    username=None,
    key_filename=None,
    known_hosts=None,
    passphrase=None,
    n_periods=1,
):
    """Create a multipage PDF from plots generated for CSV records.

    All row PNGs are kept in one temporary directory until the PDF has been
    written, then removed automatically.

    Arguments:
        csv_path: [str or Path] CSV file containing target and reference
            coordinates.
        catalog: [Catalog] Catalogue used to resolve the target and
            reference coordinates.

    Keyword arguments:
        output_dir: [str or Path] Retained for API compatibility; unused in
            CSV mode.
        method: [str or None] Differential method override for every row.
        show: [bool] If true, display generated figures after processing.
        pdf_path: [str or Path or None] Destination for the multipage PDF.
        include_station_map: [bool] If true, include a map of contributing
            stations in every generated plot.
        host: [str or None] Remote QueryServer host; if supplied, queries run
            through QueryRemote instead of locally.
        port: [int or None] Remote QueryServer port. Required with ``host``.
        username: [str or None] SSH username for public-key authentication.
        key_filename: [str or Path or None] Client private-key path.
        known_hosts: [str or Path or None] Optional known-hosts file; system
            host keys are also checked.
        passphrase: [str or None] Passphrase for an encrypted private key.
        n_periods: [int] Distinct periods to display; one repeats the cycle.

    Return:
        [list] Path to the generated PDF, or an empty list if no PDF page was
            generated.
    """
    Query._validate_n_periods(n_periods)
    with tempfile.TemporaryDirectory(
        prefix="rms-starpipeline-csv-"
    ) as temporary_dir:
        return _plotQueriesFromCsv(
            csv_path,
            catalog,
            method=method,
            show=show,
            pdf_path=pdf_path,
            include_station_map=include_station_map,
            host=host,
            port=port,
            username=username,
            key_filename=key_filename,
            known_hosts=known_hosts,
            passphrase=passphrase,
            n_periods=n_periods,
            temporary_dir=temporary_dir,
        )


def _plotQueriesFromCsv(
    csv_path,
    catalog,
    temporary_dir,
    method=None,
    show=False,
    pdf_path=None,
    include_station_map=False,
    host=None,
    port=None,
    username=None,
    key_filename=None,
    known_hosts=None,
    passphrase=None,
    n_periods=1,
):
    """Create one Query layout plot for each coordinate-based CSV record.

    The CSV requires ``target_ra``, ``target_dec``, and ``period_days``.
    Reference coordinates are optional; when omitted, five reference stars
    are selected automatically. An optional ``target_star`` value is used as
    the plot title without requiring a matching catalogue entry. Additional
    reference pairs may use numbered suffixes, such as ``reference_ra_2`` and
    ``reference_dec_2``.

    Arguments:
        csv_path: [str or Path] CSV file containing target and reference
            coordinates.
        catalog: [Catalog] Catalogue used by ``Query`` to resolve the target
            and reference coordinates.

    Keyword arguments:
        method: [str or None] Differential method override for every row. If
            omitted, a row's optional ``method`` value is used, otherwise
            single-reference or ensemble-mean is selected according to the
            number of selected references.
        show: [bool] If true, display generated figures interactively after
            processing the CSV. By default figures are closed after saving.
        pdf_path: [str or Path or None] Optional destination for a multipage
            PDF containing a flattened raster rendering of every generated
            plot.
        include_station_map: [bool] If true, add a map of contributing
            stations to every generated plot.
        host: [str or None] Remote QueryServer host; if supplied, queries run
            through QueryRemote instead of locally.
        port: [int or None] Remote QueryServer port. Required with ``host``.
        username: [str or None] SSH username for public-key authentication.
        key_filename: [str or Path or None] Client private-key path.
        known_hosts: [str or Path or None] Optional known-hosts file; system
            host keys are also checked.
        passphrase: [str or None] Passphrase for an encrypted private key.

    Return:
        [list] Path to the generated PDF, or an empty list if no PDF page was
            generated.

    Raises:
        ValueError: If required CSV headers or row values are invalid, a
            coordinate cannot be resolved, or a row cannot produce a plot.
        TypeError: If remote connection options are incomplete.
        FileNotFoundError: If ``csv_path`` does not exist.
        OSError: If the CSV, generated PNGs, or PDF cannot be read or written.
    """
    output_paths = []
    figures = []
    image_paths = []
    remote_options = {}
    remote_requested = any(
        option is not None
        for option in (host, port, username, key_filename, known_hosts, passphrase)
    )
    if remote_requested:
        if host is None or port is None or username is None or key_filename is None:
            raise TypeError(
                "Remote queries require host, port, username, and key_filename"
            )
        remote_options = {
            "host": host,
            "port": port,
            "username": username,
            "key_filename": key_filename,
            "known_hosts": known_hosts,
            "passphrase": passphrase,
        }
    if pdf_path is not None:
        pdf_path = Path(os.path.expanduser(str(pdf_path)))
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(csv_path, newline="", encoding="utf-8-sig") as csv_file:
            reader = csv.DictReader(csv_file)
            if reader.fieldnames is None:
                raise ValueError("CSV file has no header: {}".format(csv_path))

            headers = set(reader.fieldnames)
            required_columns = {"target_ra", "target_dec", "period_days"}
            if not required_columns <= headers:
                raise ValueError(
                    "CSV requires target_ra, target_dec and period_days columns"
                )
            for row_number, row in enumerate(reader, start=2):
                if not any(value and value.strip() for value in row.values() if value is not None):
                    continue
                figure = None
                query = None
                try:
                    period_days = float(row["period_days"])
                    if period_days <= 0:
                        raise ValueError("period_days must be greater than zero")

                    target_ra = float(row["target_ra"])
                    target_dec = float(row["target_dec"])
                    query = Query(
                        target_ra,
                        target_dec,
                        catalog=catalog,
                        **remote_options,
                    )
                    target_title = (row.get("target_star") or "").strip() or None

                    reference_names = []
                    reference_coordinates = _reference_coordinates_from_row(row)
                    if reference_coordinates:
                        for reference_ra, reference_dec in reference_coordinates:
                            matches = catalog.queryRaDec(
                                reference_ra,
                                reference_dec,
                                radius_deg=0.1,
                                n_brightest=1,
                            )[0]
                            if not matches:
                                raise ValueError(
                                    "No catalogue reference found near RA={}, Dec={}".format(
                                        reference_ra,
                                        reference_dec,
                                    )
                                )
                            reference_names.append(matches[0][0])
                        query.applyReferenceStars(reference_names)
                    else:
                        reference_names = query.selectReferenceStars(
                            min_observations=1,
                            n_references=5,
                        )
                        if not reference_names:
                            print(
                                "Row {}: skipped because no reference stars with "
                                "archive observations were found near target {}".format(
                                    row_number,
                                    query.target_name,
                                )
                            )
                            continue
                    row_method = (row.get("method") or "").strip()
                    selected_method = method or row_method or (
                        "single_reference"
                        if len(reference_names) == 1
                        else "ensemble_mean"
                    )
                    if selected_method not in Query._DIFFERENTIAL_METHODS:
                        raise ValueError(
                            "Unsupported differential method {!r}".format(
                                selected_method
                            )
                        )
                    if selected_method == "single_reference" and len(reference_names) != 1:
                        raise ValueError(
                            "single_reference requires exactly one reference star"
                        )

                    filename = "{}_{:g}d_{}_query_layout.png".format(
                        "{}_row{:03d}".format(
                            _safe_name(query.target_name),
                            row_number,
                        ),
                        period_days,
                        selected_method,
                    )
                    figure = plotQueryLayout(
                        query,
                        period_days=period_days,
                        method=selected_method,
                        output_dir=temporary_dir,
                        output_filename=filename,
                        target_title=target_title,
                        include_station_map=include_station_map,
                        n_periods=n_periods,
                    )
                    image_paths.append(Path(temporary_dir) / filename)
                    if show:
                        figures.append(figure)
                    else:
                        plt.close(figure)
                    print(
                        "Row {}: plotted {} using {} with {} reference star(s)".format(
                            row_number,
                            query.target_name,
                            selected_method,
                            len(reference_names),
                        )
                    )
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        "Invalid CSV row {}: {}".format(row_number, error)
                    ) from error
                except RuntimeError as error:
                    if figure is not None:
                        plt.close(figure)
                    print(
                        "Row {}: skipped because plotting failed: {}".format(
                            row_number,
                            error,
                        )
                    )
                finally:
                    if query is not None and hasattr(query, "close"):
                        query.close()
    finally:
        if pdf_path is not None and image_paths:
            with PdfPages(str(pdf_path)) as pdf_writer:
                for image_path in image_paths:
                    _save_flattened_pdf_page(pdf_writer, image_path)
            output_paths.append(pdf_path)

    if figures:
        plt.show()
        for figure in figures:
            plt.close(figure)
    return output_paths


def _plotGcvsRawLightCurve(
    query,
    gcvs_star,
    output_dir,
    output_filename,
    gcvs_catalog,
    n_periods=1,
):
    """Plot raw observations when differential plotting is unavailable."""
    Query._validate_n_periods(n_periods)
    observations = query.rawLightCurve()
    if not len(observations):
        raise RuntimeError(
            "No archived observations are available for {}".format(query.target_name)
        )

    figure, axis = plt.subplots(figsize=(12, 6))
    period = gcvs_star.period_days
    epoch = gcvs_star.epoch_jd
    if period is not None and period > 0.0:
        fold_epoch = (
            epoch + 2_400_000.0
            if epoch is not None
            else float(np.min(observations["jd"]))
        )
        if n_periods == 1:
            phase = np.mod((observations["jd"] - fold_epoch) / period, 1.0)
            phase[phase > 0.5] -= 1.0
        else:
            phase, _, _ = Query._phase_fold_data(
                observations["jd"], observations["obs_mag"], period,
                epoch=fold_epoch, n_periods=n_periods,
            )
            axis.set_xlim(*_phase_limits(n_periods))
        x_values = phase
        axis.set_xlabel("Phase (GCVS period {:.8g} days)".format(period))
        if epoch is not None:
            model_limits = (-0.5, 0.5) if n_periods == 1 else _phase_limits(n_periods)
            model_phase = np.linspace(*model_limits, 1001)
            model_jd = fold_epoch + model_phase * period
            try:
                predicted_magnitude = gcvs_catalog.expectedMagnitude(
                    gcvs_star.ra_deg,
                    gcvs_star.dec_deg,
                    model_jd,
                )
            except (LookupError, ValueError) as error:
                axis.text(
                    0.99,
                    0.98,
                    "GCVS prediction unavailable: {}".format(error),
                    transform=axis.transAxes,
                    ha="right",
                    va="top",
                    fontsize="x-small",
                )
            else:
                axis.plot(
                    model_phase,
                    predicted_magnitude,
                    color="tab:purple",
                    linewidth=1.2,
                    label="GCVS estimated magnitude",
                )
    else:
        x_values = observations["jd"]
        axis.set_xlabel("Julian Date")

    point_count = min(len(observations), 50_000)
    if point_count < len(observations):
        indices = np.random.default_rng(0).choice(
            len(observations),
            size=point_count,
            replace=False,
        )
        x_values = x_values[indices]
        magnitudes = observations["obs_mag"][indices]
    else:
        magnitudes = observations["obs_mag"]
    axis.scatter(
        x_values,
        magnitudes,
        s=4,
        alpha=0.25,
        color="tab:blue",
        linewidths=0,
        label="Raw archive observations",
    )
    axis.invert_yaxis()
    axis.set_ylabel("Observed magnitude")
    axis.set_title(
        "{} ({}) — {} archived observations".format(
            query.target_name,
            gcvs_star.name,
            len(observations),
        )
    )
    axis.grid(True, alpha=0.3)
    axis.legend(fontsize="small")
    figure.tight_layout()
    _save_figure(figure, output_dir, output_filename)
    return figure


def plotGCVSStarsFromArchive(
    catalog,
    pdf_path,
    archive_path=LIGHT_CURVE_TEMPLATE_PATH,
    min_observations=1000,
    match_radius_deg=0.1,
    method=None,
    include_station_map=False,
    gcvs_catalog=None,
    n_periods=1,
):
    """Create a flattened PDF of GCVS stars with sufficient archived data.

    Every GCVS coordinate is matched to the nearest star-catalogue entry
    within ``match_radius_deg``. The matched archive light curve is counted,
    and stars meeting ``min_observations`` with a usable period are plotted as
    folded multi-panel plots. Pages are grouped by constellation and include
    nested constellation/star PDF bookmarks. If differential data cannot be
    plotted, a raw light-curve page is used.

    Arguments:
        catalog: [Catalog] Star catalogue used to resolve GCVS positions.
        pdf_path: [str or Path] Destination for the flattened multipage PDF.

    Keyword arguments:
        archive_path: [str or Path] Root containing per-star archive
            directories.
        min_observations: [int] Minimum archived target observations per page.
        match_radius_deg: [float] Maximum GCVS-to-star-catalogue separation.
        method: [str or None] Differential method override for generated
            differential plots.
        include_station_map: [bool] Include the contributing-stations map in
            folded plots.
        gcvs_catalog: [GCVS or None] GCVS entries to process. Defaults to the
            repository's ``share/gcvs5.txt`` catalog.
        n_periods: [int] Distinct periods to display; one retains the usual plot.

    Return:
        [list] The generated PDF path, or an empty list if no star meets the
        observation threshold.

    Raises:
        ValueError: If options are invalid.
        OSError: If the catalog, archive, or output PDF cannot be read/written.
    """
    Query._validate_n_periods(n_periods)
    if (
        isinstance(min_observations, bool)
        or not isinstance(min_observations, (int, np.integer))
        or min_observations < 1
    ):
        raise ValueError("min_observations must be a positive integer")
    if (
        not math.isfinite(float(match_radius_deg))
        or not 0.0 < float(match_radius_deg) <= 180.0
    ):
        raise ValueError("match_radius_deg must be greater than 0 and at most 180")
    if method is not None and method not in Query._DIFFERENTIAL_METHODS:
        raise ValueError("Unsupported differential method {!r}".format(method))

    archive_path = Path(os.path.expanduser(str(archive_path)))
    if not archive_path.is_dir():
        raise FileNotFoundError(
            "Photometry archive directory does not exist: {}".format(archive_path)
        )
    pdf_path = Path(os.path.expanduser(str(pdf_path)))
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    gcvs_catalog = (
        gcvs_catalog
        if gcvs_catalog is not None
        else GCVS(match_radius_deg=match_radius_deg)
    )
    positioned_stars = [
        star
        for star in gcvs_catalog.stars
        if math.isfinite(star.ra_deg) and math.isfinite(star.dec_deg)
    ]
    if not positioned_stars:
        raise ValueError("GCVS catalog contains no stars with valid coordinates")

    page_records = []
    seen_catalog_names = set()
    summary = {
        "matched": 0,
        "above_threshold": 0,
        "plotted": 0,
        "not_found": 0,
        "no_period": 0,
        "below_threshold": 0,
        "failed": 0,
        "duplicate_matches": 0,
    }
    with tempfile.TemporaryDirectory(prefix="rms-starpipeline-gcvs-") as temp_dir:
        for start in range(0, len(positioned_stars), 1000):
            batch = positioned_stars[start:start + 1000]
            matches = catalog.queryRaDec(
                np.asarray([star.ra_deg for star in batch]),
                np.asarray([star.dec_deg for star in batch]),
                radius_deg=match_radius_deg,
                n_brightest=100,
            )
            for gcvs_star, candidates in zip(batch, matches):
                if not candidates:
                    summary["not_found"] += 1
                    continue
                candidate = min(candidates, key=lambda match: match[4])
                target_name = candidate[0]
                summary["matched"] += 1
                if (
                    gcvs_star.period_days is None
                    or not math.isfinite(float(gcvs_star.period_days))
                    or gcvs_star.period_days <= 0
                ):
                    summary["no_period"] += 1
                    print(
                        "Skipped {} (GCVS {}): no usable period".format(
                            target_name,
                            gcvs_star.name,
                        )
                    )
                    continue
                if target_name in seen_catalog_names:
                    summary["duplicate_matches"] += 1
                    continue
                seen_catalog_names.add(target_name)
                if not (archive_path / target_name).is_dir():
                    continue

                query = None
                figure = None
                print(
                    "Starting {} (GCVS {})".format(
                        target_name,
                        gcvs_star.name,
                    )
                )
                try:
                    query = Query(
                        float(candidate[1]),
                        float(candidate[2]),
                        catalog=catalog,
                        archive_path=archive_path,
                        target_name=target_name,
                    )
                    observations = query.rawLightCurve()
                    observation_count = len(observations)
                    if observation_count < min_observations:
                        summary["below_threshold"] += 1
                        continue
                    summary["above_threshold"] += 1

                    references = query.selectReferenceStars(
                        min_observations=1,
                        n_references=1 if method == "single_reference" else 5,
                    )
                    if references:
                        query.applyReferenceStars(references)
                        selected_method = method or (
                            "single_reference"
                            if len(references) == 1
                            else "ensemble_mean"
                        )
                    else:
                        selected_method = None

                    filename = "{:05d}_{}_gcvs.png".format(
                        summary["above_threshold"],
                        _safe_name(target_name),
                    )
                    if selected_method is None or (
                        selected_method == "least_squares" and len(references) < 2
                    ):
                        figure = _plotGcvsRawLightCurve(
                            query,
                            gcvs_star,
                            temp_dir,
                            filename,
                            gcvs_catalog,
                            n_periods=n_periods,
                        )
                    else:
                        try:
                            figure = plotQueryLayout(
                                query,
                                period_days=gcvs_star.period_days,
                                method=selected_method,
                                output_dir=temp_dir,
                                output_filename=filename,
                                target_title="{} ({})".format(
                                    target_name,
                                    gcvs_star.name,
                                ),
                                include_station_map=include_station_map,
                                gcvs_catalog=gcvs_catalog,
                                n_periods=n_periods,
                            )
                        except RuntimeError as error:
                            print(
                                "{}: differential plot unavailable ({}); "
                                "using raw light curve".format(target_name, error)
                            )
                            figure = _plotGcvsRawLightCurve(
                                query,
                                gcvs_star,
                                temp_dir,
                                filename,
                                gcvs_catalog,
                                n_periods=n_periods,
                            )

                    constellation_number = getattr(
                        gcvs_star,
                        "constellation_number",
                        None,
                    )
                    constellation_name = _GCVS_CONSTELLATIONS.get(
                        constellation_number,
                        "Unknown",
                    )
                    page_records.append(
                        (
                            constellation_number,
                            constellation_name,
                            gcvs_star.name,
                            Path(temp_dir) / filename,
                        )
                    )
                    summary["plotted"] += 1
                    print(
                        "Plotted {} ({} observations, GCVS {})".format(
                            target_name,
                            observation_count,
                            gcvs_star.name,
                        )
                    )
                except (OSError, RuntimeError, TypeError, ValueError) as error:
                    summary["failed"] += 1
                    print("Skipped {}: {}".format(target_name, error))
                finally:
                    if figure is not None:
                        plt.close(figure)
                    if query is not None and hasattr(query, "close"):
                        query.close()

            if (start + len(batch)) % 5000 < len(batch):
                print(
                    "Checked {} of {} GCVS entries".format(
                        start + len(batch),
                        len(positioned_stars),
                    )
                )

        if page_records:
            page_records.sort(
                key=lambda record: (
                    record[0] if record[0] in _GCVS_CONSTELLATIONS else 999,
                    record[2].casefold(),
                )
            )
            sections = []
            with PdfPages(str(pdf_path)) as pdf_writer:
                for page_index, (_, constellation_name, star_name, image_path) in enumerate(
                    page_records
                ):
                    _save_flattened_pdf_page(pdf_writer, image_path)
                    if not sections or sections[-1][0] != constellation_name:
                        sections.append((constellation_name, []))
                    sections[-1][1].append((star_name, page_index))
                _add_pdf_bookmarks(pdf_writer, sections)

    print(
        "GCVS archive report: {matched} catalogue matches; "
        "{above_threshold} at/above {threshold} observations; "
        "{plotted} plotted; {no_period} skipped without usable periods; "
        "{not_found} unmatched; "
        "{below_threshold} below threshold; {failed} failed; "
        "{duplicate_matches} duplicate catalogue matches".format(
            threshold=min_observations,
            **summary,
        )
    )
    return [pdf_path] if page_records else []


__all__ = [
    "plotAllStars",
    "plotAstrometryRaDec",
    "plotAstrometryXiEta",
    "plotDifferentialEnsemble",
    "plotPhaseFoldedStar",
    "plotQueryLayout",
    "plotGCVSStarsFromArchive",
    "plotQueriesFromCsv",
    "plotStationLocations",
    "saveBinnedPlots",
    "simpleMagnitudeScatterPlot",
]

def main(argv=None):
    """Run the command-line interface for single or CSV photometry queries.

    Arguments:
        argv: [list or None] Optional command-line argument strings. When
            omitted, arguments are read from the process command line.

    Return:
        [list or None] In CSV mode, paths to generated plots. In single-query
        mode, returns ``None`` after optionally saving and displaying the plot.

    Raises:
        SystemExit: If command-line arguments are invalid; argparse also exits
            after printing help when requested.
        ValueError: If the configuration or query cannot be constructed.
    """
    arg_parser = argparse.ArgumentParser(
        description="Query GMN photometry and optionally create the multi-panel plot."
    )
    arg_parser.add_argument(
        "-c",
        "--config",
        nargs=1,
        metavar="CONFIG_PATH",
        type=str,
        help="Path to a config file; defaults to .config in the current directory.",
    )
    arg_parser.add_argument(
        "--ra",
        type=float,
        metavar="DEGREES",
        help="Target right ascension in degrees (single-query mode).",
    )
    arg_parser.add_argument(
        "--dec",
        type=float,
        metavar="DEGREES",
        help="Target declination in degrees (single-query mode).",
    )
    arg_parser.add_argument(
        "--n-references",
        type=int,
        metavar="COUNT",
        help="Number of reference stars to select (single-query mode).",
    )
    arg_parser.add_argument(
        "--method",
        choices=Query._DIFFERENTIAL_METHODS,
        default=None,
        help="Differential strategy; defaults to ensemble_mean for single queries.",
    )
    arg_parser.add_argument(
        "--period-days",
        type=float,
        metavar="DAYS",
        help="If provided, save the phase-folded multi-panel plot.",
    )
    arg_parser.add_argument(
        "--n-periods",
        type=int,
        default=1,
        metavar="COUNT",
        help="Fold over COUNT distinct periods (default: 1, existing display).",
    )
    arg_parser.add_argument(
        "--output-dir",
        default=DEFAULT_PLOT_DIR,
        metavar="PATH",
        help="Directory for single-query plots (default: {}).".format(DEFAULT_PLOT_DIR),
    )
    arg_parser.add_argument(
        "--radius-deg",
        type=float,
        default=10.0,
        metavar="DEGREES",
        help="Catalogue search radius for reference stars (default: 10).",
    )
    arg_parser.add_argument(
        "--n-brightest",
        type=int,
        default=100,
        metavar="COUNT",
        help="Number of catalogue candidates to inspect (default: 100).",
    )
    arg_parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot interactively after saving it.",
    )
    arg_parser.add_argument(
        "--csv",
        metavar="CSV_PATH",
        help="Batch mode: read target RA/Dec and period; references are optional.",
    )
    arg_parser.add_argument(
        "--pdf-output",
        metavar="PDF_PATH",
        help="CSV mode: write all generated plots to this multipage PDF.",
    )
    arg_parser.add_argument(
        "--gcvs-pdf-output",
        metavar="PDF_PATH",
        help="Create a flattened PDF of GCVS stars with enough archived observations.",
    )
    arg_parser.add_argument(
        "--gcvs-min-observations",
        type=int,
        default=1000,
        metavar="COUNT",
        help="Minimum observations for each GCVS PDF page (default: 1000).",
    )
    arg_parser.add_argument(
        "--gcvs-match-radius-deg",
        type=float,
        default=0.1,
        metavar="DEGREES",
        help="Maximum GCVS/catalogue match separation in GCVS PDF mode (default: 0.1).",
    )
    arg_parser.add_argument(
        "--archive-path",
        default=LIGHT_CURVE_TEMPLATE_PATH,
        metavar="PATH",
        help="Per-star photometry archive root (default: {}).".format(
            LIGHT_CURVE_TEMPLATE_PATH
        ),
    )
    arg_parser.add_argument(
        "--include-station-map",
        action="store_true",
        help="Include a map of contributing stations in generated plots.",
    )
    arg_parser.add_argument(
        "--remote-host",
        metavar="HOST",
        help="CSV mode: QueryServer host; enables remote archive queries.",
    )
    arg_parser.add_argument(
        "--remote-port",
        type=int,
        metavar="PORT",
        help="CSV mode: QueryServer SSH port (required with --remote-host).",
    )
    arg_parser.add_argument(
        "--remote-username",
        metavar="USER",
        help="CSV mode: SSH username for public-key authentication.",
    )
    arg_parser.add_argument(
        "--remote-key",
        metavar="PATH",
        help="CSV mode: client SSH private key.",
    )
    arg_parser.add_argument(
        "--remote-known-hosts",
        metavar="PATH",
        help="CSV mode: trusted known_hosts file (system host keys are also used).",
    )

    args = arg_parser.parse_args(argv)
    if args.radius_deg <= 0:
        arg_parser.error("--radius-deg must be greater than zero")
    if args.n_brightest <= 0:
        arg_parser.error("--n-brightest must be greater than zero")
    if args.period_days is not None and args.period_days <= 0:
        arg_parser.error("--period-days must be greater than zero")
    if args.n_periods < 1:
        arg_parser.error("--n-periods must be a positive integer")
    if args.gcvs_min_observations < 1:
        arg_parser.error("--gcvs-min-observations must be positive")
    if not 0.0 < args.gcvs_match_radius_deg <= 180.0:
        arg_parser.error("--gcvs-match-radius-deg must be greater than 0 and at most 180")

    config_path = args.config[0] if args.config else os.path.join(os.getcwd(), ".config")
    config = cr.parse(config_path)
    catalog = Catalog(config)

    if args.gcvs_pdf_output:
        if args.csv or args.pdf_output:
            arg_parser.error("--gcvs-pdf-output cannot be combined with --csv or --pdf-output")
        if any(value is not None for value in (args.ra, args.dec, args.n_references)):
            arg_parser.error("--gcvs-pdf-output cannot be combined with single-query options")
        if any(
            value is not None
            for value in (
                args.remote_host,
                args.remote_port,
                args.remote_username,
                args.remote_key,
                args.remote_known_hosts,
            )
        ):
            arg_parser.error("Remote connection options cannot be used in GCVS PDF mode")
        output_paths = plotGCVSStarsFromArchive(
            catalog,
            args.gcvs_pdf_output,
            archive_path=args.archive_path,
            min_observations=args.gcvs_min_observations,
            match_radius_deg=args.gcvs_match_radius_deg,
            method=args.method,
            include_station_map=args.include_station_map,
            n_periods=args.n_periods,
        )
        if output_paths:
            print("Created flattened GCVS PDF at {}".format(output_paths[0]))
        else:
            print("No GCVS stars met the archived-observation threshold.")
        return output_paths

    if args.csv:
        if not args.pdf_output:
            arg_parser.error("CSV mode requires --pdf-output PDF_PATH")
        remote_values = (
            args.remote_host,
            args.remote_port,
            args.remote_username,
            args.remote_key,
            args.remote_known_hosts,
        )
        remote_required_values = remote_values[:4]
        if any(value is not None for value in remote_values) and not all(
            value is not None for value in remote_required_values
        ):
            arg_parser.error(
                "Remote CSV queries require --remote-host, --remote-port, "
                "--remote-username and --remote-key"
            )
        output_paths = plotQueriesFromCsv(
            args.csv,
            catalog,
            output_dir=args.output_dir,
            method=args.method,
            show=args.show,
            pdf_path=args.pdf_output,
            include_station_map=args.include_station_map,
            host=args.remote_host,
            port=args.remote_port,
            username=args.remote_username,
            key_filename=args.remote_key,
            known_hosts=args.remote_known_hosts,
            n_periods=args.n_periods,
        )
        print(
            "Created combined PDF at {}".format(
                Path(os.path.expanduser(args.pdf_output)),
            )
        )
        return output_paths
    if args.pdf_output:
        arg_parser.error("--pdf-output can only be used with --csv")
    if any(
        value is not None
        for value in (
            args.remote_host,
            args.remote_port,
            args.remote_username,
            args.remote_key,
            args.remote_known_hosts,
        )
    ):
        arg_parser.error("Remote connection options can only be used with --csv")

    if args.ra is None or args.dec is None or args.n_references is None:
        arg_parser.error(
            "Single-query mode requires --ra, --dec and --n-references; "
            "use --csv for batch mode."
        )
    if args.n_references <= 0:
        arg_parser.error("--n-references must be greater than zero")
    selected_method = args.method or "ensemble_mean"
    if selected_method == "single_reference" and args.n_references != 1:
        arg_parser.error("--method single_reference requires --n-references 1")

    query = Query(args.ra, args.dec, catalog=catalog)
    references = query.selectReferenceStars(
        radius_deg=args.radius_deg,
        n_brightest=args.n_brightest,
        n_references=args.n_references,
    )
    jd, differential = query.differentialLightCurve(method=selected_method)[:2]
    if not len(jd):
        arg_parser.error(
            "No differential observations found for the selected references and method."
        )

    print("Target: {} (RA={:.6f}, Dec={:.6f})".format(
        query.target_name,
        query.target_ra,
        query.target_dec,
    ))
    print("Reference stars ({}): {}".format(
        len(references),
        ", ".join(references) if references else "none",
    ))
    print("Method: {}; differential observations: {}".format(selected_method, len(jd)))

    if args.period_days is not None:
        figure = plotQueryLayout(
            query,
            period_days=args.period_days,
            method=selected_method,
            output_dir=args.output_dir,
            include_station_map=args.include_station_map,
            n_periods=args.n_periods,
        )
        if args.show:
            plt.show()
        else:
            plt.close(figure)
        print("Plot saved to {}".format(
            Path(os.path.expanduser(args.output_dir))
            / "{}_query_layout.png".format(_safe_name(query.target_name))
        ))


if __name__ == "__main__":
    main()

"""Sky index and station-resolved light-curve bins for the web application."""

import csv
import math
import os
import time

from pathlib import Path

import numpy as np

from RMS.Formats.StarCatalogQueries import loadConstellationBoundaries
from Utils.StarPipeline.GCVS import GCVS
from Utils.StarPipeline.Query import Query


_SHARE = Path(__file__).resolve().parents[2] / "share"
FOLDED_PERIODS = 3


def constellationLines(lines_path=None, boundaries_path=None):
    """ Load constellation figure and boundary segments in degrees.

    Keyword arguments:
        lines_path: [str or Path or None] Figure catalogue path, or the shared default.
        boundaries_path: [str or Path or None] Boundary catalogue path, or the shared default.

    Return:
        [dict] Figure and boundary segments under ``lines`` and ``boundaries``.
    """
    lines_path = lines_path or _SHARE / "constellation_lines.csv"
    boundaries_path = boundaries_path or _SHARE / "constellation_boundaries_J2000.dat"
    with open(lines_path, encoding="utf-8", newline="") as file:
        lines = [[float(value) for value in row] for row in csv.reader(file) if row]
    if any(len(line) != 4 or not all(math.isfinite(value) for value in line) for line in lines):
        raise ValueError("Invalid constellation line catalogue")
    boundaries = loadConstellationBoundaries(None, path=str(boundaries_path))
    segments = []
    for data in boundaries.values():
        points = list(zip(data["ra_deg"], data["dec_deg"]))
        segments.extend([list(a + b) for a, b in zip(points, points[1:])])
    if not all(math.isfinite(value) for segment in segments for value in segment):
        raise ValueError("Invalid constellation boundary catalogue")
    return {"lines": lines, "boundaries": segments}


def _vectors(ra, dec):
    """ Convert arrays of sky coordinates in degrees to unit vectors.

    Arguments:
        ra: [array] Right ascensions in degrees.
        dec: [array] Declinations in degrees.

    Return:
        [ndarray] Unit vectors, one row per coordinate.
    """
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack((np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)))


def _catalogName(name):
    """ Decode and strip a catalogue star name.

    Arguments:
        name: [str or bytes] Catalogue name.

    Return:
        [str] Normalized name.
    """
    if isinstance(name, (bytes, np.bytes_)):
        return name.decode("utf-8", errors="replace").strip()
    return str(name).strip()


def skyStars(catalog, archive_path, variable_stars, gcvs=None):
    """ Match archive directory names to catalogue positions and known periods.

    Arguments:
        catalog: [Catalog] Star catalogue and spatial index.
        archive_path: [str or Path] Root of the per-star observation archive.
        variable_stars: [list] Variable-star metadata from the CSV catalogue.

    Keyword arguments:
        gcvs: [GCVS or None] Variable-star catalogue, loaded by default.

    Return:
        [list] Archived catalogue stars with coordinates, magnitude and period metadata.
    """
    with os.scandir(Path(archive_path).expanduser()) as entries:
        names = {entry.name for entry in entries if not entry.name.startswith(".") and entry.is_dir()}

    stars = {}
    for index, name in enumerate(catalog.names):
        name = _catalogName(name)
        if name not in names or name in stars:
            continue
        row = catalog.cat[index]
        ra, dec, mag = (float(row[catalog.ra_col]), float(row[catalog.dec_col]),
                        float(row[catalog.mag_col]))
        if not all(math.isfinite(value) for value in (ra, dec, mag)):
            continue
        stars[name] = {"name": name, "ra": ra, "dec": dec, "mag": mag,
                       "period_days": None, "period_source": None}

    # Match each variable to the nearest catalogue star, not merely the nearest
    # archived star, so an unrelated nearby archived star is not assigned its period.
    gcvs = gcvs if gcvs is not None else GCVS()
    sources = [
        ("GCVS", [(star.ra_deg, star.dec_deg, star.period_days, star.name)
                  for star in gcvs.stars]),
        ("VariableStars.csv", [(star["ra"], star["dec"], star["period_days"], star["name"])
                               for star in variable_stars]),
    ]
    max_distance = 2 * math.sin(math.radians(0.1) / 2)
    for source, entries in sources:
        valid = [(ra, dec, period, name) for ra, dec, period, name in entries
                 if period is not None and math.isfinite(float(period)) and period > 0]
        best = {}
        for start in range(0, len(valid), 10000):
            batch = valid[start:start + 10000]
            distances, indices = catalog.tree.query(
                _vectors(np.array([item[0] for item in batch]),
                         np.array([item[1] for item in batch])),
                distance_upper_bound=max_distance,
            )
            for entry, distance, index in zip(batch, distances, indices):
                if not math.isfinite(float(distance)):
                    continue
                name = _catalogName(catalog.names[index])
                if name in stars and (name not in best or distance < best[name][0]):
                    best[name] = (float(distance), entry)
        for name, (_, entry) in best.items():
            stars[name]["period_days"] = float(entry[2])
            stars[name]["period_source"] = "{}: {}".format(source, entry[3])
    return sorted(stars.values(), key=lambda star: star["name"])


def _statistics(values):
    """ Calculate the mean, standard error and count of observations.

    Arguments:
        values: [array] Observation values.

    Return:
        [dict] Mean, count and standard error; the latter is None for one value.
    """
    count = len(values)
    return {
        "mean": float(np.mean(values)),
        "error": float(np.std(values, ddof=1) / math.sqrt(count)) if count > 1 else None,
        "count": count,
    }


def _referenceCandidates(query, archived_names):
    """ Find eligible archived comparison candidates, nearest first.

    Arguments:
        query: [Query] Target query and catalogue.
        archived_names: [collection] Names present in the archive.

    Return:
        [list] Catalogue candidate tuples within the radius and magnitude limits.
    """
    candidates = query.catalog.queryRaDec(
        query.target_ra, query.target_dec, radius_deg=10.0,
        n_brightest=len(query.catalog.names),
    )[0]
    return sorted(
        (star for star in candidates
         if star[0] != query.target_name and star[0] in archived_names
         and abs(float(star[3]) - query.target_mag) <= 1.0),
        key=lambda star: star[4],
    )


def _selectReferences(query, archived_names, candidates=None):
    """ Select up to five nearby references with at least one coincident frame.

    Arguments:
        query: [Query] Target query.
        archived_names: [collection] Names present in the archive.

    Keyword arguments:
        candidates: [list or None] Precomputed candidates in selection order.

    Return:
        [tuple] Selected names, target observations, checked names and selected
        reference observation arrays.
    """
    started = time.perf_counter()
    target = query._getObservations(query.target_name)
    elapsed = time.perf_counter() - started
    #print(f"{time.time()} Loaded {len(target)} target observations for {query.target_name} in {elapsed:.3f} seconds")
    if not len(target):
        raise ValueError("No target observations are available")
    started = time.perf_counter()
    target_frames = set(zip(target["jd"], target["station"]))
    elapsed = time.perf_counter() - started
    #print(f"{time.time()} Built {len(target_frames)} target frame keys for {query.target_name} in {elapsed:.3f} seconds")
    stations = set(target["station"])

    #print(f"{time.time()} Starting _referenceCandidates for {len(archived_names)} archived names")
    if candidates is None:
        candidates = _referenceCandidates(query, archived_names)
    references = []
    reference_observations = {}
    checked = []
    #print(f"{time.time()} Starting to iterate over {len(candidates)} candidates in {len(target_frames)} target frames for {query.target_name}")
    for candidate in candidates:
        checked.append(candidate[0])
        #print(f"{time.time()} Checking candidate {candidate[0]} for {query.target_name}")
        started = time.perf_counter()
        observations = query._getObservations(candidate[0], stations)
        elapsed = time.perf_counter() - started
        #print(f"{time.time()} Loaded {len(observations)} observations for candidate {candidate[0]} of {query.target_name} in {elapsed:.3f} seconds")
        started = time.perf_counter()
        matched = any((observation["jd"], observation["station"]) in target_frames for observation in observations)
        elapsed = time.perf_counter() - started
        #print(f"{time.time()} Checked coincident frames for candidate {candidate[0]} of {query.target_name} in {elapsed:.3f} seconds; match={matched}")
        if matched:
            references.append(candidate[0])
            reference_observations[candidate[0]] = observations
            if len(references) == 5:
                break
    #print(f"{time.time()} Applying reference stars for {query.target_name} with {len(references)} references and {len(checked)} checked candidates")
    query.applyReferenceStars(references)
    return references, target, checked, reference_observations


def _lastFrameRows(observations, station):
    """ Find the last observation for each finite JD at a station.

    Arguments:
        observations: [ndarray] Structured observation array in archive order.
        station: [str] Station identifier.

    Return:
        [ndarray] Indices of the last row for each JD, sorted by JD.
    """
    rows = np.flatnonzero((observations["station"] == station) & np.isfinite(observations["jd"]))
    order = np.argsort(observations["jd"][rows], kind="stable")
    rows = rows[order]
    dates = observations["jd"][rows]
    return rows[np.r_[dates[1:] != dates[:-1], True]] if len(rows) else rows


def _differentialArrays(target, reference_observations):
    """ Match target and reference arrays by station and JD.

    Arguments:
        target: [ndarray] Target observations in archive order.
        reference_observations: [list] Reference arrays in selection order.

    Return:
        [tuple] Arrays of Julian dates, differential magnitudes and stations.
    """
    date_parts, magnitude_parts, station_parts = [], [], []
    for station in np.unique(target["station"]):
        target_rows = _lastFrameRows(target, station)
        if not len(target_rows):
            continue
        dates = target["jd"][target_rows]
        sums = np.zeros(len(dates), dtype=np.float64)
        counts = np.zeros(len(dates), dtype=np.int32)
        for observations in reference_observations:
            rows = _lastFrameRows(observations, station)
            if not len(rows):
                continue
            ref_dates = observations["jd"][rows]
            positions = np.searchsorted(dates, ref_dates)
            valid = positions < len(dates)
            positions, rows = positions[valid], rows[valid]
            matches = dates[positions] == observations["jd"][rows]
            positions, rows = positions[matches], rows[matches]
            residuals = observations["obs_mag"][rows] - observations["cat_mag"][rows]
            sums[positions] += residuals.astype(np.float64)
            counts[positions] += 1
        residuals = target["obs_mag"][target_rows] - target["cat_mag"][target_rows]
        valid = counts > 0
        magnitudes = residuals[valid].astype(np.float64) - sums[valid] / counts[valid]
        finite = np.isfinite(magnitudes)
        date_parts.append(dates[valid][finite])
        magnitude_parts.append(magnitudes[finite])
        station_parts.append(np.full(np.count_nonzero(finite), station, dtype=target["station"].dtype))
    if not date_parts:
        return np.empty(0), np.empty(0), np.empty(0, dtype=target["station"].dtype)
    return np.concatenate(date_parts), np.concatenate(magnitude_parts), np.concatenate(station_parts)


def stationLightCurves(query, references, stations, bins=1000):
    """ Compute unfolded, station-resolved differential light curves.

    Arguments:
        query: [Query] Target query and observation archive.
        references: [list] Previously selected comparison star names.
        stations: [list] Station identifiers to include.

    Keyword arguments:
        bins: [int] Number of equal-width bins across the combined date range.

    Return:
        [list] Per-station lists of binned Julian dates, means and standard errors.
    """
    selected = set(stations)
    target = query._getObservations(query.target_name, selected)
    references_data = [query._getObservations(name, selected) for name in references]
    dates, magnitudes, station_ids = _differentialArrays(target, references_data)
    if not len(dates):
        raise ValueError("No differential observations with matching references for selected stations")
    start, end = float(np.min(dates)), float(np.max(dates))
    span = end - start
    result = []
    for station in stations:
        mask = station_ids == station
        x, values = dates[mask], magnitudes[mask]
        if not len(x):
            result.append({"station": station, "bins": []})
            continue
        indices = (np.minimum(((x - start) / span * bins).astype(int), bins - 1)
                   if span else np.zeros(len(x), dtype=int))
        order = np.argsort(indices, kind="stable")
        x, values, indices = x[order], values[order], indices[order]
        edges = np.r_[0, np.flatnonzero(np.diff(indices)) + 1, len(indices)]
        result.append({"station": station, "bins": [
            {"x": float(np.mean(x[left:right])), **_statistics(values[left:right])}
            for left, right in zip(edges[:-1], edges[1:])
        ]})
    return result


def binnedLightCurve(query, period_days, bins=1000, archived_names=None, candidates=None):
    """ Calculate station-resolved bins over three distinct folded periods.

    Arguments:
        query: [Query] Target query and observation archive.
        period_days: [float or None] Folding period in days, or None for a time plot.

    Keyword arguments:
        bins: [int] Number of bins per period, or across the unfolded time range.
        archived_names: [collection or None] Archived names for coincident reference selection.
        candidates: [list or None] Precomputed reference candidates in selection order.

    Return:
        [dict] Binned differential means, errors, station contributions and plot metadata.
    """
    if archived_names is not None:
        #print(f"{time.time()} Selecting reference stars for {query.target_name}")
        references, target_observations, checked, selected = _selectReferences(query, archived_names, candidates)
        #print(f"{time.time()} Finished selecting reference stars for {query.target_name}")
    else:
        #print(f"{time.time()} Selecting reference stars for {query.target_name}")
        references = query.selectReferenceStars(min_observations=1, n_references=5)
        target_observations = query._getObservations(query.target_name) if references else None
        stations = set(target_observations["station"]) if references else set()
        selected = {name: query._getObservations(name, stations) for name in references}
    if not references:
        raise ValueError("No reference stars with archived observations were found")
    started = time.perf_counter()
    #print(f"Starting array-based frame matching for {query.target_name} with {len(references)} references")
    jds, magnitudes, stations = _differentialArrays(
        target_observations, [selected[name] for name in references])
    elapsed = time.perf_counter() - started
    #print(f"{time.time()} Matched {len(jds)} differential observations for {query.target_name} in {elapsed:.3f} seconds")
    #print(f"{time.time()} Found {len(references)} reference stars for {query.target_name}")
    if not len(jds):
        raise ValueError("No finite differential observations with matching references were found")

    #print(f"{time.time()} Found {len(jds)} differential observations for {query.target_name}")
    jds = np.asarray(jds)
    magnitudes = np.asarray(magnitudes)
    stations = np.asarray(stations)
    epoch = float(np.min(jds))
    if period_days is not None:
        if not math.isfinite(period_days) or period_days <= 0:
            raise ValueError("Period must be positive and finite")
        x_min, x_max = -FOLDED_PERIODS / 2.0, FOLDED_PERIODS / 2.0
        x = ((jds - epoch) / period_days - x_min) % FOLDED_PERIODS + x_min
        total_bins = bins * FOLDED_PERIODS
        indices = np.minimum(((x - x_min) * bins).astype(int), total_bins - 1)
    else:
        total_bins = bins
        x = jds
        target_jds = target_observations["jd"]
        target_jds = target_jds[np.isfinite(target_jds)]
        if not len(target_jds):
            raise ValueError("No finite target observation dates are available")
        epoch = float(np.min(target_jds))
        x_min, x_max = epoch, float(np.max(target_jds))
        span = x_max - x_min
        indices = (np.clip(((jds - epoch) / span * bins).astype(int), 0, bins - 1)
                   if span else np.zeros(len(jds), dtype=int))

    order = np.argsort(indices, kind="stable")
    indices, x, magnitudes, stations = (array[order] for array in (indices, x, magnitudes, stations))
    starts = np.r_[0, np.flatnonzero(np.diff(indices)) + 1, len(indices)]
    result = []
    for start, end in zip(starts[:-1], starts[1:]):
        bin_magnitudes = magnitudes[start:end]
        bin_stations = stations[start:end]
        stats = _statistics(bin_magnitudes)
        stats["index"] = int(indices[start])
        stats["x"] = float(np.mean(x[start:end]))
        stats["stations"] = [
            {"station": str(station), **_statistics(bin_magnitudes[bin_stations == station])}
            for station in np.unique(bin_stations)
        ]
        result.append(stats)
    curve = {"target": query.target_name, "period_days": period_days, "epoch_jd": epoch,
             "references": list(references), "bins": result, "bin_count": total_bins,
             "x_min": x_min, "x_max": x_max}
    if archived_names is not None:
        curve["reference_candidates_checked"] = checked
    return curve

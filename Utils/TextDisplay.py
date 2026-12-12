""" Console display of which cameras will next observe objects.

    The Lambert (0-1) column is the normalized Lambertian-sphere phase function at closest approach. It accounts
    for the Sun-object-observer angle, but not object size, albedo, or range.
"""

from __future__ import print_function, division, absolute_import

import os
import sys
import time
import json
import datetime
import argparse
import urllib.error
import urllib.request

import numpy as np
from skyfield.api import EarthSatellite, Loader, load, wgs84
from skyfield.searchlib import find_maxima, find_minima

import RMS.ConfigReader as cr
from RMS.Misc import getRmsRootDir

# Default length of the prediction window (h) and its time step (s)
DEFAULT_HOURS = 36.0
TIME_STEP_S = 5.0

# The Sun must be at least this far below the horizon at the station (deg), as when RMS starts the capture
MAX_SUN_ALT = -5.5

# The object must be at least this high above the horizon (deg)
MIN_ALT = 10

# Compute and display predictions one hour at a time.
CHUNK_HOURS = 1.0

HTTP_TIMEOUT_S = 60


def readURLFile(data_dir, file_name):
    """ Read and validate a URL from a file in the configured data directory.

    Arguments:
        data_dir: [str] Configured RMS data directory.
        file_name: [str] Name of the file containing the URL.

    Return:
        [str] URL with surrounding whitespace removed.
    """

    path = os.path.join(os.path.expanduser(data_dir), file_name)

    try:
        with open(path, "r", encoding="utf-8") as url_file:
            url = url_file.read().strip()
    except FileNotFoundError:
        sys.exit("Required URL file is missing: {:s}".format(path))

    if not url:
        raise ValueError("URL file is empty: {:s}".format(path))

    return url


def downloadJSON(url, timeout=HTTP_TIMEOUT_S):
    """ Download and parse a JSON file.

    Arguments:
        url: [str] Address of the file.

    Keyword arguments:
        timeout: [float] Timeout of the request (s).

    Return:
        Parsed JSON.
    """

    request = urllib.request.Request(url, headers={"User-Agent": "RMS-TextDisplay"})

    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def downloadStationCoordinates(url, timeout=HTTP_TIMEOUT_S):
    """ Download the public station coordinates file (keyed by station code, then by the time of the entry). """

    return downloadJSON(url, timeout=timeout)


def downloadReentries(url, timeout=HTTP_TIMEOUT_S):
    """ Download the list of objects of interest and load their TLEs.

    Return:
        [list] Tuples (name, EarthSatellite).
    """

    ts = load.timescale()
    objects = []

    for obj in downloadJSON(url, timeout=timeout).get("objects", []):

        tle = obj["tle"]

        try:
            objects.append((obj.get("name") or str(obj.get("norad")),
                EarthSatellite(tle["line1"], tle["line2"], tle.get("line0"), ts)))

        except (KeyError, ValueError) as e:
            print("Object {} skipped: {}".format(obj.get("norad"), repr(e)), file=sys.stderr)

    return objects


def expandStations(items, known):
    """ Expand station arguments: single codes, and ranges 'AU002A-AU002F' (the last four characters count in base 36,
        0-9 then A-Z, with the same country prefix at both ends). Codes in a range which are not in the coordinates
        file (gaps in the numbering) are skipped silently.

    Arguments:
        items: [list] Station codes and ranges.
        known: [iterable] Station codes in the coordinates file.

    Return:
        [list] Upper case station codes without duplicates, in the order given.
    """

    digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    known = set(known)
    stations = []

    for item in items:

        # Several items may be given in one argument, separated by commas
        for part in item.upper().replace(",", " ").split():

            if "-" not in part:
                codes = [part]

            else:
                first, _, last = part.partition("-")

                if (len(first) != 6) or (len(last) != 6) or (first[:2] != last[:2]):
                    sys.exit("Bad station range '{:s}', use e.g. AU002A-AU002F".format(part))

                try:
                    n_first, n_last = int(first[2:], 36), int(last[2:], 36)
                except ValueError:
                    sys.exit("Bad station range '{:s}', use e.g. AU002A-AU002F".format(part))

                if n_last < n_first:
                    sys.exit("Bad station range '{:s}': the end is before the start".format(part))

                codes = []
                for n in range(n_first, n_last + 1):
                    suffix = ""
                    for _ in range(4):
                        n, r = divmod(n, 36)
                        suffix = digits[r] + suffix
                    codes.append(first[:2] + suffix)

                codes = [c for c in codes if c in known]

            stations += [c for c in codes if c not in stations]

    return stations


def buildStationDict(station_coordinates, stations):
    """ Build the approximate location, pointing and field of view of the given stations, from the latest entry of
        each in the coordinates file.

    Arguments:
        station_coordinates: [dict] Content of the public station coordinates file.
        stations: [list] Station codes.

    Return:
        [dict] Keyed by station code: lat, lon (deg), alt, az (deg, pointing), fov_h, fov_v (deg, horizontal and
            vertical field of view). Stations which are unknown or have no pointing are left out.
    """

    station_dict = {}

    for station in stations:

        station = station.upper()
        entries = station_coordinates.get(station)

        if not entries:
            print("Station {:s} not found in the coordinates file".format(station), file=sys.stderr)
            continue

        # Entries are keyed by ISO times, so the latest one is the largest key
        entry = entries[max(entries)]

        try:
            pointing = entry["pointing"]
            station_dict[station] = {
                "lat": entry["lat"],
                "lon": entry["lon"],
                "alt": pointing["alt_center"],
                "az": pointing["azim_center"],
                "fov_h": pointing["fov_w"],
                "fov_v": pointing["fov_h"],
                }

        except (KeyError, TypeError):
            print("Station {:s} has no usable pointing".format(station), file=sys.stderr)

    return station_dict


def darkSampleIndices(times, sun_altitude):
    """ Find sample indices where the Sun is below the station's darkness threshold.

    Arguments:
        times: [Time] Ordered, equally spaced Skyfield times.
        sun_altitude: [callable] Solar altitude in degrees for Skyfield times.

    Return:
        [ndarray] Indices of dark samples.
    """

    count = len(times)
    if not count:
        return np.array([], dtype=int)

    if count == 1:
        return np.flatnonzero(np.asarray(sun_altitude(times)) < MAX_SUN_ALT)

    # Split the sampled altitude curve at its extrema so even short polar twilight intervals are retained.
    sun_altitude.step_days = 0.2
    minima, _ = find_minima(times[0], times[-1], sun_altitude, epsilon=0.1/86400)
    maxima, _ = find_maxima(times[0], times[-1], sun_altitude, epsilon=0.1/86400)
    extrema = np.concatenate((minima.tt, maxima.tt))
    indices = np.searchsorted(times.tt, extrema)
    knots = np.unique(np.clip(np.concatenate(([0, count - 1], indices - 1, indices)), 0, count - 1))
    states = np.asarray(sun_altitude(times[knots])) < MAX_SUN_ALT
    dark = np.zeros(count, dtype=bool)

    for i in range(len(knots) - 1):
        first, last = int(knots[i]), int(knots[i + 1])
        first_dark, last_dark = states[i], states[i + 1]

        if first_dark == last_dark:
            dark[first:last + 1] = first_dark
            continue

        left, right = first, last
        while right - left > 1:
            mid = (left + right)//2
            if (sun_altitude(times[mid]) < MAX_SUN_ALT) == first_dark:
                left = mid
            else:
                right = mid

        dark[first:right] = first_dark
        dark[right:last + 1] = last_dark

    return np.flatnonzero(dark)


def lambertianBrightness(satellite_to_sun, satellite_to_observer):
    """ Normalized reflected brightness of a Lambertian sphere at the given phase geometry.

    Both vectors point from the object, in the same Cartesian coordinate frame. The result is one at full
    phase and zero at new phase; it does not include object size, albedo, or distance falloff.
    """

    sun = np.asarray(satellite_to_sun, dtype=float)
    observer = np.asarray(satellite_to_observer, dtype=float)
    if sun.shape != (3,) or observer.shape != (3,):
        raise ValueError("Phase geometry requires two three-dimensional vectors")
    sun_norm = np.linalg.norm(sun)
    observer_norm = np.linalg.norm(observer)
    if not np.isfinite(sun_norm) or not np.isfinite(observer_norm) or sun_norm == 0 or observer_norm == 0:
        raise ValueError("Phase geometry vectors must be finite and nonzero")
    cos_phase = np.clip(np.dot(sun/sun_norm, observer/observer_norm), -1.0, 1.0)
    phase = np.arccos(cos_phase)
    return float(np.clip((np.sin(phase) + (np.pi - phase)*cos_phase)/np.pi, 0.0, 1.0))


def predictPasses(station_dict, objects, start, hours=DEFAULT_HOURS, step_s=TIME_STEP_S, skip=None,
        include_incomplete=False, timescale=None, ephemeris=None, sample_count=None):
    """ Find the next pass of every object through the field of view of every camera.

    Only the parts of a pass are used where the Sun is below MAX_SUN_ALT at the station, the object is sunlit and
    it is at least MIN_ALT above the horizon.
    The field of view is taken as a rectangle in azimuth (scaled by cos(alt)) and altitude around the pointing, the
    rotation of the camera is ignored.

    Arguments:
        station_dict: [dict] Output of buildStationDict.
        objects: [list] Tuples (name, EarthSatellite).
        start: [datetime] Naive UTC start of the prediction window.

    Keyword arguments:
        hours: [float] Length of the window (h).
        step_s: [float] Time step (s).
        skip: [set] Station and object pairs already found.
        include_incomplete: [bool] Mark passes reaching the final sample as potentially incomplete.
        timescale: [Timescale] Optional Skyfield timescale to reuse.
        ephemeris: Optional Skyfield ephemeris to reuse.
        sample_count: [int] Exact number of samples, overriding hours when provided.

    Return:
        [list] Dictionaries with station, object, aos, los (naive UTC datetimes) and closest (time of the smallest
            range to the station within the pass), range_km, and lambertian_brightness at closest approach,
            sorted by AOS.
    """

    ts = timescale if timescale is not None else load.timescale()

    # The ephemeris is needed for the Sun and the Earth's shadow
    eph = ephemeris if ephemeris is not None else Loader(os.path.join(getRmsRootDir(), ".skyfield_cache"))(
        "de421.bsp")

    n_steps = sample_count if sample_count is not None else int(hours*3600/step_s) + 1
    datetimes = [start + datetime.timedelta(seconds=i*step_s) for i in range(n_steps)]
    times = ts.from_datetimes([d.replace(tzinfo=datetime.timezone.utc) for d in datetimes])

    dark_stations = []
    for station, info in station_dict.items():

        observer = wgs84.latlon(info["lat"], info["lon"])

        def sunAltitude(t):
            """ Return the apparent solar altitude at this station. """

            return (eph["earth"] + observer).at(t).observe(eph["sun"]).apparent().altaz()[0].degrees

        dark_indices = darkSampleIndices(times, sunAltitude)

        # No night at the station in the window
        if not len(dark_indices):
            continue

        dark_stations.append((station, info, observer, dark_indices))

    if not dark_stations:
        return []

    # Skyfield does not preserve its rotation caches when slicing a Time array. Compute them once for the
    #   union of dark samples, then reuse them for each station instead of recomputing them for overlapping nights.
    all_dark_indices = np.unique(np.concatenate([entry[3] for entry in dark_stations]))
    all_dark_times = times[all_dark_indices]
    all_dark_gast = all_dark_times.gast
    all_dark_matrix = all_dark_times.M
    passes = []

    for station, info, observer, dark_indices in dark_stations:

        positions = np.searchsorted(all_dark_indices, dark_indices)
        dark_times = all_dark_times[positions]
        dark_times.gast = all_dark_gast[positions]
        dark_times.M = all_dark_matrix[:, :, positions]

        for name, sat in objects:

            if skip and (station, name) in skip:
                continue

            topocentric = (sat - observer).at(dark_times)
            alt, az, dist = topocentric.altaz()
            alt_deg, az_deg = alt.degrees, az.degrees

            d_az = (az_deg - info["az"] + 180)%360 - 180
            inside = (alt_deg >= MIN_ALT) & (np.abs(d_az)*np.cos(np.radians(alt_deg)) <= info["fov_h"]/2) \
                & (np.abs(alt_deg - info["alt"]) <= info["fov_v"]/2)

            if not np.any(inside):
                continue

            # Only compute the Earth's shadow for samples inside the field of view.
            candidates = np.flatnonzero(inside)
            inside[candidates] = sat.at(dark_times[candidates]).is_sunlit(eph)

            if not np.any(inside):
                continue

            # The first contiguous run of samples inside the field of view
            first = int(np.argmax(inside))
            last = first
            while (last + 1 < len(dark_indices)) and inside[last + 1] \
                    and (dark_indices[last + 1] == dark_indices[last] + 1):
                last += 1

            closest = first + int(np.argmin(dist.km[first:last + 1]))

            closest_time = dark_times[closest]
            satellite_position = sat.at(closest_time).position.km
            sun_position = (eph["sun"] - eph["earth"]).at(closest_time).position.km
            brightness = lambertianBrightness(
                sun_position - satellite_position, -topocentric.position.km[:, closest])
            result = {"station": station, "object": name, "aos": datetimes[dark_indices[first]],
                "los": datetimes[dark_indices[last]], "closest": datetimes[dark_indices[closest]],
                "range_km": float(dist.km[closest]), "lambertian_brightness": brightness}
            if include_incomplete:
                result["_incomplete"] = dark_indices[last] == n_steps - 1
            passes.append(result)

    return sorted(passes, key=lambda p: p["aos"])


def predictIncrementally(station_dict, objects, start, hours, step_s=TIME_STEP_S):
    """ Yield the progressively computed first passes and prediction horizon.

    Passes that reach a chunk boundary remain incomplete until the next chunk confirms their end.

    Arguments:
        station_dict: [dict] Station locations and fields of view.
        objects: [list] Object names and satellites.
        start: [datetime] Naive UTC prediction start.
        hours: [float] Prediction window length.

    Keyword arguments:
        step_s: [float] Time step in seconds.

    Return:
        Generator of (passes, computed_to), with an _incomplete flag on each pass.
    """

    ts = load.timescale()
    eph = Loader(os.path.join(getRmsRootDir(), ".skyfield_cache"))("de421.bsp")
    final_index = int(hours*3600/step_s)
    chunk_steps = max(1, int(CHUNK_HOURS*3600/step_s))
    cache = {}
    first_index = 0

    while first_index <= final_index:
        last_index = min(first_index + chunk_steps - 1, final_index)
        chunk_start = start + datetime.timedelta(seconds=first_index*step_s)
        chunk_end = start + datetime.timedelta(seconds=last_index*step_s)
        completed = {key for key, value in cache.items() if not value["_incomplete"]}
        new_passes = predictPasses(station_dict, objects, chunk_start,
            hours=(last_index - first_index)*step_s/3600, step_s=step_s, skip=completed,
            include_incomplete=True, timescale=ts, ephemeris=eph, sample_count=last_index - first_index + 1)
        found = {(p["station"], p["object"]): p for p in new_passes}

        for key, previous in cache.items():
            if not previous["_incomplete"]:
                continue
            current = found.pop(key, None)
            if current is None or current["aos"] != chunk_start:
                previous["_incomplete"] = False
                continue
            previous["los"] = current["los"]
            if current["range_km"] < previous["range_km"]:
                previous["range_km"] = current["range_km"]
                previous["closest"] = current["closest"]
                previous["lambertian_brightness"] = current["lambertian_brightness"]
            previous["_incomplete"] = current["_incomplete"]

        cache.update(found)
        if last_index == final_index:
            for value in cache.values():
                value["_incomplete"] = False

        yield sorted((value.copy() for value in cache.values()), key=lambda p: p["aos"]), chunk_end
        first_index = last_index + 1


def formatCountdown(delta):
    """ Format a time difference as HH:MM:SS (hours not limited to 24, negative differences as 00:00:00). """

    total = max(0, int(delta.total_seconds()))

    return "{:02d}:{:02d}:{:02d}".format(total//3600, (total%3600)//60, total%60)


def utcNow():
    """ Current time as a naive UTC datetime. """

    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


def printPasses(passes, now, header=True):
    """ Print the passes as a table, with the countdown to AOS from now (naive UTC). Passes which have ended are
        left out. Lambert (0-1) is the phase-only brightness at closest approach. Use colours for terminal
        output and leave redirected output plain. """

    passes = [p for p in passes if p["los"] >= now]
    colour = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    yellow = "\033[33m" if colour else ""
    green = "\033[32m" if colour else ""
    reset = "\033[0m" if colour else ""

    fmt = "{:<10} {:<22} {:<20} {:<20} {:<20} {:>10} {:>12} {:>10}"
    if header:
        print(yellow + fmt.format("StationID", "Object", "AOS", "LOS", "Closest Approach", "Range (km)",
            "Lambert (0-1)", "AOS in") + reset)

    for p in passes:
        print(green + fmt.format(p["station"], p["object"][:22], *[p[k].strftime("%Y-%m-%d %H:%M:%S")
            for k in ("aos", "los", "closest")], "{:.0f}".format(p["range_km"]),
            "{:.3f}".format(p["lambertian_brightness"]), formatCountdown(p["aos"] - now)) + reset)


def drawDisplay(passes, computed_to, end, cycle_min, next_cycle_in):
    """ Draw the current prediction cache and its progress. """

    os.system("cls" if os.name == "nt" else "clear")
    if computed_to < end:
        status = "computing, passes known to {:s} UTC".format(computed_to.strftime("%Y-%m-%d %H:%M:%S"))
        if any(p.get("_incomplete", False) for p in passes):
            status += " (passes at the horizon may extend)"
    else:
        status = "passes known to {:s} UTC, next update in {:s}".format(
            computed_to.strftime("%Y-%m-%d %H:%M:%S"),
            formatCountdown(datetime.timedelta(seconds=next_cycle_in)))
    print("{:s}, cycle {:g} min (Ctrl+C to quit)\n".format(status, cycle_min))
    printPasses(passes, utcNow())
    sys.stdout.flush()


def refreshDisplay(station_dict, objects, start, hours, end, cycle_min, next_cycle):
    """ Replace the displayed predictions only after the new window is complete. """

    result = None
    for passes, computed_to in predictIncrementally(station_dict, objects, start, hours):
        result = passes, computed_to

    if result is None or result[1] < end:
        raise RuntimeError("Prediction window did not finish")
    passes, computed_to = result
    drawDisplay(passes, computed_to, end, cycle_min, next_cycle - time.monotonic())
    return passes, computed_to


if __name__ == "__main__":

    arg_parser = argparse.ArgumentParser(description=""" Show which cameras will next observe objects.
        """)

    arg_parser.add_argument('-s', '--stations', nargs='+', metavar='STATION', type=str, required=True,
        help="""Station codes and ranges, e.g. AU0004 AU002A-AU002F AU000U-AU000Z. In a range the last four
        characters count in base 36 (0-9, A-Z); codes in the range which do not exist are skipped.""")

    arg_parser.add_argument('--hours', metavar='HOURS', type=float, default=DEFAULT_HOURS,
        help="Length of the prediction window from now. {:.0f} by default.".format(DEFAULT_HOURS))

    arg_parser.add_argument('-r', '--refresh', metavar='MINUTES', type=float, default=None,
        help="""Keep running and refresh the display with this cycle time. Each cycle starts this long after the
        start of the previous one, whatever the processing time (if a cycle takes longer, the next one starts
        right after it). The previous table remains visible while new predictions are computed.
        Not given: show the passes once and exit.""")

    arg_parser.add_argument('-c', '--config', nargs=1, metavar='CONFIG_PATH', type=str,
        help="Path to a config file which will be used instead of the default one.")

    cml_args = arg_parser.parse_args()

    if (cml_args.refresh is not None) and (cml_args.refresh <= 0):
        arg_parser.error("--refresh must be greater than 0")

    if cml_args.hours < 0:
        arg_parser.error("--hours must not be negative")

    config = cr.loadConfigFromDirectory(cml_args.config, "notused")
    coordinates_url = readURLFile(config.data_dir, "coordinates_url.txt")
    reentries_url = readURLFile(config.data_dir, "reentries_url.txt")

    try:
        coordinates = downloadStationCoordinates(coordinates_url)

    except (urllib.error.URLError, OSError, ValueError) as e:
        sys.exit("Could not download the station coordinates: {:s}".format(repr(e)))

    stations = buildStationDict(coordinates, expandStations(cml_args.stations, coordinates))

    objects = None
    next_cycle = time.monotonic()

    try:

        while True:

            start = utcNow()

            # The objects are downloaded every cycle, the last ones are kept if a download fails
            try:
                objects = downloadReentries(reentries_url)

            except (urllib.error.URLError, OSError, ValueError) as e:
                if objects is None:
                    sys.exit("Could not download the objects: {:s}".format(repr(e)))

                print("Could not download the objects, using the previous ones: {:s}".format(repr(e)),
                    file=sys.stderr)

            # Cycles start at fixed intervals; after an overrun the next one starts at once, without catching up
            if cml_args.refresh is not None:
                next_cycle += cml_args.refresh*60

            end = start + datetime.timedelta(seconds=int(cml_args.hours*3600/TIME_STEP_S)*TIME_STEP_S)
            if cml_args.refresh is None:
                emitted = set()
                printPasses([], utcNow())
                sys.stdout.flush()
                for passes, computed_to in predictIncrementally(stations, objects, start, cml_args.hours):
                    # Preserve AOS order if an earlier pass still crosses the chunk boundary.
                    pending = [p["aos"] for p in passes if p["_incomplete"]]
                    earliest_pending = min(pending) if pending else None
                    ready = [p for p in passes if not p["_incomplete"]
                        and (p["station"], p["object"]) not in emitted
                        and (earliest_pending is None or p["aos"] < earliest_pending)]
                    printPasses(ready, utcNow(), header=False)
                    emitted.update((p["station"], p["object"]) for p in ready)
                    sys.stdout.flush()
                break

            passes, computed_to = refreshDisplay(stations, objects, start, cml_args.hours, end,
                cml_args.refresh, next_cycle)
            if next_cycle < time.monotonic():
                next_cycle = time.monotonic()

            # Redraw the countdowns every second until it is time to compute the passes again
            tick = time.monotonic()
            while True:

                tick += 1.0
                if tick >= next_cycle:
                    break

                time.sleep(max(0, tick - time.monotonic()))
                drawDisplay(passes, computed_to, end, cml_args.refresh, next_cycle - time.monotonic())

            time.sleep(max(0, next_cycle - time.monotonic()))

    except KeyboardInterrupt:
        pass

""" Console display of which cameras will next observe objects. First stage: build a dictionary of the approximate
    location, pointing and field of view of the requested stations from the public GMN station coordinates file.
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

import RMS.ConfigReader as cr
from RMS.Misc import getRmsRootDir

# Default length of the prediction window (h) and its time step (s)
DEFAULT_HOURS = 36.0
TIME_STEP_S = 1.0

# The Sun must be at least this far below the horizon at the station (deg), as when RMS starts the capture
MAX_SUN_ALT = -5.5

# The object must be at least this high above the horizon (deg)
MIN_ALT = 10.0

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

    with open(path, "r", encoding="utf-8") as url_file:
        url = url_file.read().strip()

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


def predictPasses(station_dict, objects, start, hours=DEFAULT_HOURS, step_s=TIME_STEP_S):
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

    Return:
        [list] Dictionaries with station, object, aos, los (naive UTC datetimes) and closest (time of the smallest
            range to the station within the pass), range_km, sorted by AOS.
    """

    ts = load.timescale()

    # The ephemeris is needed for the Sun and the Earth's shadow
    eph = Loader(os.path.join(getRmsRootDir(), ".skyfield_cache"))("de421.bsp")

    n_steps = int(hours*3600/step_s) + 1
    datetimes = [start + datetime.timedelta(seconds=i*step_s) for i in range(n_steps)]
    times = ts.from_datetimes([d.replace(tzinfo=datetime.timezone.utc) for d in datetimes])

    passes = []

    for station, info in station_dict.items():

        observer = wgs84.latlon(info["lat"], info["lon"])

        sun_alt = (eph["earth"] + observer).at(times).observe(eph["sun"]).apparent().altaz()[0].degrees
        dark = sun_alt < MAX_SUN_ALT

        # No night at the station in the window
        if not np.any(dark):
            continue

        for name, sat in objects:

            alt, az, dist = (sat - observer).at(times).altaz()
            alt_deg, az_deg = alt.degrees, az.degrees

            d_az = (az_deg - info["az"] + 180)%360 - 180
            inside = (alt_deg >= MIN_ALT) & (np.abs(d_az)*np.cos(np.radians(alt_deg)) <= info["fov_h"]/2) \
                & (np.abs(alt_deg - info["alt"]) <= info["fov_v"]/2)

            inside &= dark

            if not np.any(inside):
                continue

            # The Earth's shadow is only worth computing for objects which pass the field of view in the dark
            inside &= sat.at(times).is_sunlit(eph)

            if not np.any(inside):
                continue

            # The first contiguous run of samples inside the field of view
            first = int(np.argmax(inside))
            last = first
            while (last + 1 < n_steps) and inside[last + 1]:
                last += 1

            closest = first + int(np.argmin(dist.km[first:last + 1]))

            passes.append({"station": station, "object": name, "aos": datetimes[first], "los": datetimes[last],
                "closest": datetimes[closest], "range_km": float(dist.km[closest])})

    return sorted(passes, key=lambda p: p["aos"])


def formatCountdown(delta):
    """ Format a time difference as HH:MM:SS (hours not limited to 24, negative differences as 00:00:00). """

    total = max(0, int(delta.total_seconds()))

    return "{:02d}:{:02d}:{:02d}".format(total//3600, (total%3600)//60, total%60)


def utcNow():
    """ Current time as a naive UTC datetime. """

    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


def printPasses(passes, now):
    """ Print the passes as a table, with the countdown to AOS from now (naive UTC). Passes which have ended are
        left out. """

    passes = [p for p in passes if p["los"] >= now]

    fmt = "{:<10} {:<22} {:<20} {:<20} {:<20} {:>10} {:>10}"
    print(fmt.format("StationID", "Object", "AOS", "LOS", "Closest Approach", "Range (km)", "AOS in"))

    for p in passes:
        print(fmt.format(p["station"], p["object"][:22], *[p[k].strftime("%Y-%m-%d %H:%M:%S")
            for k in ("aos", "los", "closest")], "{:.0f}".format(p["range_km"]),
            formatCountdown(p["aos"] - now)))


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
        right after it). Not given: show the passes once and exit.""")

    arg_parser.add_argument('-c', '--config', nargs=1, metavar='CONFIG_PATH', type=str,
        help="Path to a config file which will be used instead of the default one.")

    cml_args = arg_parser.parse_args()

    if (cml_args.refresh is not None) and (cml_args.refresh <= 0):
        arg_parser.error("--refresh must be greater than 0")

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

            passes = predictPasses(stations, objects, start, hours=cml_args.hours)
            computed = utcNow()

            if cml_args.refresh is None:
                printPasses(passes, computed)
                break

            # Cycles start at fixed intervals; after an overrun the next one starts at once, without catching up
            next_cycle += cml_args.refresh*60
            if next_cycle < time.monotonic():
                next_cycle = time.monotonic()

            # Redraw the countdowns every second until it is time to compute the passes again
            tick = time.monotonic()
            while True:

                os.system("cls" if os.name == "nt" else "clear")
                print("Passes computed {:s} UTC, cycle {:g} min, next in {:s} (Ctrl+C to quit)\n".format(
                    computed.strftime("%Y-%m-%d %H:%M:%S"), cml_args.refresh,
                    formatCountdown(datetime.timedelta(seconds=next_cycle - time.monotonic()))))
                printPasses(passes, utcNow())

                tick += 1.0
                if tick >= next_cycle:
                    break

                time.sleep(max(0, tick - time.monotonic()))

            time.sleep(max(0, next_cycle - time.monotonic()))

    except KeyboardInterrupt:
        pass

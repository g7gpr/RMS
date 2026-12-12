"""Display anonymous frame-request windows for selected stations.

Put a camera URL template containing <country> and <station> in
config.data_dir/requests_url.txt. The .json suffix is added if omitted.
Times are displayed in UTC. Refresh mode retains the previous table until
the next set of downloads is ready. The initial table grows as windows are
downloaded, and terminal countdowns continue during downloads. Requests are
made sequentially with a 10-second pause between them, including across
refresh cycles.
"""

import argparse
import datetime
import json
import math
import os
import queue
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import RMS.ConfigReader as cr


DEFAULT_HOURS = 36.0
HTTP_TIMEOUT_S = 60
REQUEST_INTERVAL_S = 10.0
STATION_PATTERN = re.compile(r"[A-Z]{2}[0-9A-Z]{4}\Z")


def expandStations(items):
    """Expand station codes and inclusive base-36 ranges without a station catalogue."""
    digits = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    stations = []
    seen = set()
    for item in items:
        for part in item.upper().replace(",", " ").split():
            endpoints = part.split("-")
            if len(endpoints) not in (1, 2) or any(
                not STATION_PATTERN.fullmatch(code) or code[2:] == "0000" for code in endpoints
            ):
                raise ValueError("Invalid station or range: {}".format(part))
            if len(endpoints) == 1:
                codes = endpoints
            else:
                first, last = endpoints
                if first[:2] != last[:2] or int(first[2:], 36) > int(last[2:], 36):
                    raise ValueError("Invalid station range: {}".format(part))
                codes = []
                for number in range(int(first[2:], 36), int(last[2:], 36) + 1):
                    suffix = ""
                    for _ in range(4):
                        number, remainder = divmod(number, 36)
                        suffix = digits[remainder] + suffix
                    codes.append(first[:2] + suffix)
            for code in codes:
                if code not in seen:
                    seen.add(code)
                    stations.append(code)
    if not stations:
        raise ValueError("At least one station is required")
    return stations


def readRequestURL(data_dir):
    """Read the required request URL template."""
    path = Path(data_dir).expanduser() / "requests_url.txt"
    try:
        template = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError as error:
        raise ValueError("Required URL file is missing: {}".format(path)) from error
    if not template or "<country>" not in template or "<station>" not in template:
        raise ValueError("{} must contain <country> and <station> placeholders".format(path))
    parsed = urlsplit(template)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("{} must contain an HTTP or HTTPS URL".format(path))
    return template


def requestURL(template, station):
    """Substitute station identifiers and ensure the camera URL ends in .json."""
    url = template.replace("<country>", station[:2]).replace("<station>", station)
    parts = urlsplit(url)
    path = parts.path if parts.path.endswith(".json") else parts.path + ".json"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def parseUtc(value):
    """Parse an explicitly UTC ISO 8601 timestamp as a naive UTC datetime."""
    if not isinstance(value, str):
        raise ValueError("Window timestamp must be a UTC string")
    try:
        parsed = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("Invalid window timestamp: {!r}".format(value)) from error
    if parsed.utcoffset() != datetime.timedelta(0):
        raise ValueError("Window timestamp must specify UTC: {!r}".format(value))
    return parsed.replace(tzinfo=None)


def downloadSchedule(template, station, timeout=HTTP_TIMEOUT_S):
    """Download and validate one station's anonymous windows."""
    url = requestURL(template, station)
    request = urllib.request.Request(url, headers={"User-Agent": "RMS-FrameRequestDisplay"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        schedule = json.loads(response.read().decode("utf-8"))
    if not isinstance(schedule, dict) or schedule.get("schema_version") != 3:
        raise ValueError("Unsupported schedule format for {}".format(station))
    if schedule.get("camera") != station or schedule.get("country") != station[:2]:
        raise ValueError("Schedule station does not match {}".format(station))
    windows = schedule.get("windows")
    if not isinstance(windows, list):
        raise ValueError("Invalid windows for {}".format(station))
    parsed = []
    for window in windows:
        if not isinstance(window, dict) or "start_utc" not in window or "end_utc" not in window:
            raise ValueError("Invalid window for {}".format(station))
        start, end = parseUtc(window["start_utc"]), parseUtc(window["end_utc"])
        if end <= start:
            raise ValueError("Window end must be after start for {}".format(station))
        parsed.append({"station": station, "aos": start, "los": end})
    return parsed


class RequestPacer:
    """Space requests apart, including when a refresh starts immediately."""

    def __init__(self):
        self.last_finished = None

    def wait(self):
        if self.last_finished is not None:
            remaining = REQUEST_INTERVAL_S - (time.monotonic() - self.last_finished)
            if remaining > 0:
                time.sleep(remaining)

    def finished(self):
        self.last_finished = time.monotonic()


def downloadSchedules(template, stations, previous=None, pacer=None, on_windows=None, stop_event=None):
    """Fetch stations sequentially, retaining old windows for failed stations.

    Returns the per-station windows and a mapping of failures. A failed station
    without a previous successful download is absent from the returned data.
    If supplied, on_windows is called with the accumulated results and failures
    after each successful download that contains at least one window.
    stop_event prevents further requests after cancellation.
    """
    results = dict(previous or {})
    failures = {}
    if pacer is None:
        pacer = RequestPacer()
    for station in stations:
        if stop_event is not None and stop_event.is_set():
            break
        pacer.wait()
        if stop_event is not None and stop_event.is_set():
            break
        try:
            results[station] = downloadSchedule(template, station)
        except (urllib.error.URLError, OSError, ValueError, UnicodeError) as error:
            failures[station] = str(error)
        finally:
            pacer.finished()
        if station not in failures and results[station] and on_windows is not None:
            on_windows(results, failures)
    return results, failures


def utcNow():
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)


def formatCountdown(delta):
    seconds = max(0, int(delta.total_seconds()))
    return "{:02d}:{:02d}:{:02d}".format(seconds//3600, seconds%3600//60, seconds%60)


def printWindows(schedules, failures, now, hours):
    """Print active and upcoming windows, sorted by start time."""
    end = now + datetime.timedelta(hours=hours)
    windows = sorted(
        (window for rows in schedules.values() for window in rows
         if window["los"] >= now and window["aos"] <= end),
        key=lambda window: (window["aos"], window["station"], window["los"]),
    )
    colour = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    yellow, green, reset = ("\033[33m", "\033[32m", "\033[0m") if colour else ("", "", "")
    fmt = "{:<10} {:<20} {:<20} {:>10} {:<6}"
    print(yellow + fmt.format("StationID", "AOS (UTC)", "LOS (UTC)", "AOS in  ", "Status") + reset)
    for window in windows:
        print(green + fmt.format(
            window["station"], window["aos"].strftime("%Y-%m-%d %H:%M:%S"),
            window["los"].strftime("%Y-%m-%d %H:%M:%S"),
            formatCountdown(window["aos"] - now),
            "stale" if window["station"] in failures else "",
        ) + reset)
    if failures:
        print("\nFailed stations (stale rows use the last successful download):")
        for station, error in sorted(failures.items()):
            print("{}: {}".format(station, error))


def drawDisplay(schedules, failures, hours, cycle_min, next_cycle, initial=False):
    if sys.stdout.isatty():
        os.system("cls" if os.name == "nt" else "clear")
    if initial:
        print("Downloading frame requests...\n")
    elif cycle_min is not None:
        print("Next update in {}, cycle {:g} min (Ctrl+C to quit)\n".format(
            formatCountdown(datetime.timedelta(seconds=next_cycle - time.monotonic())), cycle_min))
    printWindows(schedules, failures, utcNow(), hours)
    sys.stdout.flush()


def downloadWithCountdown(template, stations, pacer, hours, cycle_min, next_cycle,
        previous, previous_failures, initial):
    """Keep countdowns running while station requests are in progress."""
    updates = queue.Queue()
    stop_event = threading.Event()

    def showWindows(schedules, failures):
        updates.put(("windows", (schedules.copy(), failures.copy())))

    def download():
        try:
            result = downloadSchedules(template, stations, previous=previous, pacer=pacer,
                on_windows=showWindows if initial else None, stop_event=stop_event)
        except Exception as error:
            updates.put(("error", error))
        else:
            updates.put(("done", result))

    worker = threading.Thread(target=download, daemon=True)
    worker.start()
    schedules, failures = previous, previous_failures
    terminal = sys.stdout.isatty()
    try:
        if terminal:
            drawDisplay(schedules, failures, hours, cycle_min, next_cycle, initial=True)
        while True:
            try:
                kind, value = updates.get(timeout=1)
            except queue.Empty:
                if terminal:
                    drawDisplay(schedules, failures, hours, cycle_min, next_cycle, initial=True)
                continue
            if kind == "error":
                raise value
            if kind == "done":
                return value
            schedules, failures = value
            drawDisplay(schedules, failures, hours, cycle_min, next_cycle, initial=True)
    finally:
        stop_event.set()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--stations", nargs="+", required=True, metavar="STATION",
        help="Station codes and inclusive base-36 ranges, e.g. AU0001 AU001A-AU001F.")
    parser.add_argument("--hours", type=float, default=DEFAULT_HOURS,
        help="Show active and upcoming windows within this many hours (default: 36).")
    parser.add_argument("-r", "--refresh", type=float, default=None, metavar="MINUTES",
        help="Refresh periodically, leaving the previous table visible during downloads.")
    parser.add_argument("-c", "--config", nargs=1, metavar="CONFIG_PATH",
        help="Path to the RMS config file.")
    args = parser.parse_args(argv)
    if not math.isfinite(args.hours) or args.hours < 0:
        parser.error("--hours must be finite and non-negative")
    if args.refresh is not None and (not math.isfinite(args.refresh) or args.refresh <= 0):
        parser.error("--refresh must be finite and positive")
    try:
        stations = expandStations(args.stations)
        config = cr.loadConfigFromDirectory(args.config, "notused")
        template = readRequestURL(config.data_dir)
    except ValueError as error:
        parser.error(str(error))

    schedules = {}
    failures = {}
    pacer = RequestPacer()
    next_cycle = time.monotonic()
    initial = True
    try:
        while True:
            if args.refresh is not None:
                next_cycle += args.refresh*60
            schedules, failures = downloadWithCountdown(
                template, stations, pacer, args.hours, args.refresh, next_cycle,
                schedules, failures, initial)
            initial = False
            if args.refresh is None:
                drawDisplay(schedules, failures, args.hours, None, next_cycle)
                return 1 if failures else 0
            if next_cycle < time.monotonic():
                next_cycle = time.monotonic()
            drawDisplay(schedules, failures, args.hours, args.refresh, next_cycle)
            tick = time.monotonic()
            while True:
                tick += 1
                if tick >= next_cycle:
                    break
                time.sleep(max(0, tick - time.monotonic()))
                drawDisplay(schedules, failures, args.hours, args.refresh, next_cycle)
            time.sleep(max(0, next_cycle - time.monotonic()))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())

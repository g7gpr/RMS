"""Find saved frames containing satellite transits and queue them for upload."""

from __future__ import print_function, division, absolute_import

import datetime
import json
import os
import re
import shutil
import tempfile
import time
import multiprocessing
import email.utils
import urllib.error
import urllib.request

import numpy as np

from RMS.Astrometry.ApplyAstrometry import xyToRaDecPP
from RMS.Astrometry.Conversions import datetime2JD
from RMS.Formats.Platepar import Platepar
from RMS.Logger import getLogger, getLoggingQueue, initChildProcess
from RMS.Misc import AtomicFlag, exitIfParentGone, setParentDeathSignal, startParentWatch
from RMS.Routines.SatellitePositions import (
    SKYFIELD_AVAILABLE,
    SatellitePredictor,
    loadRobustTLEs,
)

log = getLogger("rmslogger")

UTC = datetime.timezone.utc
UNIX_EPOCH_JD = 2440587.5
SCAN_WINDOW_SECONDS = 10 * 60
SCAN_INTERVAL_SECONDS = 10
URL_CHECK_INTERVAL_SECONDS = 5 * 60
STATE_MAX_AGE_SECONDS = 2 * 24 * 60 * 60
RAW_FRAME_BLOCK_SIZE = 10
TRANSIT_SCHEDULE_HOURS = 24
TRANSIT_SCHEDULE_STEP_SECONDS = 10
TRANSIT_SCHEDULE_MAX_GAP_SECONDS = 10 * 60
TRANSIT_EXIT_RECHECK_SECONDS = 10


def _readReentryTLEs(json_path):
    """Load Skyfield satellites and NORAD IDs from the re-entry JSON."""

    with open(json_path, "r") as f:
        document = json.load(f)

    records = []
    for item in document.get("objects", []):
        tle = item.get("tle")
        if not isinstance(tle, dict):
            continue

        line0 = str(tle.get("line0", "")).strip()
        line1 = str(tle.get("line1", "")).strip()
        line2 = str(tle.get("line2", "")).strip()
        if not (line0 and line1.startswith("1 ") and line2.startswith("2 ")
                and len(line1) >= 60 and len(line2) >= 60):
            continue

        name = str(line0 or item.get("name") or item.get("norad") or "Unknown satellite")
        records.append((name.replace("\n", " ").strip(), item.get("norad"), line1, line2))

    with tempfile.NamedTemporaryFile(mode="w", suffix=".tle", delete=False) as tle_file:
        tle_path = tle_file.name
        for name, _, line1, line2 in records:
            tle_file.write("{}\n{}\n{}\n".format(name, line1, line2))

    try:
        satellites = loadRobustTLEs(tle_path)
    finally:
        os.remove(tle_path)

    norad_by_name = {name: norad for name, norad, _, _ in records}
    return satellites, norad_by_name


def _frameDirectory(frame_root, dt):
    year_day = dt.strftime("%Y%m%d-%j")
    return os.path.join(frame_root, dt.strftime("%Y"), year_day,
                        "{}_{:02d}".format(year_day, dt.hour))


def _lambertianPhaseFunction(phase_angle_degrees):
    """Return relative Lambertian brightness for a phase angle in degrees."""

    phase_angle = np.radians(phase_angle_degrees)
    return (np.sin(phase_angle) + (np.pi - phase_angle) * np.cos(phase_angle)) / np.pi


def _logUpcomingTransits(platepar, satellites, norad_by_name, now=None,
                         transits_out=None):
    """Log predicted nighttime FOV entries and exits for the next day."""

    start = now or datetime.datetime.now(UTC)
    if start.tzinfo is None:
        start = start.replace(tzinfo=UTC)
    start = start.astimezone(UTC)
    end = start + datetime.timedelta(hours=TRANSIT_SCHEDULE_HOURS)

    predictor = SatellitePredictor(
        platepar.lat, platepar.lon, platepar.elev, start, end)
    fov_polygon = _fovPolygon(platepar, datetime2JD(start))
    tracks = predictor.getSatelliteTracks(
        platepar, fov_polygon, satellites,
        time_step_seconds=TRANSIT_SCHEDULE_STEP_SECONDS)

    transit_count = 0
    transits = []
    max_gap_days = TRANSIT_SCHEDULE_STEP_SECONDS * 1.5 / 86400.0
    for track in tracks:
        times = np.asarray(track["time"], dtype=float)
        if len(times) < 2:
            continue

        norad = norad_by_name.get(track["name"], track.get("norad_id"))
        breaks = np.flatnonzero(np.diff(times) > max_gap_days) + 1
        phase_angles = track.get("phase_angle")
        if phase_angles is not None:
            phase_angles = np.asarray(phase_angles, dtype=float)
            if len(phase_angles) != len(times):
                phase_angles = None
        distances = track.get("distance_km")
        if distances is not None:
            distances = np.asarray(distances, dtype=float)
            if len(distances) != len(times):
                distances = None
        elevations = track.get("elevation_degrees")
        if elevations is not None:
            elevations = np.asarray(elevations, dtype=float)
            if len(elevations) != len(times):
                elevations = None

        transit_times = np.split(times, breaks)
        transit_phase_angles = (
            np.split(phase_angles, breaks) if phase_angles is not None
            else [None] * len(transit_times))
        transit_distances = (
            np.split(distances, breaks) if distances is not None
            else [None] * len(transit_times))
        transit_elevations = (
            np.split(elevations, breaks) if elevations is not None
            else [None] * len(transit_times))
        for transit, transit_angles, transit_ranges, transit_elevations in zip(
                transit_times, transit_phase_angles, transit_distances, transit_elevations):
            if len(transit) < 2:
                continue
            entry = datetime.datetime.fromtimestamp(
                round((float(transit[0]) - UNIX_EPOCH_JD) * 86400.0), UTC)
            exit_time = datetime.datetime.fromtimestamp(
                round((float(transit[-1]) - UNIX_EPOCH_JD) * 86400.0), UTC)
            max_brightness = None
            if transit_angles is not None:
                valid_angles = transit_angles[np.isfinite(transit_angles)]
                if len(valid_angles):
                    max_phase_angle = min(valid_angles)
                    max_brightness = _lambertianPhaseFunction(max_phase_angle)
                else:
                    max_phase_angle = None
            else:
                max_phase_angle = None
            valid_ranges = (
                transit_ranges[np.isfinite(transit_ranges)]
                if transit_ranges is not None else [])
            closest_approach_km = min(valid_ranges) if len(valid_ranges) else None
            valid_elevations = (
                transit_elevations[np.isfinite(transit_elevations)]
                if transit_elevations is not None else [])
            max_elevation_degrees = (
                max(valid_elevations) if len(valid_elevations) else None)

            transits.append({
                "norad": norad,
                "name": track["name"],
                "entry": entry,
                "exit": exit_time,
                "max_brightness": max_brightness,
                "max_phase_angle": max_phase_angle,
                "closest_approach_km": closest_approach_km,
                "max_elevation_degrees": max_elevation_degrees,
            })

            transit_count += 1

    transits.sort(key=lambda transit: transit["entry"])
    if transits_out is not None:
        transits_out.extend(transits)

    for transit in transits:
        log.info("NORAD ID %s %s", transit["norad"], transit["name"])
        log.info("\tAOS %s", transit["entry"].isoformat(timespec="seconds"))
        log.info("\tLOS %s", transit["exit"].isoformat(timespec="seconds"))

        if (transit["closest_approach_km"] is None
                or transit["max_elevation_degrees"] is None):
            log.info("Closest approach / maximum elevation: unavailable")
        else:
            log.info(
                "Closest approach: %.1f km; maximum elevation: %.1f deg",
                transit["closest_approach_km"], transit["max_elevation_degrees"])
        if transit["max_brightness"] is None:
            log.info("Max relative brightness (Lambertian, 1=full phase): unavailable")
        else:
            log.info(
                "Max relative brightness (Lambertian, 1=full phase): %.3f "
                "at phase angle %.1f deg",
                transit["max_brightness"], transit["max_phase_angle"])

    if transit_count == 0:
        log.info("No nighttime satellite FOV transits expected in the next %d hours",
                 TRANSIT_SCHEDULE_HOURS)

    return [transit["exit"] for transit in transits]


def _writeUpcomingTransitReport(data_dir, transits, now=None):
    """Atomically write a watch-friendly report of upcoming satellite passes."""

    now = now or datetime.datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    now = now.astimezone(UTC)
    end = now + datetime.timedelta(hours=TRANSIT_SCHEDULE_HOURS)
    upcoming = sorted(
        (transit for transit in transits
         if transit["exit"] > now and transit["entry"] <= end),
        key=lambda transit: transit["entry"])

    name_width = max(
        [4] + [min(32, len(str(transit["name"]))) for transit in upcoming])
    lines = [
        "Satellite visibility forecast (UTC), updated {}".format(
            now.strftime("%Y-%m-%d %H:%M:%S")),
        "Brightness is relative Lambertian phase (1.000 = full phase).",
        ("{:>8}  {:<{name_width}}  {:>8}  {:<19}  {:<19}  {:>10}  {:>11}  {:>10}"
         .format("NORAD ID", "NAME", "UNTIL AOS", "AOS", "LOS", "MAX EL (deg)",
                 "MIN DIST (km)", "BRIGHTNESS", name_width=name_width)),
    ]

    for transit in upcoming:
        remaining_until_aos = max(0, (transit["entry"] - now).total_seconds())
        seconds_until_aos = int(remaining_until_aos)
        if seconds_until_aos < remaining_until_aos:
            seconds_until_aos += 1
        hours, remainder = divmod(seconds_until_aos, 3600)
        minutes, seconds = divmod(remainder, 60)
        until_aos = "NOW" if seconds_until_aos == 0 else (
            "{:02d}:{:02d}:{:02d}".format(hours, minutes, seconds))
        max_elevation = transit["max_elevation_degrees"]
        min_distance = transit["closest_approach_km"]
        brightness = transit["max_brightness"]
        lines.append(
            "{:>8}  {:<{name_width}}  {:>8}  {:<19}  {:<19}  {:>10}  {:>11}  {:>10}"
            .format(
                str(transit["norad"]),
                str(transit["name"])[:name_width],
                until_aos,
                transit["entry"].astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S"),
                transit["exit"].astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S"),
                "{:.1f}".format(max_elevation) if max_elevation is not None else "N/A",
                "{:.1f}".format(min_distance) if min_distance is not None else "N/A",
                "{:.3f}".format(brightness) if brightness is not None else "N/A",
                name_width=name_width))

    if not upcoming:
        lines.append("No anticipated passes in the next 24 hours.")

    report_path = os.path.abspath(os.path.expanduser(
        os.path.join(data_dir, "url_tracking.txt")))
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    _writeFileAtomically(report_path, ("\n".join(lines) + "\n").encode("utf-8"),
                         ".url_tracking_")


def _nextTransitScheduleDelay(now, predicted_exits):
    """Return seconds until the next future forecast, capped at ten minutes."""

    next_delay = TRANSIT_SCHEDULE_MAX_GAP_SECONDS
    for exit_time in predicted_exits:
        seconds_until_recheck = (exit_time - now).total_seconds() + TRANSIT_EXIT_RECHECK_SECONDS
        next_delay = min(next_delay, max(TRANSIT_EXIT_RECHECK_SECONDS, seconds_until_recheck))
    return next_delay


def _findRecentFrames(config, now):
    """Return timestamped frame paths from the most recent saved-frame window."""

    frame_root = os.path.abspath(os.path.expanduser(
        os.path.join(config.data_dir, config.frame_dir)))
    station_id = re.escape(str(config.stationID).zfill(3))
    filename_re = re.compile(
        r"^{}_([0-9]{{8}})_([0-9]{{6}})_([0-9]{{3}})_[dn]\.(?:jpg|png)$".format(station_id),
        re.IGNORECASE)

    # RawFrameSaver writes blocks of frames, so scan the current and previous two hours.
    hour = now.replace(minute=0, second=0, microsecond=0)
    hour_dirs = [
        _frameDirectory(frame_root, hour - datetime.timedelta(hours=i))
        for i in range(3)
    ]

    candidates = []
    for directory in hour_dirs:
        try:
            filenames = os.listdir(directory)
        except FileNotFoundError:
            continue

        for filename in filenames:
            match = filename_re.fullmatch(filename)
            if match is None:
                continue
            timestamp = datetime.datetime.strptime(
                "".join(match.groups()), "%Y%m%d%H%M%S%f").replace(tzinfo=UTC)
            candidates.append((timestamp.timestamp(), os.path.join(directory, filename)))

    if not candidates:
        return []

    latest = max(timestamp for timestamp, _ in candidates)
    cutoff = latest - SCAN_WINDOW_SECONDS
    return sorted(
        ((timestamp, path) for timestamp, path in candidates if timestamp >= cutoff),
        key=lambda item: item[0])


def _fovPolygon(platepar, jd):
    width = platepar.X_res
    height = platepar.Y_res
    edges = [
        ((0, 0), (width, 0)),
        ((width, 0), (width, height)),
        ((width, height), (0, height)),
        ((0, height), (0, 0)),
    ]

    polygon = []
    for (x0, y0), (x1, y1) in edges:
        xs = np.linspace(x0, x1, 10, endpoint=False)
        ys = np.linspace(y0, y1, 10, endpoint=False)
        _, ras, decs, _ = xyToRaDecPP(
            [jd] * len(xs), xs, ys, [1] * len(xs), platepar,
            jd_time=True, extinction_correction=False)
        polygon.extend(zip(ras, decs))

    return polygon


def _loadState(path):
    try:
        with open(path, "r") as f:
            events = json.load(f)
        if not isinstance(events, list):
            raise ValueError("satellite capture state must be a list")
        cutoff = time.time() - STATE_MAX_AGE_SECONDS
        return [event for event in events if float(event.get("end", 0)) >= cutoff]
    except FileNotFoundError:
        return []


def _saveState(path, events):
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(prefix=".satellite_upload_", dir=directory)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(events, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def _writeFileAtomically(path, contents, prefix):
    directory = os.path.dirname(path)
    fd, temporary_path = tempfile.mkstemp(prefix=prefix, dir=directory)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(contents)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def _collectTransitFrames(data_dir, norad, image_paths):
    """Copy transit images into the satellite-specific capture directory."""

    satellite_dir = os.path.join(
        os.path.abspath(os.path.expanduser(data_dir)),
        "tle_captures", str(int(norad)).zfill(7))
    os.makedirs(satellite_dir, exist_ok=True)

    destinations = []
    for path in image_paths:
        destination = os.path.join(satellite_dir, os.path.basename(path))
        if not os.path.exists(destination):
            shutil.copy2(path, destination)
        destinations.append(destination)

    return satellite_dir, destinations


def _checkSatelliteVisibility(frame_items, track):
    """Look for a bright, moving signal near the predicted satellite positions."""

    import cv2

    track_times = (np.asarray(track["time"], dtype=float) - UNIX_EPOCH_JD) * 86400.0
    track_x = np.asarray(track["x"], dtype=float)
    track_y = np.asarray(track["y"], dtype=float)
    usable_track = np.isfinite(track_times) & np.isfinite(track_x) & np.isfinite(track_y)
    track_times = track_times[usable_track]
    track_x = track_x[usable_track]
    track_y = track_y[usable_track]
    if len(track_times) < 2:
        return False, 0, 0, 0.0

    order = np.argsort(track_times)
    track_times = track_times[order]
    track_x = track_x[order]
    track_y = track_y[order]
    observations = []

    for frame_time, frame_path in frame_items:
        if frame_time < track_times[0] - 1.0 or frame_time > track_times[-1] + 1.0:
            continue

        image = cv2.imread(frame_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise IOError("Could not read satellite transit frame: {}".format(frame_path))

        expected_x = float(np.interp(frame_time, track_times, track_x))
        expected_y = float(np.interp(frame_time, track_times, track_y))
        detail = image.astype(np.float32) - cv2.GaussianBlur(
            image, (0, 0), sigmaX=4.0).astype(np.float32)
        response = cv2.blur(detail, (3, 3))

        center_x = int(round(expected_x))
        center_y = int(round(expected_y))
        search_radius = 8
        x0 = max(0, center_x - search_radius)
        x1 = min(image.shape[1], center_x + search_radius + 1)
        y0 = max(0, center_y - search_radius)
        y1 = min(image.shape[0], center_y + search_radius + 1)
        if x0 >= x1 or y0 >= y1:
            continue

        local_response = response[y0:y1, x0:x1]
        peak_y, peak_x = np.unravel_index(np.argmax(local_response), local_response.shape)
        peak_x += x0
        peak_y += y0

        yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
        radius_squared = (xx - expected_x) ** 2 + (yy - expected_y) ** 2
        background = detail[(radius_squared >= 10 ** 2) & (radius_squared <= 18 ** 2)]
        if len(background) < 20:
            continue

        background_median = float(np.median(background))
        noise = max(1.4826 * float(np.median(np.abs(background - background_median))), 1.0)
        contrast = float(response[peak_y, peak_x]) - background_median
        snr = contrast / noise
        observations.append({
            "time": frame_time,
            "x": float(peak_x),
            "y": float(peak_y),
            "expected_x": expected_x,
            "expected_y": expected_y,
            "snr": snr,
            "contrast": contrast,
        })

    detections = [
        observation for observation in observations
        if observation["snr"] >= 5.0 and observation["contrast"] >= 8.0
    ]
    visible = False
    for index, first in enumerate(detections):
        for second in detections[index + 1:]:
            expected_motion = np.hypot(
                second["expected_x"] - first["expected_x"],
                second["expected_y"] - first["expected_y"])
            offset_difference = np.hypot(
                (second["x"] - second["expected_x"])
                - (first["x"] - first["expected_x"]),
                (second["y"] - second["expected_y"])
                - (first["y"] - first["expected_y"]))
            if expected_motion >= 2.0 and offset_difference <= 5.0:
                visible = True
                break
        if visible:
            break

    return (
        visible,
        len(detections),
        len(observations),
        max((observation["snr"] for observation in observations), default=0.0),
    )


class SatelliteFrameUploader(multiprocessing.Process):
    """Monitor completed satellite transits and collect their saved images locally."""

    def __init__(self, config):
        super(SatelliteFrameUploader, self).__init__()
        self.config = config
        self.exit = AtomicFlag()
        self.logging_queue = getLoggingQueue()
        self.parent_pid = os.getpid()

    def stop(self, timeout=30):
        self.exit.set()
        self.join(timeout)
        if self.is_alive():
            log.warning("SatelliteFrameUploader did not stop in %d seconds; terminating", timeout)
            self.terminate()
            self.join(5)

    def _resolveJsonPath(self):
        data_dir = os.path.abspath(os.path.expanduser(self.config.data_dir))
        tle_dir = os.path.expanduser(self.config.tle_dir)
        if os.path.isabs(tle_dir):
            raise ValueError("tle_dir must be a directory relative to data_dir")

        tle_root = os.path.abspath(os.path.join(data_dir, tle_dir))
        if os.path.commonpath((data_dir, tle_root)) != data_dir:
            raise ValueError("tle_dir must be inside data_dir")

        return os.path.join(tle_root, "reentries.json")

    def _refreshJsonFile(self, json_path):
        url_file = os.path.expanduser(self.config.satellite_json_url_file)
        if not os.path.isabs(url_file):
            url_file = os.path.join(
                os.path.abspath(os.path.expanduser(self.config.data_dir)), url_file)

        with open(url_file, "r") as f:
            urls = [line.strip() for line in f if line.strip()]
        if len(urls) != 1:
            raise ValueError("The reentries.json URL file must contain exactly one URL")

        last_modified_path = json_path + ".last-modified"
        try:
            with open(last_modified_path, "r") as f:
                last_modified = f.read().strip()
        except FileNotFoundError:
            last_modified = None

        headers = {}
        if last_modified:
            headers["If-Modified-Since"] = last_modified

        request = urllib.request.Request(urls[0], headers=headers)
        try:
            response = urllib.request.urlopen(request, timeout=30)
        except urllib.error.HTTPError as error:
            if error.code == 304 and os.path.isfile(json_path):
                error.close()
                return False
            if error.code != 304:
                raise
            error.close()
            response = urllib.request.urlopen(
                urllib.request.Request(urls[0]), timeout=30)

        with response:
            contents = response.read()
            server_timestamp = response.headers.get("Last-Modified")
            download_time = datetime.datetime.now(UTC)

        if (server_timestamp and server_timestamp == last_modified
                and os.path.isfile(json_path)):
            return False

        document = json.loads(contents.decode("utf-8"))
        if not isinstance(document, dict) or not isinstance(document.get("objects"), list):
            raise ValueError("Downloaded reentries.json must contain an objects list")
        timestamp = None
        if server_timestamp:
            timestamp = email.utils.parsedate_to_datetime(server_timestamp).timestamp()
        elif os.path.isfile(json_path):
            with open(json_path, "rb") as f:
                if f.read() == contents:
                    return False

        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        archive_stamp = download_time.strftime("%Y%m%d_%H%M%S")
        archive_path = os.path.join(
            os.path.dirname(json_path), "reentries_{}.json".format(archive_stamp))
        suffix = 1
        while os.path.exists(archive_path):
            archive_path = os.path.join(
                os.path.dirname(json_path),
                "reentries_{}_{:02d}.json".format(archive_stamp, suffix))
            suffix += 1
        _writeFileAtomically(archive_path, contents, ".reentries_archive_")
        _writeFileAtomically(json_path, contents, ".reentries.json_")

        if server_timestamp:
            os.utime(json_path, (timestamp, timestamp))
            fd, temporary_path = tempfile.mkstemp(
                prefix=".reentries.json_timestamp_", dir=os.path.dirname(json_path))
            try:
                with os.fdopen(fd, "w") as f:
                    f.write(server_timestamp)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(temporary_path, last_modified_path)
            finally:
                if os.path.exists(temporary_path):
                    os.remove(temporary_path)
        elif os.path.exists(last_modified_path):
            os.remove(last_modified_path)

        log.info("Downloaded updated reentries.json from %s", urls[0])
        return True

    def _runMonitor(self):
        json_path = self._resolveJsonPath()
        platepar_path = os.path.join(self.config.config_file_path, self.config.platepar_name)
        state_path = os.path.abspath(os.path.expanduser(
            os.path.join(self.config.data_dir, "satellite_capture_state.json")))

        if not SKYFIELD_AVAILABLE:
            raise RuntimeError("Skyfield is required for satellite frame uploads")

        platepar = Platepar()
        platepar.read(platepar_path, use_flat=False)
        satellites = []
        norad_by_name = {}
        upcoming_transits = []
        tle_mtime = None
        platepar_mtime = os.path.getmtime(platepar_path)
        events = _loadState(state_path)
        latest_scanned_frame = None
        next_url_check = 0
        next_schedule_run = 0

        while not self.exit.is_set():
            try:
                current_time = time.monotonic()
                json_missing = not os.path.isfile(json_path)
                if current_time >= next_url_check or json_missing:
                    next_url_check = current_time + URL_CHECK_INTERVAL_SECONDS
                    if json_missing:
                        log.info("Local reentries.json is missing; forcing a download")
                    log.info("Checking for an updated reentries.json")
                    self._refreshJsonFile(json_path)

                if not os.path.isfile(json_path):
                    _writeUpcomingTransitReport(
                        self.config.data_dir, upcoming_transits, now=datetime.datetime.now(UTC))
                    time.sleep(SCAN_INTERVAL_SECONDS)
                    continue

                current_tle_mtime = os.path.getmtime(json_path)
                current_platepar_mtime = os.path.getmtime(platepar_path)
                if current_tle_mtime != tle_mtime:
                    satellites, norad_by_name = _readReentryTLEs(json_path)
                    tle_mtime = current_tle_mtime
                    log.info("Loaded %d satellite TLEs from %s", len(satellites), json_path)
                    upcoming_transits = []
                    next_schedule_run = 0

                if current_platepar_mtime != platepar_mtime:
                    platepar = Platepar()
                    platepar.read(platepar_path, use_flat=False)
                    platepar_mtime = current_platepar_mtime
                    upcoming_transits = []
                    next_schedule_run = 0

                schedule_started = time.monotonic()
                if satellites and schedule_started >= next_schedule_run:
                    schedule_now = datetime.datetime.now(UTC)
                    upcoming_transits = []
                    predicted_exits = _logUpcomingTransits(
                        platepar, satellites, norad_by_name, now=schedule_now,
                        transits_out=upcoming_transits)
                    schedule_delay = _nextTransitScheduleDelay(schedule_now, predicted_exits)
                    next_schedule_run = schedule_started + schedule_delay

                frame_paths = _findRecentFrames(self.config, datetime.datetime.now(UTC))
                if frame_paths and frame_paths[-1][0] != latest_scanned_frame:
                    latest_scanned_frame = frame_paths[-1][0]
                    frame_times = [item[0] for item in frame_paths]
                    latest_frame_time = frame_times[-1]

                    time_begin = datetime.datetime.fromtimestamp(
                        latest_frame_time - SCAN_WINDOW_SECONDS, UTC)
                    time_end = datetime.datetime.fromtimestamp(latest_frame_time, UTC)
                    predictor = SatellitePredictor(
                        platepar.lat, platepar.lon, platepar.elev, time_begin, time_end)
                    fov_polygon = _fovPolygon(platepar, datetime2JD(time_begin))
                    tracks = predictor.getSatelliteTracks(
                        platepar, fov_polygon, satellites, time_step_seconds=1.0)

                    for track in tracks:
                        track_times = np.asarray(track["time"], dtype=float)
                        if len(track_times) < 2:
                            continue

                        start_epoch = (float(track_times[0]) - UNIX_EPOCH_JD) * 86400.0
                        end_epoch = (float(track_times[-1]) - UNIX_EPOCH_JD) * 86400.0

                        frame_flush_delay = max(
                            60.0,
                            float(self.config.frame_save_aligned_interval) * RAW_FRAME_BLOCK_SIZE + 5.0)
                        transit_complete = end_epoch + frame_flush_delay < latest_frame_time
                        if not transit_complete:
                            continue

                        norad = norad_by_name.get(track["name"], track.get("norad_id"))
                        prior_event = next((event for event in events
                            if str(event.get("norad")) == str(norad)
                            and abs(float(event.get("start", 0)) - start_epoch) <= 30), None)
                        if prior_event is not None:
                            continue

                        image_items = [
                            (timestamp, path) for timestamp, path in frame_paths
                            if start_epoch - 1.0 <= timestamp <= end_epoch + 1.0
                        ]
                        if not image_items:
                            continue

                        log.info("Detected satellite transit for NORAD %s", norad)
                        satellite_dir, _ = _collectTransitFrames(
                            self.config.data_dir, norad, [path for _, path in image_items])
                        saved_items = [
                            (timestamp, os.path.join(satellite_dir, os.path.basename(path)))
                            for timestamp, path in image_items
                        ]
                        visible, detections, checked, max_snr = _checkSatelliteVisibility(
                            saved_items, track)
                        if visible:
                            visibility = "visible"
                        elif detections:
                            visibility = "possible signal, not confirmed"
                        elif not checked:
                            visibility = "not assessed (no frames aligned to track)"
                        else:
                            visibility = "not detected"
                        log.info(
                            "Satellite %s (NORAD %s) visibility check: %s "
                            "(%d signal frames of %d checked, maximum SNR %.1f)",
                            track["name"], norad, visibility, detections, checked, max_snr)

                        events.append({
                            "norad": norad,
                            "start": start_epoch,
                            "end": end_epoch,
                        })
                        events = [event for event in events
                                  if float(event.get("end", 0)) >= time.time() - STATE_MAX_AGE_SECONDS]
                        _saveState(state_path, events)
                        log.info("Collected %d frames for satellite %s (NORAD %s) in %s",
                                 len(image_items), track["name"], norad, satellite_dir)

            except Exception:
                log.exception("Satellite frame monitoring iteration failed")

            try:
                _writeUpcomingTransitReport(
                    self.config.data_dir, upcoming_transits, now=datetime.datetime.now(UTC))
            except Exception:
                log.exception("Failed to update satellite tracking report")

            time.sleep(SCAN_INTERVAL_SECONDS)

    def run(self):
        setParentDeathSignal()
        initChildProcess(self.logging_queue, self.config)
        exitIfParentGone(self.parent_pid, "SatelliteFrameUploader")
        startParentWatch(self.parent_pid, "SatelliteFrameUploader", self.exit)

        try:
            log.info("SatelliteFrameUploader started")
            self._runMonitor()
        except KeyboardInterrupt:
            log.info("SatelliteFrameUploader received interrupt signal")
        except Exception:
            log.exception("SatelliteFrameUploader stopped after an unrecoverable error")
        finally:
            self.exit.set()

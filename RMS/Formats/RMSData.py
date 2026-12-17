""" Access to a station's RMS data using its configuration. """

import argparse
import bisect
import contextlib
import configparser
import datetime
import functools
from html.parser import HTMLParser
import json
import math
import numbers
import os
import re
import shutil
import sys
import tarfile
import tempfile
from typing import NamedTuple
import urllib.request

import cv2
import numpy as np
import RMS.ConfigReader as cr
from RMS.Astrometry.ApplyAstrometry import raDecToXYPP, xyToRaDecPP
from RMS.Astrometry.Conversions import datetime2JD, latLonAlt2ECEF
from RMS.Formats import FRbin
from RMS.Formats.FFfile import filenameToDatetime, validFFName
from RMS.Formats.FRbin import validFRName
from RMS.Formats.FrameTimes import alignCaptureTimes, findCaptureTimeSources, parseCaptureVideoName, \
    parseTimelapseName, readCaptureTimes, readJSONFrameTimes, readVideoTimestamps
from RMS.Formats.Platepar import Platepar
from RMS.Geometry.VectorFoV import ppToPyramid, vectorIntersectsPyramid
from RMS.Logger import getLogger
from RMS.Math import angularSeparationDeg
from Utils.GenerateTimelapse import IMAGE_PATTERN, timestampFromFrameName


log = getLogger("rmslogger")

_SESSION_NAME = re.compile(r"^(?P<station>.+?)_(?P<time>\d{8}_\d{6}_\d{3,6})(?:_detected)?$")
_DAY_NAME = re.compile(r"^\d{8}-\d{3}$")
_HOUR_NAME = re.compile(r"^\d{8}-\d{3}_\d{2}$")
_TRAJECTORY_SUMMARIES_URL = "https://globalmeteornetwork.org/data/traj_summary_data/daily/"
_FF_FRAME_COUNT = 256


class ObservationFile(NamedTuple):
    """ An observation file and its candidate UTC coverage. """
    path: str
    start_time: datetime.datetime
    end_time: datetime.datetime
    time_source: str


def _emptyTimeResult():
    """ Create an empty, independently mutable time-search result. """
    return {key: [] for key in ("ff_files", "fr_files", "frame_files", "video_files", "timelapse_files")}


def _retrievalFailures(empty_result):
    """ Log expected retrieval errors and return a fresh, correctly shaped result. """
    def decorate(function):
        @functools.wraps(function)
        def guarded(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except (OSError, ValueError, TypeError, LookupError, OverflowError,
                    configparser.Error, tarfile.TarError, cv2.error) as error:
                log.warning("%s failed: %s", function.__name__, error, exc_info=True)
                return empty_result()
        return guarded
    return decorate

def getTimedFiles(timed_directory_list, prefix="FF", station=None):
    """ Return timed FF or FR files from the given directories. """

    timed_files = set()
    for session_time, directory in timed_directory_list:

        for item in _files(directory):
            entry = item.name
            if not entry.startswith("{}_".format(prefix)):
                continue
            if station is not None and not entry.startswith("{}_{}_".format(prefix, station)):
                continue
            if not (validFFName(entry) if prefix == "FF" else validFRName(entry)):
                continue

            try:
                timestamp = filenameToDatetime(entry)
                timestamp = _utcTime(timestamp)
            except (ValueError, IndexError):
                log.warning("Invalid observation filename: %s", os.path.join(directory, entry))
                continue

            timed_files.add((timestamp, os.path.abspath(item.path)))

    return timed_files



def getTimedEventsInWindow(timed_events, start_time, end_time):
    """ Select timed events in an inclusive window and the latest preceding events.

    Arguments:
        timed_events: [iterable] Hashable (timestamp, value) tuples. Naive
            timestamps are interpreted as UTC.
        start_time: [datetime] Inclusive window start.
        end_time: [datetime] Inclusive window end.

    Return:
        [set] All events in the window and all events at the latest timestamp
            strictly before its start, with UTC-aware timestamps. The input is not modified.
    """
    start_time, end_time = _utcTime(start_time), _utcTime(end_time)
    if end_time < start_time:
        raise ValueError("end_time must not be before start_time")
    events = sorted(((_utcTime(timestamp), value) for timestamp, value in timed_events),
                    key=lambda event: event[0])
    times = [event[0] for event in events]
    first = bisect.bisect_left(times, start_time)
    last = bisect.bisect_right(times, end_time)
    if first:
        first = bisect.bisect_left(times, times[first - 1])
    return set(events[first:last])


class RMS_data:
    """ Provide access to the data belonging to a configured station. """

    def __init__(self, sys_con):
        """ Initialise access to the station's data.

        Arguments:
            sys_con: [Config or str or PathLike] Configuration object, configuration file path,
                or directory containing a .config file.
        """

        if isinstance(sys_con, (str, os.PathLike)):
            path = os.path.abspath(os.path.expanduser(os.fsdecode(sys_con)))
            if os.path.isdir(path):
                path = os.path.join(path, ".config")
            with open(path, "rb"):
                pass
            sys_con = cr.parse(path)
        elif not isinstance(sys_con, cr.Config):
            raise TypeError("sys_con must be an RMS Config object or a path to a configuration file")

        self.sys_con = sys_con

    @staticmethod
    def latLonAlt2ECEFDeg(lat, lon, h):
        """ Convert latitude/longitude in degrees and WGS84 height in metres to ECEF. """
        return latLonAlt2ECEF(np.radians(lat), np.radians(lon), h)

    def getFilesByTimeAndPrefix(self, directory, start_time, end_time, prefix="FF"):
        """ Find timed FF or FR files in relevant station sessions. """

        sessions = _sessions(directory, self.sys_con.stationID)
        sessions_in_window = getTimedEventsInWindow(sessions, start_time, end_time)
        timed_files = getTimedFiles(sessions_in_window, prefix=prefix, station=self.sys_con.stationID)
        files_in_window = getTimedEventsInWindow(list(timed_files), start_time, end_time)

        return files_in_window

    def getHourlyFilesByTime(self, directory, start_time, end_time, kind):
        """ Find timed saved frames or capture videos in relevant hourly directories. """
        directories = getTimedEventsInWindow(_hourDirectories(directory), start_time, end_time)
        timed_files = set()
        for _, hour_directory in directories:
            for entry in _files(hour_directory):
                if kind == "frames":
                    match = IMAGE_PATTERN.fullmatch(entry.name)
                    if match is None or match.group("station") != self.sys_con.stationID:
                        continue
                    try:
                        timestamp = timestampFromFrameName(entry.name)
                    except ValueError:
                        log.warning("Invalid frame filename: %s", entry.path)
                        continue
                elif kind == "videos":
                    if not entry.name.startswith(self.sys_con.stationID + "_") or not entry.name.endswith("_video.mkv"):
                        continue
                    timestamp = parseCaptureVideoName(entry.name)
                    if timestamp is None:
                        log.warning("Invalid video filename: %s", entry.path)
                        continue
                else:
                    raise ValueError("Unsupported hourly file type: {}".format(kind))
                timed_files.add((_utcTime(timestamp), os.path.abspath(entry.path)))
        return getTimedEventsInWindow(timed_files, start_time, end_time)

    def getTimelapsesByTime(self, directory, start_time, end_time):
        """ Find overlapping station timelapse archives in the frame root and relevant hours. """
        directories = {directory} if os.path.isdir(directory) else set()
        directories.update(path for _, path in getTimedEventsInWindow(
            _hourDirectories(directory), start_time, end_time))
        matches = set()
        for path in directories:
            for entry in _files(path):
                if not entry.name.endswith("_frames_timelapse.tar"):
                    continue
                parsed = parseTimelapseName(entry.name)
                if parsed is None:
                    log.warning("Invalid frame timelapse archive name: %s", entry.path)
                    continue
                station, archive_start, archive_end = parsed
                archive_start, archive_end = _utcTime(archive_start), _utcTime(archive_end)
                if archive_end < archive_start:
                    log.warning("Invalid frame timelapse archive time range: %s", entry.path)
                    continue
                if (station == self.sys_con.stationID and archive_start <= end_time
                        and archive_end + datetime.timedelta(microseconds=999999) >= start_time):
                    matches.add((archive_start, os.path.abspath(entry.path)))
        return matches




    @_retrievalFailures(_emptyTimeResult)
    def findFilesByTime(self, event_time, tolerance):
        """ Find station observation files around a UTC time window.

        For FF/FR, saved frames and videos, include timestamps within the window
        and the most recent preceding timestamp, without checking file duration.
        Timelapse archives are selected by their named time range.

        Arguments:
            event_time: [datetime or str] Window centre. Strings use YYYYMMDD_HHMMSS;
                naive datetimes and strings are interpreted as UTC.
            tolerance: [int or float] Non-negative, finite number of seconds on either side of time.

        Return:
            [dict] "ff_files", "fr_files", "frame_files", "video_files" and
                "timelapse_files" map to sorted lists of (UTC datetime, path).
                Captured and archived copies are both retained. On retrieval
                failure, all lists are empty and a warning is logged. Metadata
                selection remains to be implemented.
        """


        event_time = _utcTime(event_time)
        if isinstance(tolerance, bool) or not isinstance(tolerance, numbers.Real):
            raise TypeError("tolerance must be a number of seconds")
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be non-negative and finite")
        try:
            delta = datetime.timedelta(seconds=tolerance)
            start_time, end_time = event_time - delta, event_time + delta
        except OverflowError as error:
            raise ValueError("tolerance exceeds the supported datetime range") from error



        root = os.path.abspath(os.path.expanduser(self.sys_con.data_dir))

        captured = os.path.join(root, os.path.expanduser(self.sys_con.captured_dir))
        archived = os.path.join(root, os.path.expanduser(self.sys_con.archived_dir))

        # Get the ff_files from the captured and archived directories
        captured_ff_files_in_window = self.getFilesByTimeAndPrefix(captured, start_time, end_time, prefix="FF")
        archived_ff_files_in_window = self.getFilesByTimeAndPrefix(archived, start_time, end_time, prefix="FF")
        ff_files_in_window = captured_ff_files_in_window | archived_ff_files_in_window

        # Get the fr_files from the captured and archived directories
        captured_fr_files_in_window = self.getFilesByTimeAndPrefix(captured, start_time, end_time, prefix="FR")
        archived_fr_files_in_window = self.getFilesByTimeAndPrefix(archived, start_time, end_time, prefix="FR")
        fr_files_in_window = captured_fr_files_in_window | archived_fr_files_in_window

        frame_root = os.path.join(root, os.path.expanduser(self.sys_con.frame_dir))
        frame_files_in_window = self.getHourlyFilesByTime(frame_root, start_time, end_time, "frames")
        timelapses_in_window = self.getTimelapsesByTime(frame_root, start_time, end_time)
        video_root = os.path.join(root, os.path.expanduser(self.sys_con.video_dir))
        video_files_in_window = self.getHourlyFilesByTime(video_root, start_time, end_time, "videos")

        # Collate the results

        result = _emptyTimeResult()
        result["ff_files"] = sorted(list(ff_files_in_window))
        result['fr_files'] = sorted(list(fr_files_in_window))
        result["frame_files"] = sorted(frame_files_in_window)
        result["video_files"] = sorted(video_files_in_window)
        result["timelapse_files"] = sorted(timelapses_in_window)

        if len(result['ff_files']):
            obs_con_path = os.path.dirname(result['ff_files'][0][1])
            obs_con = cr.parse(os.path.join(obs_con_path, ".config"))
            obs_pp = Platepar()
            obs_pp.read(os.path.join(obs_con_path, self.sys_con.platepar_name))

        return result, obs_con, obs_pp

    @_retrievalFailures(_emptyTimeResult)
    def filterByTrajectory(self, files  , start, end):
        """ Retain grouped observation files if the station FoV intersects a trajectory.

        The supplied platepar describes the FoV for the entire input; file
        timestamps are preserved but do not change this spatial intersection test.
        This does not test whether a trajectory is visible in an FR crop.

        Arguments:
            files: [dict] Grouped (UTC datetime, path) lists returned by findFilesByTime.
            start: [sequence] Trajectory start (latitude degrees, longitude degrees,
                WGS84 height metres).
            end: [sequence] Trajectory end in the same units.
            platepar_path: [str or PathLike] Platepar to use for all files.

        Return:
            [dict] The same groups and entries if the trajectory intersects the FoV,
                otherwise empty groups. Expected failures are logged and also return
                empty groups.
        """
        result = _emptyTimeResult()
        files, obs_con, obs_pp = files
        if not isinstance(files, dict) or set(files) != set(result):
            raise ValueError("Expected the file groups returned by findFilesByTime")
        if any(not isinstance(group, list) for group in files.values()):
            raise TypeError("Each observation file group must be a list")
        points = []
        for point in (start, end):
            coordinates = np.asarray(point, dtype=float)
            if coordinates.shape != (3,) or not np.all(np.isfinite(coordinates)):
                raise ValueError("trajectory endpoints must contain three finite coordinates")
            if not -90 <= coordinates[0] <= 90:
                raise ValueError("trajectory latitude must be between -90 and 90 degrees")
            points.append(self.latLonAlt2ECEFDeg(*coordinates))

        apex, corners = ppToPyramid(obs_pp)
        directions = corners - apex
        normals = np.cross(directions, np.roll(directions, -1, axis=0))
        forward = np.mean(directions, axis=0)
        if (not np.all(np.isfinite(apex)) or not np.all(np.isfinite(corners))
                or np.linalg.norm(forward) == 0
                or np.any(np.linalg.norm(normals, axis=1) == 0)
                or np.any(np.abs(normals.dot(forward)) < 1e-12)):
            raise ValueError("Invalid FoV geometry in platepar: {}".format(obs_con.config_path))
        if vectorIntersectsPyramid(points[0], points[1], (apex, corners)):
            return {key: list(group) for key, group in files.items()}
        return result, obs_con, obs_pp

    @_retrievalFailures(list)
    def filterByRaDec(self, files, ra, dec, platepar_path):
        """ Retain files containing a J2000 sky position.

        Tests every video frame and every FF/FR frame. Capture video timestamps
        come from the video; timelapse archive timestamps come from its JSON.
        FF files are assumed to contain 256 frames. FF and FR use capture
        timestamps where available, otherwise estimated times using the observation
        FPS. FR frames are tested against their
        actual crop bounds. Projected points must also fall within the angular
        radius from the image centre to its furthest corner, at the frame time.
        Unreadable files are skipped with a warning.

        Arguments:
            files: [iterable] Observation file paths.
            ra: [float] J2000 right ascension in degrees, in [0, 360).
            dec: [float] J2000 declination in degrees, in [-90, 90].
            platepar_path: [str or PathLike] Observation platepar path.

        Return:
            [list] Matching input paths, in input order.
        """
        ra, dec = float(ra), float(dec)
        if not math.isfinite(ra) or not 0 <= ra < 360 or not math.isfinite(dec) or not -90 <= dec <= 90:
            raise ValueError("RA must be in [0, 360) and Dec in [-90, 90], both finite")
        if platepar_path is None:
            raise FileNotFoundError("No observation platepar available for RA/Dec filtering")
        obs_pp = Platepar()
        if not obs_pp.read(os.path.expanduser(os.fsdecode(platepar_path))):
            raise FileNotFoundError("Cannot read observation platepar: {}".format(platepar_path))
        if obs_pp.X_res <= 0 or obs_pp.Y_res <= 0:
            raise ValueError("Invalid platepar image dimensions")

        root = os.path.abspath(os.path.expanduser(self.sys_con.data_dir))
        sessions = (_sessions(os.path.join(root, os.path.expanduser(self.sys_con.captured_dir)),
                              self.sys_con.stationID)
                    + _sessions(os.path.join(root, os.path.expanduser(self.sys_con.archived_dir)),
                                self.sys_con.stationID))
        session_dirs = {}
        for timestamp, directory in sessions:
            session_dirs.setdefault(timestamp, []).append(directory)
        session_times = sorted(session_dirs)
        configs = {}

        def fpsFor(path, timestamp):
            """ Get the observation FPS for a capture file. """
            directory = os.path.dirname(os.path.abspath(path))
            matching = next((t for t, d in sessions if os.path.abspath(d) == directory), None)
            index = bisect.bisect_right(session_times, timestamp) - 1
            session_time = matching if matching is not None else (session_times[index] if index >= 0 else None)
            key = (session_time, directory)
            if key not in configs:
                configs[key] = _observationConfig(self.sys_con, session_dirs, session_time, directory)
            fps = float(configs[key].fps)
            if not math.isfinite(fps) or fps <= 0:
                raise ValueError("Invalid observation FPS for {}".format(path))
            return fps

        def inFov(times, bounds=None):
            """ Project batches of frame times and test their image or crop bounds. """
            for offset in range(0, len(times), 4096):
                batch = times[offset:offset + 4096]
                jd = np.array([datetime2JD(t) for t in batch], dtype=np.float64)
                x, y = raDecToXYPP(np.full(len(batch), ra), np.full(len(batch), dec), jd, obs_pp)
                if bounds is None:
                    inside = (x >= 0) & (x < obs_pp.X_res) & (y >= 0) & (y < obs_pp.Y_res)
                else:
                    b = np.asarray(bounds[offset:offset + len(batch)])
                    inside = ((x >= b[:, 0]) & (x < b[:, 1]) & (y >= b[:, 2]) & (y < b[:, 3])
                              & (x >= 0) & (x < obs_pp.X_res) & (y >= 0) & (y < obs_pp.Y_res))
                if np.any(inside):
                    candidate_jd = jd[inside]
                    count = len(candidate_jd)
                    x_points = np.tile([obs_pp.X_res/2, 0, obs_pp.X_res, obs_pp.X_res, 0], count)
                    y_points = np.tile([obs_pp.Y_res/2, 0, 0, obs_pp.Y_res, obs_pp.Y_res], count)
                    _, sky_ra, sky_dec, _ = xyToRaDecPP(
                        np.repeat(candidate_jd, 5), x_points, y_points, None, obs_pp,
                        extinction_correction=False, jd_time=True)
                    sky_ra, sky_dec = sky_ra.reshape(-1, 5), sky_dec.reshape(-1, 5)
                    radius = np.max(angularSeparationDeg(
                        sky_ra[:, :1], sky_dec[:, :1], sky_ra[:, 1:], sky_dec[:, 1:]), axis=1)
                    distance = angularSeparationDeg(sky_ra[:, 0], sky_dec[:, 0], ra, dec)
                    if not np.all(np.isfinite(radius) & np.isfinite(distance)):
                        raise ValueError("Invalid FoV sky coordinates")
                    if np.any(distance <= radius + 1e-6):
                        return True
            return False

        def captureFrameTimes(path, start, fps, count):
            end = start + datetime.timedelta(seconds=count/fps)
            # FrameTimes expects naive UTC values at its API boundary.
            legacy_start = start.replace(tzinfo=None)
            legacy_end = end.replace(tzinfo=None)
            sources = findCaptureTimeSources(
                path, legacy_start, legacy_end,
                data_dirs=(self.sys_con.video_dir, self.sys_con.captured_dir, self.sys_con.archived_dir),
                times_dir=self.sys_con.times_dir)
            actual = {}
            if sources:
                try:
                    actual = {index: _utcTime(timestamp) for index, timestamp in
                              alignCaptureTimes(readCaptureTimes(sources), legacy_start, count).items()}
                except (OSError, ValueError, TypeError, LookupError, OverflowError, tarfile.TarError) as error:
                    log.warning("Cannot use capture times for %s: %s", path, error)
            if len(actual) < count:
                log.warning("Using estimated frame times for %s where capture times are unavailable", path)
            times = []
            anchor_index, anchor_time = 0, start
            for i in range(count):
                if i in actual:
                    anchor_index, anchor_time = i, actual[i]
                times.append(anchor_time + datetime.timedelta(seconds=(i - anchor_index)/fps))
            return times

        result = []
        for original in files:
            path = os.fsdecode(original)
            name = os.path.basename(path)
            try:
                if not os.path.isfile(path):
                    raise OSError("Observation file does not exist or is not a regular file")
                match = IMAGE_PATTERN.fullmatch(name)
                if match is not None:
                    if match.group("station") != self.sys_con.stationID:
                        raise ValueError("Image belongs to a different station")
                    times, bounds = [_utcTime(timestampFromFrameName(name))], None
                elif validFFName(name) or validFRName(name):
                    if not name.startswith(("FF_" + self.sys_con.stationID + "_",
                                            "FR_" + self.sys_con.stationID + "_")):
                        raise ValueError("File belongs to a different station")
                    start = _utcTime(filenameToDatetime(name))
                    fps = fpsFor(path, start)
                    if validFFName(name):
                        times = captureFrameTimes(path, start, fps, _FF_FRAME_COUNT)
                        bounds = None
                    else:
                        fr = FRbin.read(os.path.dirname(path), name)
                        indices, bounds = [], []
                        for line in range(fr.lines):
                            for i in range(fr.frameNum[line]):
                                indices.append(fr.t[line][i])
                                x, y, size = fr.xc[line][i], fr.yc[line][i], fr.size[line][i]
                                bounds.append((int(x - size//2), int(x + size//2),
                                               int(y - size//2), int(y + size//2)))
                        all_times = captureFrameTimes(path, start, fps, max(indices) + 1) if indices else []
                        times = [all_times[i] for i in indices]
                elif name.endswith("_frames_timelapse.tar"):
                    parsed = parseTimelapseName(name)
                    if parsed is None or parsed[0] != self.sys_con.stationID:
                        raise ValueError("Invalid station timelapse archive")
                    prefix = name[:-len("frames_timelapse.tar")]
                    expected = prefix + "frametimes.json"
                    expected_video = prefix + "frames_timelapse.mp4"
                    with tarfile.open(path, "r:*") as archive:
                        members = {}
                        for member in archive:
                            member_name = os.path.basename(member.name)
                            if member_name in (expected, expected_video):
                                if member_name in members or not member.isfile():
                                    raise ValueError("Invalid or duplicate timelapse member")
                                members[member_name] = member
                        if set(members) != {expected, expected_video}:
                            raise ValueError("Timelapse archive must contain its video and frame times")
                        with tempfile.TemporaryDirectory(prefix="rms-frame-times-") as directory:
                            json_path = os.path.join(directory, expected)
                            with archive.extractfile(members[expected]) as source, open(json_path, "wb") as target:
                                shutil.copyfileobj(source, target)
                            frame_times, invalid = readJSONFrameTimes(json_path)
                    if invalid or not frame_times:
                        raise ValueError("Invalid or empty timelapse frame times")
                    times, bounds = [_utcTime(t) for t in frame_times.values()], None
                else:
                    start = parseCaptureVideoName(name)
                    if start is None or not name.startswith(self.sys_con.stationID + "_"):
                        raise ValueError("Unrecognised observation filename")
                    start = _utcTime(start)
                    offsets = readVideoTimestamps(path)
                    times = [start + datetime.timedelta(seconds=float(offset)) for offset in offsets]
                    bounds = None
                if inFov(times, bounds):
                    result.append(original)
            except (OSError, ValueError, TypeError, LookupError, OverflowError,
                    configparser.Error, tarfile.TarError, cv2.error) as error:
                log.warning("Cannot filter %s by RA/Dec: %s", path, error)
        return result

    def extractTimelapseFrames(self, files, start, end, output_dir):
        """ Replace timelapse archives in a file list with reconstructed frames in a UTC window.

        Archives contain a video and a frame-index-to-timestamp JSON file. Extracted JPGs
        have the station, timestamp and day/night suffix from the original filenames.
        Their pixels come from the compressed timelapse and include its timestamp overlay;
        they are not the original images. Existing destination files are reused.
        For each archive, include the nearest frame before the window and the
        nearest frame after it, when available.

        Arguments:
            files: [list] File list returned by findFilesByTime.
            start: [datetime or str] Inclusive window start; strings use YYYYMMDD_HHMMSS.
            end: [datetime or str] Inclusive window end; strings use YYYYMMDD_HHMMSS.
            output_dir: [str or PathLike] Directory for reconstructed JPG files.

        Return:
            [list] Input paths with each timelapse archive replaced by matching frame paths.
                Returns an empty list and logs a warning on failure.
        """
        return extractTimelapseFrames(files, start, end, output_dir)


    @_retrievalFailures(list)
    def prepareFilesForOutput(self, files, start, end, output_dir, config_path=None, platepar_path=None):
        """ Copy selected files and reconstruct timelapse frames in an output directory.

        Ordinary files are copied before extracting frames so originals take precedence.
        Existing destination files are reused without overwriting. Reconstructed frames
        come from the compressed timelapse and include its timestamp overlay.
        Selected config and platepar files replace existing files of the same name.

        Arguments:
            files: [iterable] File list returned by findFilesByTime.
            start: [datetime or str] Inclusive UTC window start.
            end: [datetime or str] Inclusive UTC window end.
            output_dir: [str or PathLike] Destination directory, created if necessary.

        Keyword arguments:
            config_path: [str or PathLike or None] Selected observation config.
            platepar_path: [str or PathLike or None] Selected observation platepar.

        Return:
            [list] Sorted, unique paths to the files in the destination directory.
                On failure, returns an empty list and logs a warning; files already
                copied remain in the destination.
        """
        start = _utcTime(start)
        end = _utcTime(end)
        if end < start:
            raise ValueError("end must not be before start")
        output_dir = os.path.abspath(os.path.expanduser(os.fsdecode(output_dir)))
        ordinary, archives = [], []
        for path in files:
            path = os.fsdecode(path)
            if path.endswith("_frames_timelapse.tar"):
                archives.append(path)
            else:
                ordinary.append(path)

        os.makedirs(output_dir, exist_ok=True)
        metadata_names = set()
        metadata = []
        for label, path in (("configuration", config_path), ("platepar", platepar_path)):
            if path is None:
                log.warning("No selected %s to copy to %s", label, output_dir)
                continue
            name = os.path.basename(os.fsdecode(path))
            if name in metadata_names:
                raise ValueError("Selected metadata files have the same basename: {}".format(name))
            metadata_names.add(name)
            metadata.append(path)
        if any(os.path.basename(path) in metadata_names for path in ordinary):
            raise ValueError("Observation file conflicts with selected metadata in {}".format(output_dir))
        for path in metadata:
            _copyMetadataFile(path, output_dir)
        copied = _copySelectedFiles(ordinary, output_dir)
        extracted = _extractTimelapseFiles(archives, start, end, output_dir)
        return sorted(set(copied + extracted))


    @_retrievalFailures(lambda: ([], None, None, None, None))
    def findFilesByUTI(self, uti):
        """ Find observation files for a unique trajectory identifier.

        The daily summaries are grouped by solar longitude, not calendar day, so
        summaries dated on the UTC day and its neighbours are searched. The reported
        beginning event_time is the centre of the window and the duration in seconds is
        the tolerance on each side.

        Arguments:
            uti: [str] Unique trajectory identifier.

        Return:
            [tuple] (files, config_path, platepar_path, event_time, tolerance), where event_time
                is a UTC-aware datetime and tolerance is in seconds. On retrieval
                failure returns ([], None, None, None, None) and logs a warning.
        """
        if not isinstance(uti, str) or re.fullmatch(r"\d{14}_[A-Za-z0-9]+", uti) is None:
            raise ValueError("Invalid unique trajectory identifier: {}".format(uti))
        try:
            uti_time = _utcTime(datetime.datetime.strptime(uti[:14], "%Y%m%d%H%M%S"))
        except ValueError as error:
            raise ValueError("Invalid unique trajectory identifier event_time: {}".format(uti)) from error

        class SummaryLinks(HTMLParser):
            """ Collect daily summary file names from the directory listing. """
            def __init__(self):
                super().__init__()
                self.names = set()

            def handle_starttag(self, tag, attrs):
                if tag == "a":
                    href = dict(attrs).get("href", "")
                    if re.fullmatch(r"traj_summary_\d{8}_solrange_[0-9.]+-[0-9.]+\.txt", href):
                        self.names.add(href)

        with urllib.request.urlopen(_TRAJECTORY_SUMMARIES_URL, timeout=30) as response:
            listing = response.read().decode("utf-8")
        links = SummaryLinks()
        links.feed(listing)
        dates = [(uti_time + datetime.timedelta(days=offset)).strftime("%Y%m%d") for offset in (0, -1, 1)]
        names = [name for date in dates for name in sorted(links.names)
                 if name[len("traj_summary_"):len("traj_summary_") + 8] == date]
        if not names:
            raise FileNotFoundError("No daily trajectory summaries found near {}".format(uti_time.date()))

        fields = ("LatBeg", "LonBeg", "HtBeg", "LatEnd", "LonEnd", "HtEnd", "Duration")
        trajectory = None
        for name in names:
            with urllib.request.urlopen(_TRAJECTORY_SUMMARIES_URL + name, timeout=30) as response:
                columns = None
                for raw_line in response:
                    line = raw_line.decode("utf-8-sig").strip()
                    if line.startswith("#"):
                        header = [value.strip() for value in line.lstrip("#").split(";")]
                        if header[0] == "Unique trajectory":
                            try:
                                columns = {field: header.index(field) for field in fields}
                                columns["event_time"] = header.index("Beginning") + 1
                            except ValueError as error:
                                raise ValueError("Missing trajectory summary column in {}".format(name)) from error
                        continue
                    if not line:
                        continue
                    row = [value.strip() for value in line.split(";")]
                    if row[0] != uti:
                        continue
                    if columns is None or max(columns.values()) >= len(row):
                        raise ValueError("Invalid trajectory summary row for {}".format(uti))
                    try:
                        event_time = _utcTime(datetime.datetime.fromisoformat(row[columns["event_time"]]))
                        values = {field: float(row[columns[field]]) for field in fields}
                    except ValueError as error:
                        raise ValueError("Invalid trajectory data for {}".format(uti)) from error
                    if not all(math.isfinite(value) for value in values.values()) or values["Duration"] < 0:
                        raise ValueError("Invalid trajectory coordinates or duration for {}".format(uti))
                    trajectory = (event_time, values)
                    break
            if trajectory is not None:
                break
        if trajectory is None:
            raise LookupError("Trajectory {} not found in daily summaries".format(uti))

        event_time, values = trajectory
        start = (values["LatBeg"], values["LonBeg"], values["HtBeg"]*1000)
        end = (values["LatEnd"], values["LonEnd"], values["HtEnd"]*1000)
        tolerance = values["Duration"]
        delta = datetime.timedelta(seconds=tolerance)
        event_time - delta, event_time + delta
        results = self.findFilesByTime(event_time, tolerance)

        results = self.filterByTrajectory(results, start, end)
        return results


@_retrievalFailures(list)
def extractTimelapseFrames(files, start, end, output_dir):
    """ Replace timelapse archives in a file list with reconstructed frames.

    Include frames within the window and the closest frame on either side from
    each archive, if available.

    Arguments:
        files: [iterable] File paths, including any timelapse archives.
        start: [datetime or str] Inclusive UTC window start.
        end: [datetime or str] Inclusive UTC window end.
        output_dir: [str or PathLike] Directory for reconstructed JPG files.

    Return:
        [list] Input paths with each timelapse archive replaced by matching frame paths.
            On failure returns an empty list and logs a warning.
    """
    return _extractTimelapseFiles(files, start, end, output_dir)


def _extractTimelapseFiles(files, start, end, output_dir):
    """ Replace archives with extracted frames, propagating errors to the caller. """
    start = _utcTime(start)
    end = _utcTime(end)
    if end < start:
        raise ValueError("end must not be before start")
    output_dir = os.path.abspath(os.path.expanduser(os.fsdecode(output_dir)))
    result = []
    for path in files:
        path = os.fsdecode(path)
        if not path.endswith("_frames_timelapse.tar"):
            result.append(path)
            continue
        os.makedirs(output_dir, exist_ok=True)
        result.extend(_extractTimelapseFrames(path, start, end, output_dir))
    return list(dict.fromkeys(result))


def _extractTimelapseFrames(archive_path, start, end, output_dir):
    """ Reconstruct selected frames from one timelapse archive. """
    archive_name = os.path.basename(archive_path)
    parsed = parseTimelapseName(archive_name)
    if parsed is None:
        raise ValueError("Invalid timelapse archive name: {}".format(archive_path))
    station = parsed[0]
    prefix = archive_name[:-len("frames_timelapse.tar")]
    expected_names = (prefix + "frames_timelapse.mp4", prefix + "frametimes.json")

    with tempfile.TemporaryDirectory(prefix=".rms-timelapse-", dir=output_dir) as temporary:
        with tarfile.open(archive_path, "r:*") as archive:
            members = {}
            for member in archive:
                name = os.path.basename(member.name)
                if name in expected_names:
                    if name in members or not member.isfile():
                        raise ValueError("Invalid or duplicate {} in {}".format(name, archive_path))
                    members[name] = member
            if set(members) != set(expected_names):
                raise ValueError("Timelapse archive must contain its video and frame times: {}".format(archive_path))

            # Copy only expected regular files, never archive-provided paths.
            json_path = os.path.join(temporary, expected_names[1])
            with archive.extractfile(members[expected_names[1]]) as source, open(json_path, "wb") as target:
                shutil.copyfileobj(source, target)
            frame_times, invalid = readJSONFrameTimes(json_path)
            if invalid:
                raise ValueError("Invalid frame times in {}: {}".format(archive_path, invalid[0]))
            frame_times = {index: _utcTime(timestamp) for index, timestamp in frame_times.items()}
            with open(json_path, encoding="utf-8") as source:
                stamps = json.load(source)
            if not isinstance(stamps, dict):
                raise ValueError("Expected frame timestamp dictionary in {}".format(archive_path))

            in_window = {index for index, timestamp in frame_times.items() if start <= timestamp <= end}
            before = [(timestamp, index) for index, timestamp in frame_times.items() if timestamp < start]
            after = [(timestamp, index) for index, timestamp in frame_times.items() if timestamp > end]
            if before:
                in_window.add(max(before)[1])
            if after:
                in_window.add(min(after)[1])

            selected = []
            output_names = set()
            for key, stamp in stamps.items():
                index = int(key)
                if str(index) != key:
                    raise ValueError("Invalid frame index in {}: {}".format(archive_path, key))
                if index not in in_window:
                    continue
                name = "{}_{}.jpg".format(station, stamp)
                match = IMAGE_PATTERN.fullmatch(name)
                if match is None or match.group("station") != station or name in output_names:
                    raise ValueError("Invalid or duplicate frame filename in {}: {}".format(archive_path, name))
                output_names.add(name)
                selected.append((index, os.path.join(output_dir, name)))
            selected.sort()
            for _, path in selected:
                if os.path.lexists(path) and not os.path.isfile(path):
                    raise OSError("Frame destination is not a file: {}".format(path))
            pending = [(index, path) for index, path in selected if not os.path.exists(path)]
            if pending:
                with archive.extractfile(members[expected_names[0]]) as source, \
                        open(os.path.join(temporary, expected_names[0]), "wb") as target:
                    shutil.copyfileobj(source, target)
        if pending:
            video = cv2.VideoCapture(os.path.join(temporary, expected_names[0]))
            try:
                if not video.isOpened():
                    raise IOError("Cannot open timelapse video in {}".format(archive_path))
                frame_index = 0
                for index, path in pending:
                    while frame_index < index:
                        if not video.grab():
                            raise IOError("Cannot read frame {} in {}".format(index, archive_path))
                        frame_index += 1
                    ok, image = video.read()
                    if not ok:
                        raise IOError("Cannot read frame {} in {}".format(index, archive_path))
                    frame_index += 1
                    ok, encoded = cv2.imencode(".jpg", image)
                    if not ok:
                        raise IOError("Cannot encode frame {} in {}".format(index, archive_path))
                    try:
                        with open(path, "xb") as target:
                            try:
                                target.write(encoded.tobytes())
                            except OSError:
                                os.unlink(path)
                                raise
                    except FileExistsError:
                        if not os.path.isfile(path):
                            raise
            finally:
                video.release()
        return [path for _, path in selected]


def _utcTime(value):
    """ Convert a datetime or YYYYMMDD_HHMMSS string to an aware UTC datetime. """
    if isinstance(value, str):
        if re.fullmatch(r"[0-9]{8}_[0-9]{6}", value) is None:
            raise ValueError("time strings must use YYYYMMDD_HHMMSS")
        try:
            value = datetime.datetime.strptime(value, "%Y%m%d_%H%M%S")
        except ValueError as error:
            raise ValueError("invalid YYYYMMDD_HHMMSS time: {}".format(value)) from error
    if not isinstance(value, datetime.datetime):
        raise TypeError("time window endpoints must be datetime objects or YYYYMMDD_HHMMSS strings")
    if value.utcoffset() is None:
        return value.replace(tzinfo=datetime.timezone.utc)
    return value.astimezone(datetime.timezone.utc)


def _directories(path):
    """ List child directories, treating an absent optional root as empty. """
    try:
        with os.scandir(path) as entries:
            return [(entry.name, entry.path) for entry in entries if entry.is_dir()]
    except FileNotFoundError:
        return []


def _files(path):
    """ List files in a selected directory. """
    with os.scandir(path) as entries:
        return [entry for entry in entries if entry.is_file()]


def _sessions(root, station):
    """ Find named station sessions and their start times. """
    sessions = []
    for name, path in _directories(root):
        match = _SESSION_NAME.match(name)
        if match is None or match.group("station") != station:
            continue
        try:
            timestamp = _utcTime(datetime.datetime.strptime(match.group("time"), "%Y%m%d_%H%M%S_%f"))
        except ValueError:
            log.warning("Invalid session directory name: %s", path)
            continue
        sessions.append((timestamp, path))
    return sorted(sessions)


def _observationConfigPath(sys_con, session_dirs, session_time, preferred_directory=None):
    """ Find a session config, preferring the specified directory. """
    paths = list(session_dirs.get(session_time, []))
    if preferred_directory in paths:
        paths.remove(preferred_directory)
        paths.insert(0, preferred_directory)
    config_name = os.path.basename(sys_con.config_file_name)
    for path in paths:
        for name in dict.fromkeys((config_name, ".config")):
            config_path = os.path.join(path, name)
            if os.path.isfile(config_path):
                return os.path.abspath(config_path)
    return None


def _observationConfig(sys_con, session_dirs, session_time, preferred_directory=None):
    """ Load a session config, preferring the specified directory. """
    config_path = _observationConfigPath(sys_con, session_dirs, session_time, preferred_directory)
    if config_path is not None:
        return cr.parse(config_path)
    log.warning("No observation config found for session %s; using system config", session_time)
    return sys_con


def _selectObservationConfig(sys_con, session_dirs, end):
    """ Select the latest applicable session config, or the nearest later config. """
    times = sorted(session_dirs)
    split = bisect.bisect_right(times, end)
    for session_time in reversed(times[:split]):
        path = _observationConfigPath(sys_con, session_dirs, session_time)
        if path is not None:
            return path
    for session_time in times[split:]:
        path = _observationConfigPath(sys_con, session_dirs, session_time)
        if path is not None:
            log.warning("No prior observation config for %s; using nearest later config %s", end, path)
            return path
    path = os.path.abspath(os.path.expanduser(sys_con.config_file_name))
    if os.path.isfile(path):
        log.warning("No session config found for %s; using system config %s", end, path)
        return path
    log.warning("No configuration file found for observation window")
    return None


def _selectObservationPlatepar(sys_con, session_dirs, event_time):
    """ Select a prior platepar, or the earliest available if none predates the event. """
    selected_path, selected_jd = None, None
    earliest_path, earliest_jd = None, None
    event_jd = datetime2JD(event_time)
    seen = set()

    def consider(path, use_flat):
        """ Track the newest prior and earliest available candidates. """
        nonlocal selected_path, selected_jd, earliest_path, earliest_jd
        path = os.path.abspath(os.path.expanduser(path))
        if path in seen or not os.path.isfile(path):
            return False
        seen.add(path)
        obs_pp = Platepar()
        if not obs_pp.read(path, use_flat=use_flat):
            raise OSError("Cannot read observation platepar: {}".format(path))
        reference_jd = obs_pp.JD
        if not math.isfinite(reference_jd):
            raise ValueError("Invalid reference time in platepar: {}".format(path))
        if earliest_jd is None or reference_jd < earliest_jd:
            earliest_path, earliest_jd = path, reference_jd
        if reference_jd > event_jd:
            return False
        if selected_jd is None or reference_jd > selected_jd:
            selected_path, selected_jd = path, reference_jd
        return True

    consider(os.path.join(sys_con.config_file_path, sys_con.platepar_name), sys_con.use_flat)
    for session_time in reversed(sorted(t for t in session_dirs if t <= event_time)):
        found = False
        for directory in session_dirs[session_time]:
            obs_con = _observationConfig(sys_con, session_dirs, session_time, directory)
            path = os.path.join(directory, obs_con.platepar_name)
            found = consider(path, obs_con.use_flat) or found
        if found:
            break
    if selected_path is None:
        for session_time in sorted(session_dirs):
            for directory in session_dirs[session_time]:
                obs_con = _observationConfig(sys_con, session_dirs, session_time, directory)
                consider(os.path.join(directory, obs_con.platepar_name), obs_con.use_flat)
        if selected_path is None and earliest_path is not None:
            log.warning("No prior observation platepar found for %s; using earliest available %s",
                        event_time, earliest_path)
            return earliest_path
        if selected_path is None:
            log.warning("No observation platepar found for %s", event_time)
    return selected_path


def _hourDirectories(root):
    """ Find timestamped hour directories without examining their files. """
    hours = []
    for year, year_path in _directories(root):
        if len(year) != 4 or not year.isdigit():
            continue
        for day, day_path in _directories(year_path):
            if not _DAY_NAME.match(day):
                continue
            for hour, path in _directories(day_path):
                if not _HOUR_NAME.match(hour) or not hour.startswith(day + "_"):
                    continue
                try:
                    timestamp = _utcTime(datetime.datetime.strptime(hour, "%Y%m%d-%j_%H"))
                except ValueError:
                    log.warning("Invalid hour directory name: %s", path)
                    continue
                if timestamp.strftime("%Y") != year or timestamp.strftime("%Y%m%d-%j_%H") != hour:
                    log.warning("Inconsistent hour directory name: %s", path)
                    continue
                hours.append((timestamp, path))
    return sorted(hours)


def _neighbouringDirectories(directories, start, end):
    """ Select directories in the window and their immediate neighbours. """
    times = [item[0] for item in directories]
    first = bisect.bisect_left(times, start)
    if first:
        first = bisect.bisect_left(times, times[first - 1])
    last = bisect.bisect_right(times, end)
    if last < len(times):
        last = bisect.bisect_right(times, times[last])
    return directories[first:last]


def _sessionBoundary(sessions, time, include_latest=False):
    """ Find a session slice boundary in a timestamp-sorted list.

    With include_latest, return the first index at the latest timestamp at or
    before time, or zero if none exists. Otherwise return the index immediately
    after all sessions at or before time.
    """
    times = [session[0] for session in sessions]
    boundary = bisect.bisect_right(times, time)
    if include_latest and boundary:
        return bisect.bisect_left(times, times[boundary - 1])
    return 0 if include_latest else boundary


def _copySelectedFiles(files, output_dir):
    """ Copy files without overwriting existing destination files. """
    copied = []
    for path in files:
        destination = os.path.join(output_dir, os.path.basename(path))
        try:
            with open(path, "rb") as source, open(destination, "xb") as target:
                try:
                    shutil.copyfileobj(source, target)
                except OSError:
                    os.unlink(destination)
                    raise
        except FileExistsError:
            if not os.path.isfile(destination):
                raise
            log.warning("Keeping existing output file: %s", destination)
        copied.append(destination)
    return copied


def _copyMetadataFile(path, output_dir):
    """ Atomically replace one metadata file, unless it is already the source. """
    source = os.path.abspath(os.path.expanduser(os.fsdecode(path)))
    destination = os.path.join(output_dir, os.path.basename(source))
    if os.path.exists(destination) and os.path.samefile(source, destination):
        return
    temporary = None
    try:
        with open(source, "rb") as source_file:
            with tempfile.NamedTemporaryFile(prefix=".rms-metadata-", dir=output_dir, delete=False) as target:
                temporary = target.name
                shutil.copyfileobj(source_file, target)
        os.replace(temporary, destination)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)



def main(argv=None):
    """ Find and print observation files from a command-line event_time window.

    Keyword arguments:
        argv: [list or None] Command-line arguments, or None to use sys.argv.

    Return:
        [int] Exit status.
    """
    arg_parser = argparse.ArgumentParser(description="Find station observation files in a UTC event_time window.")
    arg_parser.add_argument("-c", "--config", metavar="CONFIG_PATH", default=".config",
                            help="Path to the station configuration file (default: .config).")
    times = arg_parser.add_mutually_exclusive_group(required=True)
    times.add_argument("--event-time", metavar="YYYYMMDD_HHMMSS", help="Centre of the window in UTC.")
    times.add_argument("--start-event-time", metavar="YYYYMMDD_HHMMSS", help="Inclusive start event_time in UTC.")
    times.add_argument("--uti", metavar="IDENTIFIER",
                       help="Find files for a trajectory, using its duration as the event_time tolerance.")
    arg_parser.add_argument("--tolerance", type=float, metavar="SECONDS",
                            help="Seconds on either side of --event-time.")
    arg_parser.add_argument("--end-event-time", metavar="YYYYMMDD_HHMMSS",
                            help="Inclusive end event_time in UTC, used with --start-event-time.")
    arg_parser.add_argument("--ra", type=float, metavar="DEGREES",
                            help="J2000 right ascension in degrees [0, 360); requires --dec.")
    arg_parser.add_argument("--dec", type=float, metavar="DEGREES",
                            help="J2000 declination in degrees [-90, 90]; requires --ra.")
    arg_parser.add_argument("--output", metavar="DIRECTORY",
                            help="Copy selected files and extract timelapse frames to this directory.")
    cml_args = arg_parser.parse_args(argv)

    if (cml_args.ra is None) != (cml_args.dec is None):
        arg_parser.error("--ra and --dec must be specified together")
    if cml_args.ra is not None and (not math.isfinite(cml_args.ra) or not 0 <= cml_args.ra < 360
                                or not math.isfinite(cml_args.dec) or not -90 <= cml_args.dec <= 90):
        arg_parser.error("--ra must be in [0, 360) and --dec in [-90, 90], both finite")

    try:
        if cml_args.event_time is not None:
            if cml_args.tolerance is None or cml_args.end_event_time is not None:
                arg_parser.error("--event_time requires --tolerance and cannot be combined with --end-event_time")
            event_time = _utcTime(cml_args.event_time)

            tolerance = cml_args.tolerance
            if not math.isfinite(tolerance) or tolerance < 0:
                raise ValueError("tolerance must be non-negative and finite")
            delta = datetime.timedelta(seconds=tolerance)
            event_time - delta, event_time + delta
        elif cml_args.uti is not None:
            if cml_args.end_event_time is not None or cml_args.tolerance is not None:
                arg_parser.error("--uti cannot be combined with --end-event_time or --tolerance")
        else:
            if cml_args.end_event_time is None or cml_args.tolerance is not None:
                arg_parser.error("--start-event_time requires --end-event_time and cannot be combined with --tolerance")
            start = _utcTime(cml_args.start_event_time)
            end = _utcTime(cml_args.end_event_time)
            if end < start:
                raise ValueError("end event_time must not be before start event_time")
            delta = end - start
            event_time = start + delta/2
            tolerance = delta.total_seconds()/2
    except (ValueError, OverflowError) as error:
        arg_parser.error(str(error))

    with contextlib.redirect_stdout(sys.stderr):
        rms_data = RMS_data(cml_args.config)
        if cml_args.uti is not None:
            results = rms_data.findFilesByUTI(cml_args.uti)
        else:
            results  = rms_data.findFilesByTime(event_time, tolerance)
        if cml_args.ra is not None:
            results = rms_data.filterByRaDec(results, cml_args.ra, cml_args.dec, "~/source/RMS/platepar_cmn2010.cal")

        if cml_args.output is not None and event_time is not None:
            delta = datetime.timedelta(seconds=tolerance)
            start = event_time - delta
            end = event_time + delta


    print(results)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

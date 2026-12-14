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

import os
import numpy as np
import datetime
import json
import tarfile
import copy
import time
from functools import wraps
import tqdm

import RMS.ConfigReader as cr

from pathlib import Path
from RMS.Astrometry.Conversions import datetime2JD
from Utils.StarPipeline.LightCurves import decodeOffsetGnomonic, LIGHT_CURVE_TEMPLATE_PATH
from RMS.Formats.StarCatalogQueries import Catalog


def _profiledQueryMethod(method):
    """Profile an outermost public query call without resetting nested stages."""
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        depth = getattr(self, "_profile_depth", 0)
        outermost = depth == 0
        started = self._startProfile(method.__name__) if outermost else None
        self._profile_depth = depth + 1
        try:
            return method(self, *args, **kwargs)
        finally:
            self._profile_depth -= 1
            if outermost:
                elapsed = time.perf_counter() - started
                self._recordProfileTime("operation_seconds", elapsed)
                if method.__name__ == "differentialLightCurve":
                    self._recordProfileTime("differential_query_seconds", elapsed)
                self._finish_profile(started)
                self.__dict__.setdefault("_profile_history", []).append(
                    copy.deepcopy(self.time_profile)
                )

    return wrapper


class Query:
    """Scientific interface for GMN photometry archive queries.

    Coordinates are used to identify the target; storage layout and file
    formats are deliberately hidden behind this object.
    """

    _DIFFERENTIAL_METHODS = (
        "ensemble_mean",
        "ensemble_median",
        "single_reference",
        "least_squares",
    )
    OBSERVATION_DTYPE = np.dtype([
        ("station", "U6"),
        ("jd", np.float64),
        ("obs_mag", np.float32),
        ("cat_mag", np.float32),
        ("pixel_scale", np.float32),
        ("level", np.int32),
        ("amplitude", np.int32),
        ("fwhm", np.float32),
        ("background", np.int32),
        ("snr", np.float32),
        ("saturated_count", np.int32),
        ("star_count", np.int16),
        ("xi", np.float32),
        ("eta", np.float32),
        ("ra_cat", np.float32),
        ("dec_cat", np.float32),
        ("ra_obs", np.float32),
        ("dec_obs", np.float32),
    ])

    def __new__(cls, *args, **kwargs):
        host = kwargs.get("host")
        port = kwargs.get("port")
        if host is None and port is None:
            return super().__new__(cls)
        if host is None or port is None:
            raise TypeError("Remote Query construction requires both host and port")

        from Utils.StarPipeline.QueryClient import QueryRemote

        return QueryRemote(*args, **kwargs)

    def __init__(
        self,
        ra,
        dec,
        earliest_jd=None,
        latest_jd=None,
        catalog=None,
        config=None,
        archive_path=None,
        target_name=None,
    ):
        """Create a photometry query for a catalogue target at a position.

        Arguments:
            ra: [float] Target right ascension in degrees.
            dec: [float] Target declination in degrees.

        Keyword arguments:
            earliest_jd: [float or None] Earliest Julian date to include.
            latest_jd: [float or None] Latest Julian date to include.
            catalog: [Catalog or None] Catalogue instance used to resolve stars.
            config: [Config or None] Configuration used to create a catalogue
                when ``catalog`` is not supplied.
            archive_path: [str or Path or None] Root directory containing the
                star/station/session observation archive.
            target_name: [str or None] Optional exact catalogue name to resolve
                at the supplied position. If omitted, the catalogue's first
                result within the expanding search radius is used.

        Return:
            None

        Raises:
            ValueError: If the date range is reversed or no catalogue target is
                found near the requested coordinates.
        """
        self.ra = float(ra)
        self.dec = float(dec)
        self.time_profile = {
            "operation": "initialize",
            "timings": {},
            "counts": {},
        }
        self._profile_history = []
        self._profile_depth = 0
        initialization_started = time.perf_counter()
        self.earliest_jd = earliest_jd
        self.latest_jd = latest_jd
        self.archive_path = Path(
            archive_path if archive_path is not None else LIGHT_CURVE_TEMPLATE_PATH
        )

        if earliest_jd is not None and latest_jd is not None:
            if float(earliest_jd) > float(latest_jd):
                raise ValueError("earliest_jd must not be greater than latest_jd")

        catalog_started = time.perf_counter()
        self.catalog = catalog
        if self.catalog is None:
            if config is None:
                config = cr.parse(os.path.join(os.getcwd(), ".config"))
            self.catalog = Catalog(config)
        self._recordProfileTime(
            "catalog_setup_seconds",
            time.perf_counter() - catalog_started,
        )

        self.target_name = None
        self._requested_target_name = target_name
        self.target_ra = None
        self.target_dec = None
        self.target_mag = None
        self.reference_names = []

        target_started = time.perf_counter()
        self._resolveTarget()
        self._recordProfileTime(
            "target_resolution_seconds",
            time.perf_counter() - target_started,
        )
        self._frame_dict = None
        self._sampled_observations = None
        self._finish_profile(initialization_started)
        self._profile_history.append(copy.deepcopy(self.time_profile))

    def _recordProfileTime(self, name, seconds):
        if not hasattr(self, "time_profile"):
            self.time_profile = {"operation": "query", "timings": {}, "counts": {}}
        timings = self.time_profile.setdefault("timings", {})
        timings[name] = timings.get(name, 0.0) + float(seconds)

    def _recordProfileCount(self, name, count=1):
        if not hasattr(self, "time_profile"):
            self.time_profile = {"operation": "query", "timings": {}, "counts": {}}
        counts = self.time_profile.setdefault("counts", {})
        counts[name] = counts.get(name, 0) + int(count)

    def _startProfile(self, operation):
        self.time_profile = {
            "operation": operation,
            "timings": {},
            "counts": {},
        }
        return time.perf_counter()

    def _finish_profile(self, started):
        self.time_profile.setdefault("timings", {})["total_seconds"] = (
            time.perf_counter() - started
        )

    def timeProfile(self):
        """Return the latest operation profile and this query's profile history."""
        profile = copy.deepcopy(getattr(
            self,
            "time_profile",
            {"operation": None, "timings": {}, "counts": {}},
        ))
        profile["operations"] = copy.deepcopy(getattr(self, "_profile_history", []))
        return profile

    @_profiledQueryMethod
    def setObservationLimit(self, max_observations=None):
        """Randomly limit query observations while preserving whole frames.

        A frame is a Julian-date/station pair. Sampling whole frames keeps the
        target and comparison-star measurements aligned for differential
        photometry, and the total selected observation rows do not exceed the
        requested limit.
        """
        if max_observations is None:
            self._sampled_observations = None
            self._frame_dict = None
            return
        if (
            isinstance(max_observations, (bool, np.bool_))
            or not isinstance(max_observations, (int, np.integer))
            or max_observations < 1
        ):
            raise ValueError("max_observations must be a positive integer or None")

        started = time.perf_counter()
        star_names = list(dict.fromkeys([self.target_name] + self.reference_names))
        observations_by_star = {name: self._getObservations(name) for name in star_names}
        total_observations = sum(map(len, observations_by_star.values()))
        self._recordProfileCount(
            "observations_available_for_sampling",
            total_observations,
        )

        if total_observations <= max_observations:
            self._sampled_observations = observations_by_star
            selected_frame_count = len(
                self._observationFrameKeys(observations_by_star[self.target_name])
            )
        else:
            frame_keys_by_star = {
                name: self._observationFrameKeys(observations)
                for name, observations in observations_by_star.items()
            }
            target_frame_keys = np.unique(frame_keys_by_star[self.target_name])
            all_frame_keys = np.concatenate(list(frame_keys_by_star.values()))
            unique_frame_keys, frame_observation_counts = np.unique(
                all_frame_keys,
                return_counts=True,
            )
            target_frame_mask = np.isin(unique_frame_keys, target_frame_keys)
            candidate_frame_keys = unique_frame_keys[target_frame_mask]
            candidate_counts = frame_observation_counts[target_frame_mask]

            selected_mask = np.zeros(len(candidate_frame_keys), dtype=bool)
            remaining_observations = int(max_observations)
            for frame_index in np.random.default_rng().permutation(
                len(candidate_frame_keys)
            ):
                frame_count = int(candidate_counts[frame_index])
                if frame_count <= remaining_observations:
                    selected_mask[frame_index] = True
                    remaining_observations -= frame_count
                    if remaining_observations == 0:
                        break

            if not np.any(selected_mask):
                raise ValueError(
                    "No complete observation frame fits the requested observation limit"
                )
            selected_frame_keys = candidate_frame_keys[selected_mask]
            self._sampled_observations = {
                name: observations[
                    np.isin(
                        frame_keys_by_star[name],
                        selected_frame_keys,
                    )
                ]
                for name, observations in observations_by_star.items()
            }
            selected_frame_count = int(np.count_nonzero(selected_mask))

        selected_observations = sum(
            map(len, self._sampled_observations.values())
        )
        self._recordProfileCount("observations_sampled", selected_observations)
        self._recordProfileCount("sampled_frames", selected_frame_count)
        self._recordProfileTime(
            "observation_sampling_seconds",
            time.perf_counter() - started,
        )
        self._frame_dict = None

    @staticmethod
    def _observationFrameKeys(observations):
        keys = np.empty(
            len(observations),
            dtype=[("jd", np.float64), ("station", "U6")],
        )
        keys["jd"] = observations["jd"]
        keys["station"] = observations["station"]
        return keys

    def _resolveTarget(self):
        """Resolve the requested coordinates to a catalogue object.

        With an explicit target name, the catalogue is searched within 0.1
        degrees and that exact result is selected. Otherwise, the search radius
        expands from 0.1 to 10 degrees and the catalogue's first result is
        selected. The resolved name, coordinates, and magnitude are stored on
        the query instance.

        Arguments:
            None

        Return:
            None

        Raises:
            ValueError: If the requested catalogue object is not found within
                the applicable search radius.
        """
        if self._requested_target_name is not None:
            result = self.catalog.queryRaDec(
                self.ra,
                self.dec,
                radius_deg=0.1,
                n_brightest=len(self.catalog.names),
            )[0]
            candidates = [
                candidate
                for candidate in result
                if candidate[0] == self._requested_target_name
            ]
            if not candidates:
                raise ValueError(
                    "Catalogue object {!r} was not found within 0.1 degrees "
                    "of RA={:.6f}, Dec={:.6f}".format(
                        self._requested_target_name,
                        self.ra,
                        self.dec,
                    )
                )
            target = candidates[0]
            self.target_name = target[0]
            self.target_ra = float(target[1])
            self.target_dec = float(target[2])
            self.target_mag = float(target[3])
            return

        candidates = None
        for radius in (0.1, 1.0, 10.0):
            result = self.catalog.queryRaDec(
                self.ra,
                self.dec,
                radius_deg=radius,
                n_brightest=1,
            )[0]
            if result:
                candidates = result
                break

        if not candidates:
            raise ValueError(
                "No catalogue object found near RA={:.6f}, Dec={:.6f}".format(
                    self.ra,
                    self.dec
                )
            )

        name, ra, dec, mag, _, _, _, _ = candidates[0]
        self.target_name = name
        self.target_ra = float(ra)
        self.target_dec = float(dec)
        self.target_mag = float(mag)

    @_profiledQueryMethod
    def setDateRange(self, earliest_jd=None, latest_jd=None):
        """Set inclusive Julian-date limits and invalidate cached frame data.

        Keyword arguments:
            earliest_jd: [float or None] Earliest Julian date to include. If
                omitted, the current lower bound is retained.
            latest_jd: [float or None] Latest Julian date to include. If
                omitted, the current upper bound is retained.

        Return:
            [Query] This query instance, to support method chaining.

        Raises:
            ValueError: If the resulting earliest date is later than the latest.
        """
        if earliest_jd is not None:
            self.earliest_jd = earliest_jd
        if latest_jd is not None:
            self.latest_jd = latest_jd
        if (
            self.earliest_jd is not None
            and self.latest_jd is not None
            and float(self.earliest_jd) > float(self.latest_jd)
        ):
            raise ValueError("earliest_jd must not be greater than latest_jd")
        self._frame_dict = None
        self._sampled_observations = None
        return self

    def _dateMask(self, observations):
        """Build a Boolean mask for observations within the configured dates.

        Arguments:
            observations: [np.ndarray] Structured observations with a ``jd``
                field.

        Return:
            [np.ndarray] Boolean array that is true for included observations.
        """
        mask = np.ones(len(observations), dtype=bool)
        if self.earliest_jd is not None:
            mask &= observations["jd"] >= float(self.earliest_jd)
        if self.latest_jd is not None:
            mask &= observations["jd"] <= float(self.latest_jd)
        return mask

    @staticmethod
    def _observationFileMetadata(filename):
        """Decode the session metadata carried by an observation filename."""
        filename = Path(filename)
        filename_parts = filename.stem.split("_")
        if len(filename_parts) == 9:
            if filename_parts[1] in {"000", "001"}:
                station, schema_version, date_str, time_str, usec_str, cat_mag_str, cat_ra_str, cat_dec_str, scale_str = (
                    filename_parts
                )
            elif filename_parts[0] in {"000", "001"}:
                schema_version, station, date_str, time_str, usec_str, cat_mag_str, cat_ra_str, cat_dec_str, scale_str = (
                    filename_parts
                )
            else:
                raise ValueError(f"Unsupported observation schema version in {filename}")
        elif len(filename_parts) == 8:
            schema_version = "000"
            station, date_str, time_str, usec_str, cat_mag_str, cat_ra_str, cat_dec_str, scale_str = filename_parts
        else:
            raise ValueError(f"Unexpected observation filename format: {filename}")
        session_date = datetime.datetime.strptime(
            f"{date_str}_{time_str}_{usec_str}",
            "%Y%m%d_%H%M%S_%f",
        )
        return {
            "station": station,
            "schema": schema_version,
            "session_start_jd": datetime2JD(session_date),
            "cat_mag": int(cat_mag_str) / 1e6,
            "cat_ra": int(cat_ra_str) / 1e6,
            "cat_dec": int(cat_dec_str) / 1e6,
            "pixel_scale": int(scale_str) / 1000,
        }

    @staticmethod
    def _validateObservationArray(data, metadata, source):
        schema_version = metadata["schema"]
        expected_dtype = np.dtype(np.int16 if schema_version == "000" else np.int32)
        if data.dtype != expected_dtype:
            raise ValueError(
                f"Schema {schema_version} expects {expected_dtype} data, got {data.dtype} in {source}"
            )
        if data.shape == (0,):
            return np.empty((0, 11), dtype=expected_dtype)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        if data.ndim != 2 or data.shape[1] != 11:
            raise ValueError(
                f"Unexpected array shape {data.shape} in {source}"
            )
        return data

    @staticmethod
    def loadObservationFile(filename):
        """Decode an authoritative NumPy session file into structured observations.

        The filename supplies station, session time, catalogue coordinates and
        magnitude; the array contains the 11 encoded measurement columns.

        Raises:
            ValueError: If the filename, array dtype or shape is invalid.
            OSError: If the file cannot be read.
        """
        metadata = Query._observationFileMetadata(filename)
        data = Query._validateObservationArray(
            np.load(filename, allow_pickle=False), metadata, filename
        )
        return Query._decodeObservationArray(data, metadata)

    @staticmethod
    def _decodeObservationArray(data, metadata):
        """Reconstruct observations from encoded rows and session metadata."""
        station = metadata["station"]
        cat_mag = metadata["cat_mag"]
        cat_ra = metadata["cat_ra"]
        cat_dec = metadata["cat_dec"]
        pixel_scale = metadata["pixel_scale"]
        observations = np.empty(len(data), dtype=Query.OBSERVATION_DTYPE)
        if not len(data):
            return observations
        observations["station"] = station
        observations["jd"] = (
            metadata["session_start_jd"] + data[:, 0].astype(np.float64) / 10000.0
        )
        observations["obs_mag"] = cat_mag + data[:, 1] / 100.0
        observations["cat_mag"] = cat_mag
        observations["pixel_scale"] = pixel_scale
        observations["level"] = data[:, 2]
        observations["amplitude"] = data[:, 3]
        observations["fwhm"] = data[:, 4] / 100.0
        observations["background"] = data[:, 5]
        observations["snr"] = data[:, 6] / 100.0
        observations["saturated_count"] = data[:, 7]
        observations["star_count"] = data[:, 8]
        observations["ra_cat"] = cat_ra
        observations["dec_cat"] = cat_dec
        observations["xi"] = data[:, 9]
        observations["eta"] = data[:, 10]
        ra_obs, dec_obs = decodeOffsetGnomonic(
            cat_ra,
            cat_dec,
            observations["xi"],
            observations["eta"],
        )
        observations["ra_obs"] = ra_obs
        observations["dec_obs"] = dec_obs
        return observations

    def _starFiles(self, star_name, stations_list=None):
        """Find archive files for a star, optionally limited to stations.

        Arguments:
            star_name: [str] Catalogue name that identifies the star directory.

        Keyword arguments:
            stations_list: [iterable or None] Station identifiers to search.
                If omitted, all station directories are searched.

        Return:
            [list] Sorted paths to matching ``.npy`` files. An absent star
            directory produces an empty list.
        """
        star_dir = self.archive_path / star_name
        if not star_dir.exists():
            return []

        if stations_list is None:
            return sorted(
                path for path in star_dir.rglob("*.npy")
                if not any(part.startswith(".") for part in path.relative_to(star_dir).parts)
            )

        files = []
        for station_id in stations_list:
            station_dir = star_dir / station_id
            if station_dir.exists():
                files.extend(
                    path for path in station_dir.rglob("*.npy")
                    if not any(part.startswith(".") for part in path.relative_to(station_dir).parts)
                )
        return sorted(files)

    def _getObservations(self, star_name, stations_list=None):
        sampled_observations = getattr(self, "_sampled_observations", None)
        if sampled_observations is not None:
            observations = sampled_observations.get(
                star_name,
                np.empty(0, dtype=self.OBSERVATION_DTYPE),
            )
            if stations_list is not None and len(observations):
                observations = observations[
                    np.isin(observations["station"], list(stations_list))
                ]
            self._recordProfileCount("sampled_observation_cache_hits")
            return observations

        started = time.perf_counter()
        observations = self._loadObservations(star_name, stations_list)
        elapsed = time.perf_counter() - started
        self._recordProfileTime("archive_read_seconds", elapsed)
        self._recordProfileCount("archive_read_calls")
        self._recordProfileCount("observations_loaded", len(observations))

        per_star = self.time_profile.setdefault("archive_read_by_star", {})
        star_profile = per_star.setdefault(
            star_name,
            {"seconds": 0.0, "calls": 0, "observations": 0},
        )
        star_profile["seconds"] += elapsed
        star_profile["calls"] += 1
        star_profile["observations"] += len(observations)
        return observations

    def _loadObservations(self, star_name, stations_list=None):
        """Load and date-filter all available observations for a star.

        Arguments:
            star_name: [str] Catalogue name that identifies the star directory.

        Keyword arguments:
            stations_list: [iterable or None] Optional station identifiers
                restricting which archive directories are read.

        Return:
            [np.ndarray] Concatenated structured observations. If none are
            available, an empty array with ``OBSERVATION_DTYPE`` is returned.
        """
        arrays = []
        star_dir = self.archive_path / star_name
        if not star_dir.exists():
            return np.empty(0, dtype=self.OBSERVATION_DTYPE)

        station_dirs = sorted(
            path
            for path in star_dir.iterdir()
            if path.is_dir()
            and not path.name.startswith(".")
            and (stations_list is None or path.name in stations_list)
        )
        covered_sources = set()
        compact_root = star_dir / ".compacted"
        if compact_root.exists():
            for manifest_path in sorted(compact_root.glob("*/manifest.json")):
                with manifest_path.open("r", encoding="utf-8") as manifest_file:
                    manifest = json.load(manifest_file)
                if manifest.get("format_version") != 3:
                    raise ValueError(
                        f"Unsupported compacted archive format in {manifest_path}; "
                        "rebuild the compacted archive"
                    )

                source_files = manifest.get("source_files")
                chunks = manifest.get("chunks")
                if not isinstance(source_files, list) or not isinstance(chunks, list):
                    raise ValueError(f"Invalid compacted archive manifest: {manifest_path}")
                if any(
                    not isinstance(source_id, str)
                    or Path(source_id).is_absolute()
                    or ".." in Path(source_id).parts
                    or not source_id
                    or len(Path(source_id).parts) < 2
                    or Path(source_id).parts[0].startswith(".")
                    for source_id in source_files
                ):
                    raise ValueError(f"Invalid source path in compacted manifest: {manifest_path}")
                if len(set(source_files)) != len(source_files):
                    raise ValueError(f"Duplicate source in compacted manifest: {manifest_path}")
                manifest_sources = set(source_files)
                chunk_sources_seen = set()
                for chunk in chunks:
                    if not isinstance(chunk, dict):
                        raise ValueError(f"Invalid chunk entry in {manifest_path}")
                    chunk_name = chunk.get("file")
                    if (
                        not isinstance(chunk_name, str)
                        or Path(chunk_name).name != chunk_name
                        or chunk_name in {".", ".."}
                        or not chunk_name.endswith(".npy")
                    ):
                        raise ValueError(f"Invalid compacted chunk path in {manifest_path}")
                    sidecar_name = chunk.get("sidecar")
                    if (
                        not isinstance(sidecar_name, str)
                        or sidecar_name != Path(chunk_name).stem + ".json"
                    ):
                        raise ValueError(f"Invalid compacted sidecar path in {manifest_path}")
                    chunk_path = manifest_path.parent / chunk_name
                    with (manifest_path.parent / sidecar_name).open("r", encoding="utf-8") as sidecar_file:
                        sidecar = json.load(sidecar_file)
                    data = np.load(chunk_path, allow_pickle=False)
                    self._recordProfileCount("compacted_chunks_loaded")
                    chunk_sources = chunk.get("source_files")
                    if (
                        not isinstance(chunk_sources, list)
                        or any(not isinstance(source_id, str) for source_id in chunk_sources)
                        or len(set(chunk_sources)) != len(chunk_sources)
                        or not set(chunk_sources) <= manifest_sources
                        or chunk_sources_seen.intersection(chunk_sources)
                    ):
                        raise ValueError(f"Invalid chunk source list in {manifest_path}")
                    chunk_sources_seen.update(chunk_sources)
                    if (
                        data.dtype != np.dtype(np.int16)
                        or data.ndim != 2
                        or data.shape[1] != 11
                        or type(chunk.get("observation_count")) is not int
                        or chunk["observation_count"] != len(data)
                    ):
                        raise ValueError(f"Invalid compacted chunk array in {chunk_path}")
                    if (
                        not isinstance(sidecar, dict)
                        or sidecar.get("format_version") != 3
                        or not isinstance(sidecar.get("sessions"), list)
                    ):
                        raise ValueError(f"Invalid compacted sidecar for {chunk_path}")
                    sessions = sidecar["sessions"]
                    if len(sessions) != len(chunk_sources):
                        raise ValueError(f"Invalid session count for {chunk_path}")
                    offset = 0
                    for session, source_id in zip(sessions, chunk_sources):
                        if (
                            not isinstance(session, dict)
                            or session.get("source_file") != source_id
                            or type(session.get("start")) is not int
                            or session["start"] != offset
                            or type(session.get("count")) is not int
                            or session["count"] < 0
                            or type(session.get("discarded_count")) is not int
                            or session["discarded_count"] < 0
                            or session["count"] > len(data) - offset
                        ):
                            raise ValueError(f"Invalid session range in {chunk_path}")
                        metadata = session.get("metadata")
                        if metadata != self._observationFileMetadata(source_id):
                            raise ValueError(f"Invalid session metadata in {chunk_path}")
                        end = offset + session["count"]
                        if stations_list is None or metadata["station"] in stations_list:
                            observations = self._decodeObservationArray(data[offset:end], metadata)
                            observations = observations[self._dateMask(observations)]
                            if len(observations):
                                arrays.append(observations)
                        offset = end
                    if offset != len(data):
                        raise ValueError(f"Session ranges do not cover {chunk_path}")
                if chunk_sources_seen != manifest_sources:
                    raise ValueError(f"Manifest sources do not match chunks in {manifest_path}")
                covered_sources.update(source_files)

        for station_dir in station_dirs:
            for filename in sorted(station_dir.rglob("*.npy")):
                relative_parts = filename.relative_to(station_dir).parts
                if any(part.startswith(".") for part in relative_parts):
                    continue
                source_id = (Path(station_dir.name) / filename.relative_to(station_dir)).as_posix()
                if source_id in covered_sources:
                    continue
                observations = self.loadObservationFile(filename)
                self._recordProfileCount("raw_files_loaded")
                observations = observations[self._dateMask(observations)]
                if len(observations):
                    arrays.append(observations)

        if not arrays:
            return np.empty(0, dtype=self.OBSERVATION_DTYPE)

        return np.concatenate(arrays)

    @_profiledQueryMethod
    def _buildFrameDict(self):
        started = time.perf_counter()
        cached = self._frame_dict is not None
        frame_dict = self._buildFrameDictData()
        self._recordProfileTime(
            "frame_assembly_seconds",
            time.perf_counter() - started,
        )
        self._recordProfileCount(
            "frame_assembly_cache_hits" if cached else "frame_assembly_builds"
        )
        self._recordProfileCount("frames_assembled", len(frame_dict))
        return frame_dict

    def _buildFrameDictData(self):
        """Build or return the cached observations grouped by frame and station.

        Frames are grouped by Julian date, then station, with each star's
        photometry and astrometry stored in the innermost mapping. Reference
        data is restricted to stations that observed the target.

        Arguments:
            None

        Return:
            [dict] Mapping of Julian date to station to star data.
        """
        if self._frame_dict is not None:
            return self._frame_dict

        star_names = [self.target_name] + self.reference_names
        target_stations = None
        frame_dict = {}

        for star_name in star_names:
            start_time = time.perf_counter()
            print("Getting observations for star:", star_name)
            if target_stations is None:

                observations = self._getObservations(star_name)
                target_stations = set(str(station) for station in np.unique(observations["station"])) if len(observations) else set()

            else:
                observations = self._getObservations(star_name, target_stations)

            print("Building observation return dictionary for star:", star_name)
            for obs in tqdm.tqdm(observations):
                jd = float(obs["jd"])
                station = str(obs["station"])
                frame_dict.setdefault(jd, {}).setdefault(station, {})[star_name] = {
                    "cat_mag": float(obs["cat_mag"]),
                    "obs_mag": float(obs["obs_mag"]),
                    "residual": float(obs["obs_mag"] - obs["cat_mag"]),
                    "snr": float(obs["snr"]),
                    "fwhm": float(obs["fwhm"]),
                    "pixel_scale": float(obs["pixel_scale"]),
                    "level": int(obs["level"]),
                    "amplitude": int(obs["amplitude"]),
                    "background": int(obs["background"]),
                    "saturated_count": int(obs["saturated_count"]),
                    "star_count": int(obs["star_count"]),
                    "xi": float(obs["xi"]),
                    "eta": float(obs["eta"]),
                    "ra_cat": float(obs["ra_cat"]),
                    "dec_cat": float(obs["dec_cat"]),
                    "ra_obs": float(obs["ra_obs"]),
                    "dec_obs": float(obs["dec_obs"]),
                }
            elapsed = time.perf_counter() - start_time
            print(f"Retrieved {len(observations)} observations for star {star_name} in {elapsed:.3f} seconds")
        self._frame_dict = frame_dict
        return frame_dict

    @_profiledQueryMethod
    def selectReferenceStars(
        self,
        max_mag_difference=1.0,
        min_observations=0,
        radius_deg=10.0,
        n_brightest=100,
        n_references=None,
    ):
        """Select archived comparison stars around the target.

        If ``n_references`` is smaller than the available candidate set, the
        selected catalogue magnitudes are spread as evenly as possible across
        the candidate magnitude range.

        Keyword arguments:
            max_mag_difference: [float] Maximum absolute catalogue magnitude
                difference from the target.
            min_observations: [int] Minimum archived observation count for a
                candidate to be retained.
            radius_deg: [float] Catalogue search radius in degrees.
            n_brightest: [int] Maximum number of brightest catalogue candidates
                to inspect.
            n_references: [int or None] Maximum number of references to select.
                ``None`` retains all eligible candidates.

        Return:
            [list] Selected reference-star catalogue names.

        Raises:
            TypeError: If candidate-count arguments are not integers.
            ValueError: If a radius or count is not positive.
        """
        if not np.isfinite(radius_deg) or radius_deg <= 0:
            raise ValueError("radius_deg must be greater than zero")
        if isinstance(n_brightest, (bool, np.bool_)) or not isinstance(
            n_brightest, (int, np.integer)
        ):
            raise TypeError("n_brightest must be an integer")
        if n_brightest <= 0:
            raise ValueError("n_brightest must be greater than zero")
        if n_references is not None:
            if isinstance(n_references, (bool, np.bool_)) or not isinstance(
                n_references, (int, np.integer)
            ):
                raise TypeError("n_references must be an integer or None")
            if n_references <= 0:
                raise ValueError("n_references must be greater than zero")

        selection_started = time.perf_counter()
        result = self.catalog.queryRaDec(
            self.target_ra,
            self.target_dec,
            radius_deg=radius_deg,
            n_brightest=n_brightest,
        )[0]

        candidates = []
        for name, _, _, mag, _, _, _, _ in result:
            if name == self.target_name:
                continue
            if abs(float(mag) - self.target_mag) > float(max_mag_difference):
                continue

            observations = self._getObservations(name)
            if len(observations) >= int(min_observations):
                candidates.append((name, float(mag)))

        if n_references is not None and len(candidates) > n_references:
            candidates = self._evenlySpacedReferences(candidates, n_references)

        self.reference_names = [name for name, _ in candidates]
        self._frame_dict = None
        self._sampled_observations = None
        self._recordProfileTime(
            "reference_selection_seconds",
            time.perf_counter() - selection_started,
        )
        self._recordProfileCount("reference_stars_selected", len(self.reference_names))
        return self.reference_names

    @staticmethod
    def _evenlySpacedReferences(candidates, count):
        """Choose candidates nearest evenly spaced magnitudes, preserving order.

        Arguments:
            candidates: [list] Pairs of catalogue name and magnitude.
            count: [int] Number of references to select.

        Return:
            [list] Selected name/magnitude pairs ordered by magnitude.
        """
        if count >= len(candidates):
            return list(candidates)

        candidates = sorted(candidates, key=lambda candidate: candidate[1])
        magnitudes = np.asarray([mag for _, mag in candidates], dtype=float)
        if count == 1:
            targets = np.asarray([(magnitudes[0] + magnitudes[-1]) / 2.0])
        else:
            targets = np.linspace(magnitudes[0], magnitudes[-1], count)

        candidate_count = len(candidates)
        costs = np.full((count, candidate_count), np.inf)
        previous = np.full((count, candidate_count), -1, dtype=int)
        costs[0] = (magnitudes - targets[0]) ** 2

        for target_index in range(1, count):
            previous_best_cost = np.inf
            previous_best_index = -1
            last_candidate = candidate_count - (count - target_index)
            for candidate_index in range(target_index, last_candidate + 1):
                prior_index = candidate_index - 1
                if costs[target_index - 1, prior_index] < previous_best_cost:
                    previous_best_cost = costs[target_index - 1, prior_index]
                    previous_best_index = prior_index

                costs[target_index, candidate_index] = (
                    previous_best_cost
                    + (magnitudes[candidate_index] - targets[target_index]) ** 2
                )
                previous[target_index, candidate_index] = previous_best_index

        chosen = [int(np.argmin(costs[-1]))]
        for target_index in range(count - 1, 0, -1):
            chosen.append(int(previous[target_index, chosen[-1]]))
        chosen.reverse()
        return [candidates[index] for index in chosen]

    @_profiledQueryMethod
    def applyReferenceStars(self, reference_names):
        """Set the catalogue names of comparison stars used by this query.

        Arguments:
            reference_names: [iterable] Catalogue names to use as references.

        Return:
            [list] The applied reference names.

        Raises:
            TypeError: If any reference name is not a string.
        """
        names = list(reference_names)
        if any(not isinstance(name, str) for name in names):
            raise TypeError("Reference star names must be strings")
        self.reference_names = names
        self._frame_dict = None
        self._sampled_observations = None
        return names

    @_profiledQueryMethod
    def rawLightCurve(self):
        """Return the target's date-filtered observations ordered by time.

        Arguments:
            None

        Return:
            [np.ndarray] Structured observations for the target in ascending
            Julian-date order.
        """
        observations = self._getObservations(self.target_name)
        if not len(observations):
            return np.empty(0, dtype=observations.dtype)
        order = np.argsort(observations["jd"])
        return observations[order]

    @_profiledQueryMethod
    def referenceLightCurves(self):
        """Return date-filtered observations for each selected reference star.

        Arguments:
            None

        Return:
            [dict] Mapping of reference-star names to structured observation
            arrays ordered by Julian date. References without observations are
            omitted.
        """
        reference_curves = {}
        for star_name in self.reference_names:
            observations = self._getObservations(star_name)
            if len(observations):
                order = np.argsort(observations["jd"])
                reference_curves[star_name] = observations[order]
        return reference_curves

    @_profiledQueryMethod
    def usedReferenceLightCurves(self):
        """Return selected references only at frames used with the target.

        A reference observation is included only when the target and that
        reference were observed by the same station in the same frame.

        Arguments:
            None

        Return:
            [dict] Mapping of used reference-star names to ordered structured
            observation arrays. References with no coincident frames are
            omitted.
        """
        used_frames = {name: set() for name in self.reference_names}
        for jd, stations in self._build_frame_dict().items():
            for station, frame in stations.items():
                if self.target_name not in frame:
                    continue
                for name in self.reference_names:
                    if name in frame:
                        used_frames[name].add((jd, station))

        reference_curves = {}
        for name, frames in used_frames.items():
            if not frames:
                continue
            observations = self._getObservations(name)
            mask = np.fromiter(
                (
                    (float(obs["jd"]), str(obs["station"])) in frames
                    for obs in observations
                ),
                dtype=bool,
                count=len(observations),
            )
            observations = observations[mask]
            if len(observations):
                order = np.argsort(observations["jd"])
                reference_curves[name] = observations[order]
        return reference_curves

    @_profiledQueryMethod
    def metadata(self):
        """Summarize target observations and query parameters.

        Arguments:
            None

        Return:
            [dict] Metadata containing target and reference details, the query
            coordinates and date limits, and the earliest/latest observation
            Julian dates.

        Raises:
            RuntimeError: If there are no target observations in the query.
        """
        frame_dict = self._buildFrameDict()
        metadata = self.getQueryMetadata(frame_dict, self.target_name)

        earliest_jd = None
        latest_jd = None
        jds = []
        for observations in (self._getObservations(self.target_name),):
            if len(observations):
                jds.extend(observations["jd"].tolist())

        if jds:
            earliest_jd = float(np.min(jds))
            latest_jd = float(np.max(jds))

        metadata.update({
            "query": {
                "ra": self.ra,
                "dec": self.dec,
                "earliest_jd": self.earliest_jd,
                "latest_jd": self.latest_jd,
            },
            "earliest_jd": earliest_jd,
            "latest_jd": latest_jd,
        })
        return metadata

    @_profiledQueryMethod
    def differentialLightCurve(self, method="ensemble_mean"):
        """Calculate a differential light curve and record its execution profile.

        Retrieve the latest profile with :meth:`timeProfile`; the existing
        differential result tuple remains unchanged.
        """
        return self._differential_light_curve(method)

    def _differential_light_curve(self, method="ensemble_mean"):
        """Calculate target photometry relative to the selected references.

        Keyword arguments:
            method: [str] Differential strategy: ``ensemble_mean``,
                ``ensemble_median``, ``single_reference``, or
                ``least_squares``.

        Return:
            [tuple] ``single_reference`` and ``least_squares`` return arrays
            of Julian dates and differential magnitudes. Ensemble strategies
            additionally return reference mean, reference scatter, and
            reference count arrays. Empty arrays are returned when there are
            no matching frames.

        Raises:
            ValueError: If the method is unknown or ``single_reference`` does
                not have exactly one applied reference.
        """
        if method not in self._DIFFERENTIAL_METHODS:
            raise ValueError(
                "Unknown differential method {!r}; expected one of {}".format(
                    method,
                    ", ".join(self._DIFFERENTIAL_METHODS)
                )
            )

        frame_dict = self._build_frame_dict()
        calculation_started = time.perf_counter()
        if method == "single_reference":
            if len(self.reference_names) != 1:
                raise ValueError(
                    "single_reference requires exactly one applied reference star"
                )

            reference_name = self.reference_names[0]
            jd_list = []
            differential_list = []
            for jd, stations in frame_dict.items():
                for frame in stations.values():
                    if self.target_name not in frame or reference_name not in frame:
                        continue
                    target = frame[self.target_name]
                    reference = frame[reference_name]
                    jd_list.append(float(jd))
                    differential_list.append(
                        target["residual"] - reference["residual"]
                    )

        elif method == "ensemble_median":
            jd_list = []
            differential_list = []
            reference_mean_list = []
            reference_std_list = []
            reference_count_list = []
            for jd, stations in frame_dict.items():
                for frame in stations.values():
                    if self.target_name not in frame:
                        continue
                    residuals = [
                        data["residual"]
                        for name, data in frame.items()
                        if name in self.reference_names
                    ]
                    if not residuals:
                        continue
                    residuals = np.asarray(residuals)
                    jd_list.append(float(jd))
                    differential_list.append(
                        frame[self.target_name]["residual"]
                        - np.median(residuals)
                    )
                    reference_mean_list.append(float(np.mean(residuals)))
                    reference_std_list.append(float(np.std(residuals)))
                    reference_count_list.append(len(residuals))

            if jd_list:
                order = np.argsort(jd_list)
                result = (
                    np.asarray(jd_list)[order],
                    np.asarray(differential_list)[order],
                    np.asarray(reference_mean_list)[order],
                    np.asarray(reference_std_list)[order],
                    np.asarray(reference_count_list)[order],
                )
            else:
                result = (
                    np.array([]),
                    np.array([]),
                    np.array([]),
                    np.array([]),
                    np.array([], dtype=int),
                )
            self._recordProfileTime(
                "differential_calculation_seconds",
                time.perf_counter() - calculation_started,
            )
            return result

        elif method == "least_squares":
            jd_list = []
            differential_list = []
            for jd, stations in frame_dict.items():
                for frame in stations.values():
                    if self.target_name not in frame:
                        continue

                    reference_data = [
                        frame[name]
                        for name in self.reference_names
                        if name in frame
                    ]
                    if len(reference_data) < 2:
                        continue

                    observed_magnitudes = np.asarray(
                        [data["obs_mag"] for data in reference_data],
                        dtype=float,
                    )
                    catalog_magnitudes = np.asarray(
                        [data["cat_mag"] for data in reference_data],
                        dtype=float,
                    )
                    finite = (
                        np.isfinite(observed_magnitudes)
                        & np.isfinite(catalog_magnitudes)
                    )
                    observed_magnitudes = observed_magnitudes[finite]
                    catalog_magnitudes = catalog_magnitudes[finite]
                    if len(observed_magnitudes) < 2:
                        continue

                    design = np.column_stack(
                        (observed_magnitudes, np.ones(len(observed_magnitudes)))
                    )
                    coefficients, _, rank, _ = np.linalg.lstsq(
                        design, catalog_magnitudes, rcond=None
                    )
                    if rank < 2:
                        continue

                    target = frame[self.target_name]
                    mapped_target_magnitude = (
                        coefficients[0] * target["obs_mag"] + coefficients[1]
                    )
                    differential = mapped_target_magnitude - target["cat_mag"]
                    if not np.isfinite(differential):
                        continue
                    jd_list.append(float(jd))
                    differential_list.append(differential)

            if jd_list:
                order = np.argsort(jd_list)
                result = (
                    np.asarray(jd_list)[order],
                    np.asarray(differential_list)[order],
                )
            else:
                result = (np.array([]), np.array([]))
            self._recordProfileTime(
                "differential_calculation_seconds",
                time.perf_counter() - calculation_started,
            )
            return result

        else:
            result = self.differentialEnsemble(
                frame_dict,
                self.target_name,
                min_references=1 if self.reference_names else 3,
            )
            self._recordProfileTime(
                "differential_calculation_seconds",
                time.perf_counter() - calculation_started,
            )
            return result

        self._recordProfileTime(
            "differential_calculation_seconds",
            time.perf_counter() - calculation_started,
        )
        if jd_list:
            order = np.argsort(jd_list)
            jd_array = np.asarray(jd_list)[order]
            differential_array = np.asarray(differential_list)[order]
            return jd_array, differential_array
        return np.array([]), np.array([])

    @_profiledQueryMethod
    def phaseFold(self, period_days, epoch=None, n_periods=1):
        """Phase-fold the target's raw light curve.

        Arguments:
            period_days: [float] Folding period in days.

        Keyword arguments:
            epoch: [float or None] Reference Julian date for phase zero. If
                omitted, the earliest observation is used.
            n_periods: [int] Number of distinct periods in the folded interval.
                One retains the three-cycle display.

        Return:
            [tuple] Phase values in units of the original period, matching
            magnitudes, and the epoch used.

        Raises:
            RuntimeError: If the light curve is empty.
            ValueError: If the period is not positive.
        """
        return self._phase_fold_query(period_days, epoch, n_periods=n_periods)

    def _phase_fold_query(self, period_days, epoch=None, method=None, n_periods=1):
        """Phase-fold raw or differential photometry using the selected method.

        Arguments:
            period_days: [float] Folding period in days.

        Keyword arguments:
            epoch: [float or None] Reference Julian date for phase zero.
            method: [str or None] Differential method; ``None`` selects the raw
                target light curve.
            n_periods: [int] Number of distinct periods in the folded interval.

        Return:
            [tuple] Phase values, magnitudes, and the epoch used.

        Raises:
            RuntimeError: If no observations are available.
            ValueError: If the period is not positive.
        """
        if method is None:
            observations = self.rawLightCurve()
            jd = observations["jd"]
            magnitude = observations["obs_mag"]
        else:
            differential = self.differentialLightCurve(method=method)
            jd, magnitude = differential[:2]
        if not len(jd):
            raise RuntimeError("No observations available to phase fold")
        return self._phase_fold_data(jd, magnitude, period_days, epoch, n_periods)

    @_profiledQueryMethod
    def phaseFoldDifferential(self, period_days, method="ensemble_mean", epoch=None, n_periods=1):
        """Phase-fold the differential light curve.

        Arguments:
            period_days: [float] Folding period in days.

        Keyword arguments:
            method: [str] Differential strategy passed to
                ``differentialLightCurve``.
            epoch: [float or None] Reference Julian date for phase zero. If
                omitted, the earliest differential observation is used.
            n_periods: [int] Number of distinct periods in the folded interval.
                One retains the three-cycle display.

        Return:
            [tuple] Phase values, differential magnitudes, and the epoch used.

        Raises:
            RuntimeError: If no differential observations are available.
            ValueError: If the period is not positive or the method is invalid.
        """
        return self._phase_fold_query(period_days, epoch, method=method, n_periods=n_periods)

    @staticmethod
    def _validate_n_periods(n_periods):
        if (
            isinstance(n_periods, bool)
            or not isinstance(n_periods, (int, np.integer))
            or n_periods < 1
        ):
            raise ValueError("n_periods must be a positive integer")

    @staticmethod
    def _phase_fold_data(jd, mag, period_days, epoch=None, n_periods=1):
        """Compute wrapped phases, repeating a single period over three cycles.

        Arguments:
            jd: [array-like] Observation Julian dates.
            mag: [array-like] Magnitudes corresponding to ``jd``.
            period_days: [float] Folding period in days.

        Keyword arguments:
            epoch: [float or None] Reference Julian date. Defaults to the
                earliest input date.
            n_periods: [int] Number of distinct periods to fold together.

        Return:
            [tuple] Phase array, matching magnitudes, and epoch. For one period,
            observations are repeated over three cycles.

        Raises:
            ValueError: If there are no observations or the period is not
                positive.
        """
        jd = np.asarray(jd)
        mag = np.asarray(mag)
        if not len(jd):
            raise ValueError("Cannot phase fold an empty light curve")
        if period_days <= 0:
            raise ValueError("period_days must be greater than zero")
        Query._validate_n_periods(n_periods)
        if epoch is None:
            epoch = np.min(jd)

        if n_periods != 1:
            phase = ((jd - epoch) / period_days + n_periods / 2.0) % n_periods
            return phase - n_periods / 2.0, mag, epoch

        phase = ((jd - epoch) / period_days) % 1.0
        phase[phase > 0.5] -= 1.0
        return (
            np.concatenate((phase - 1.0, phase, phase + 1.0)),
            np.tile(mag, 3),
            epoch,
        )

    @staticmethod
    def differentialEnsemble(frame_dict, target_name, min_references=3):
        """Calculate a mean-reference differential curve from frame data.

        Arguments:
            frame_dict: [dict] Frame/station/star mapping returned by
                ``_build_frame_dict``.
            target_name: [str] Catalogue name of the target star.

        Keyword arguments:
            min_references: [int] Minimum number of comparison-star residuals
                required to include a frame.

        Return:
            [tuple] Sorted arrays of Julian dates, target differential
            magnitudes, mean reference residuals, reference standard deviations,
            and the number of references per frame.
        """
        jd_list = []
        differential_list = []
        reference_mean_list = []
        reference_std_list = []
        reference_count_list = []

        for jd, stations in frame_dict.items():
            for frame in stations.values():
                if target_name not in frame:
                    continue
                reference_residuals = [
                    star_data["residual"]
                    for star_name, star_data in frame.items()
                    if star_name != target_name
                ]
                if len(reference_residuals) < min_references:
                    continue

                reference_residuals = np.asarray(reference_residuals)
                reference_mean = np.mean(reference_residuals)
                jd_list.append(float(jd))
                differential_list.append(
                    frame[target_name]["residual"] - reference_mean
                )
                reference_mean_list.append(reference_mean)
                reference_std_list.append(np.std(reference_residuals))
                reference_count_list.append(len(reference_residuals))

        order = np.argsort(jd_list)
        return (
            np.asarray(jd_list)[order],
            np.asarray(differential_list)[order],
            np.asarray(reference_mean_list)[order],
            np.asarray(reference_std_list)[order],
            np.asarray(reference_count_list)[order],
        )

    @staticmethod
    def getQueryMetadata(frame_dict, target_name):
        """Summarize target and reference data present in grouped frames.

        Arguments:
            frame_dict: [dict] Frame/station/star mapping returned by
                ``_build_frame_dict``.
            target_name: [str] Catalogue name of the target star.

        Return:
            [dict] Target catalogue coordinates and magnitude, observation
            count, and sorted names/count of stars observed alongside it.

        Raises:
            RuntimeError: If the target does not occur in any frame.
        """
        cat_mag = None
        ra_cat = None
        dec_cat = None
        observation_count = 0
        reference_stars = set()

        for stations in frame_dict.values():
            for frame in stations.values():
                if target_name not in frame:
                    continue
                observation_count += 1
                target = frame[target_name]
                if cat_mag is None:
                    cat_mag = target["cat_mag"]
                    ra_cat = target["ra_cat"]
                    dec_cat = target["dec_cat"]
                reference_stars.update(
                    star_name for star_name in frame if star_name != target_name
                )

        if cat_mag is None:
            raise RuntimeError(f"Could not find {target_name}")

        return {
            "target_name": target_name,
            "target_ra": ra_cat,
            "target_dec": dec_cat,
            "target_mag": cat_mag,
            "observation_count": observation_count,
            "reference_count": len(reference_stars),
            "reference_stars": sorted(reference_stars),
        }

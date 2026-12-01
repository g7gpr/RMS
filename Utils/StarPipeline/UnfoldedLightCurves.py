"""Write per-star, ensemble-calibrated unfolded light curves.

The archive's raw session files are read but never modified. Output files
contain integer Julian-date seconds and magnitudes in units of 1e-4 mag.
"""

import argparse
import datetime
import fcntl
import os
import tempfile
from pathlib import Path

import numpy as np

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable


_DEFAULT_ARCHIVE_ROOT = Path("/archive/lightcurves/data/stars/star")
_OUTPUT_DTYPE = np.dtype([("jd", "<i8"), ("magnitude", "<i4")])
_MAGNITUDE_SCALE = 10_000
_SECONDS_PER_DAY = 86_400
_REFERENCE_RADIUS_DEG = 10.0


def _session_key(filename):
    """Return the date/time fields identifying a session in an archive name."""
    parts = filename.stem.split("_")
    if len(parts) == 9:
        if parts[1] in {"000", "001"} or parts[0] in {"000", "001"}:
            return tuple(parts[2:5])
    elif len(parts) == 8:
        return tuple(parts[1:4])
    raise ValueError(f"Unsupported observation filename: {filename}")


def _catalog_metadata(filename):
    """Read catalogue magnitude and coordinates encoded in an archive name."""
    parts = filename.stem.split("_")
    if len(parts) == 9:
        if parts[1] in {"000", "001"} or parts[0] in {"000", "001"}:
            magnitude_index = 5
        else:
            raise ValueError(f"Unsupported observation filename: {filename}")
    elif len(parts) == 8:
        magnitude_index = 4
    else:
        raise ValueError(f"Unexpected observation filename format: {filename}")

    return (
        int(parts[magnitude_index]) / 1e6,
        int(parts[magnitude_index + 1]) / 1e6,
        int(parts[magnitude_index + 2]) / 1e6,
    )


def _within_radius(ra, dec, target_ra, target_dec, radius_deg):
    """Return whether two sky positions are within an angular radius."""
    ra1, dec1, ra2, dec2 = np.radians([ra, dec, target_ra, target_dec])
    delta_ra = (ra2 - ra1 + np.pi) % (2 * np.pi) - np.pi
    delta_dec = dec2 - dec1
    haversine = (
        np.sin(delta_dec / 2) ** 2
        + np.cos(dec1) * np.cos(dec2) * np.sin(delta_ra / 2) ** 2
    )
    separation = 2 * np.arcsin(np.sqrt(np.clip(haversine, 0.0, 1.0)))
    return separation <= np.radians(radius_deg)


def _encode_observation(jd, magnitude):
    """Encode JD to the nearest second and magnitude to 1e-4 mag."""
    jd_seconds = int(round(float(jd) * _SECONDS_PER_DAY))
    magnitude_scaled = int(round(float(magnitude) * _MAGNITUDE_SCALE))
    limits = np.iinfo(_OUTPUT_DTYPE["magnitude"])
    if not limits.min <= magnitude_scaled <= limits.max:
        raise OverflowError(
            f"Magnitude {magnitude} is outside the int32 output range"
        )
    return jd_seconds, magnitude_scaled


def _write_observations(filename, observations):
    """Atomically replace a star's output with its complete encoded series."""
    observations = np.asarray(observations, dtype=_OUTPUT_DTYPE)
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    lock_path = filename.with_suffix(filename.suffix + ".lock")
    with lock_path.open("a+b") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w+b",
                dir=filename.parent,
                prefix=f".{filename.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                np.save(temporary_file, observations, allow_pickle=False)
                temporary_file.flush()
                os.fsync(temporary_file.fileno())
            os.replace(str(temporary_path), str(filename))
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
    return len(observations)


def _process_star_session(target_name, target_entry, session_files):
    from Utils.StarPipeline.Query import Query

    target_ra, target_dec = target_entry[3], target_entry[4]
    reference_files = [
        entry
        for entry in session_files
        if entry[0] == target_name
        or _within_radius(
            entry[3],
            entry[4],
            target_ra,
            target_dec,
            _REFERENCE_RADIUS_DEG,
        )
    ]
    frames = {}
    for star_name, filename, _, _, _ in reference_files:
        observations = Query.loadObservationFile(filename)
        for observation in observations:
            jd = float(observation["jd"])
            frames.setdefault(jd, {})[star_name] = {
                "obs_mag": float(observation["obs_mag"]),
                "cat_mag": float(observation["cat_mag"]),
            }

    rows_by_star = {}
    for jd, frame in frames.items():
        magnitude = _calibrate_target_frame(frame, target_name)
        if magnitude is not None:
            rows_by_star.setdefault(target_name, []).append(
                _encode_observation(jd, magnitude)
            )

    return np.asarray(rows_by_star.get(target_name, []), dtype=_OUTPUT_DTYPE)


def _calibrate_target_frame(frame, target_name):
    """Calibrate one star using the mean residual of its frame references."""
    observation = frame.get(target_name)
    if observation is None:
        return None
    try:
        obs_mag = float(observation["obs_mag"])
        cat_mag = float(observation["cat_mag"])
    except (KeyError, TypeError, ValueError):
        return None
    if not np.isfinite(obs_mag) or not np.isfinite(cat_mag):
        return None

    residuals = []
    for reference_name, reference in frame.items():
        if reference_name == target_name:
            continue
        try:
            residual = float(reference["obs_mag"]) - float(reference["cat_mag"])
        except (KeyError, TypeError, ValueError):
            continue
        if np.isfinite(residual):
            residuals.append(residual)
    if not residuals:
        return None
    return obs_mag - float(np.mean(residuals))


def processArchive(archive_root, output_dir=None):
    """Create or extend unfolded light curves for all stars in an archive.

    Observation files are grouped by station and session so that only stars
    observed in the same station/frame contribute to an ensemble calibration.
    Outputs are rebuilt from the authoritative observation files on each run,
    preserving separate observations even when their encoded values coincide.
    """
    archive_root = Path(archive_root).expanduser().resolve()
    if not archive_root.is_dir():
        raise NotADirectoryError(f"Light-curve archive root does not exist: {archive_root}")
    if output_dir is None:
        output_dir = archive_root.parent / "unfolded"
    output_dir = Path(output_dir).expanduser().resolve()
    if os.path.commonpath((str(archive_root), str(output_dir))) == str(archive_root):
        raise ValueError("Output directory must be outside the observation archive")

    sessions = {}
    sessions_by_star = {}
    star_dirs = sorted(
        path
        for path in archive_root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    print("Stage 1 of 2: Indexing observations by station and session")
    for star_dir in tqdm(star_dirs, desc="Indexing stars"):
        station_dirs = sorted(
            path
            for path in star_dir.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )
        for station_dir in station_dirs:
            for filename in sorted(station_dir.rglob("*.npy")):
                if any(
                    part.startswith(".")
                    for part in filename.relative_to(station_dir).parts
                ):
                    continue
                session = _session_key(filename)
                magnitude, ra, dec = _catalog_metadata(filename)
                session_entry = (star_dir.name, filename, magnitude, ra, dec)
                sessions.setdefault((station_dir.name, session), []).append(session_entry)
                sessions_by_star.setdefault(star_dir.name, []).append(
                    (station_dir.name, session, session_entry)
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    total_observations = 0
    print("Stage 2 of 2: Calibrating and writing each star")
    for star_dir in tqdm(star_dirs, desc="Processing stars"):
        rows = []
        star_sessions = sorted(sessions_by_star.get(star_dir.name, []))
        for station, session, target_entry in star_sessions:
            datetime.datetime.strptime(
                "_".join(session),
                "%Y%m%d_%H%M%S_%f",
            )
            session_files = sessions[(station, session)]
            observations = _process_star_session(
                star_dir.name,
                target_entry,
                session_files,
            )
            if len(observations):
                rows.append(observations)

        observations = (
            np.concatenate(rows) if rows else np.empty(0, dtype=_OUTPUT_DTYPE)
        )
        output_path = output_dir / star_dir.name / "unfolded.npy"
        total_observations += _write_observations(output_path, observations)
    return total_observations


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive-root",
        default=str(_DEFAULT_ARCHIVE_ROOT),
        help="Per-star light-curve archive root",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output root (default: sibling 'unfolded' directory)",
    )
    args = parser.parse_args(argv)
    added = processArchive(args.archive_root, output_dir=args.output_dir)
    print(f"Wrote {added} unfolded observations")


if __name__ == "__main__":
    main()

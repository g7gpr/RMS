"""Write per-star, ensemble-calibrated unfolded light curves.

The archive's raw session files are read but never modified. Output files
contain integer Julian-date seconds and magnitudes in units of 1e-4 mag.
"""

import argparse
import datetime
import fcntl
import hashlib
import os
import tqdm
import tempfile

from pathlib import Path


import numpy as np


_DEFAULT_ARCHIVE_ROOT = Path("/archive/lightcurves/data/stars/star")
_OUTPUT_DTYPE = np.dtype([("jd", "<i8"), ("magnitude", "<i4")])
_MAGNITUDE_SCALE = 10_000
_SECONDS_PER_DAY = 86_400


def _session_key(filename):
    """Return the date/time fields identifying a session in an archive name."""
    parts = filename.stem.split("_")
    if len(parts) == 9:
        if parts[1] in {"000", "001"} or parts[0] in {"000", "001"}:
            return tuple(parts[2:5])
    elif len(parts) == 8:
        return tuple(parts[1:4])
    raise ValueError(f"Unsupported observation filename: {filename}")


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


def _calibrate_frame(frame):
    """Return each star's magnitude after subtracting the mean reference residual.

    Every other star in the same station and frame is used as a reference.
    Frames with fewer than one usable reference are not calibratable.
    """
    calibrated = {}
    for star_name, observation in frame.items():
        try:
            obs_mag = float(observation["obs_mag"])
            cat_mag = float(observation["cat_mag"])
        except (KeyError, TypeError, ValueError):
            continue
        if not np.isfinite(obs_mag) or not np.isfinite(cat_mag):
            continue

        reference_residuals = []
        for reference_name, reference in frame.items():
            if reference_name == star_name:
                continue
            try:
                residual = float(reference["obs_mag"]) - float(reference["cat_mag"])
            except (KeyError, TypeError, ValueError):
                continue
            if np.isfinite(residual):
                reference_residuals.append(residual)

        if reference_residuals:
            calibrated[star_name] = obs_mag - float(np.mean(reference_residuals))
    return calibrated


def _write_observations(filename, observations):
    """Atomically replace a star's output with its complete encoded series."""
    observations = np.asarray(observations, dtype=_OUTPUT_DTYPE)
    if not len(observations):
        return 0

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


def _process_session(session_files):
    from Utils.StarPipeline.Query import Query

    frames = {}
    for star_name, filename in session_files:
        observations = Query.loadObservationFile(filename)
        for observation in observations:
            jd = float(observation["jd"])
            frames.setdefault(jd, {})[star_name] = {
                "obs_mag": float(observation["obs_mag"]),
                "cat_mag": float(observation["cat_mag"]),
            }

    rows_by_star = {}
    for jd, frame in frames.items():
        for star_name, magnitude in _calibrate_frame(frame).items():
            rows_by_star.setdefault(star_name, []).append(
                _encode_observation(jd, magnitude)
            )

    return {
        star_name: np.asarray(rows, dtype=_OUTPUT_DTYPE)
        for star_name, rows in rows_by_star.items()
    }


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
    star_dirs = sorted(
        path
        for path in archive_root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    print("Stage 1 of 3: Grouping observations by station and session")
    for star_dir in tqdm.tqdm(star_dirs):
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
                sessions.setdefault((station_dir.name, session), []).append(
                    (star_dir.name, filename)
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    staged_counts = {}
    staged_paths = {}
    with tempfile.TemporaryDirectory(
        prefix=".unfolded-build-",
        dir=output_dir,
    ) as staging_dir:
        print("Stage 2 of 3: Calibrating and staging per-star observations")
        for (_, session), session_files in tqdm.tqdm(sorted(sessions.items())):
            datetime.datetime.strptime(
                "_".join(session),
                "%Y%m%d_%H%M%S_%f",
            )
            for star_name, observations in _process_session(session_files).items():
                staged_path = staged_paths.get(star_name)
                if staged_path is None:
                    safe_name = hashlib.sha256(star_name.encode("utf-8")).hexdigest()
                    staged_path = Path(staging_dir) / f"{safe_name}.bin"
                    staged_paths[star_name] = staged_path
                    staged_counts[star_name] = 0
                with staged_path.open("ab") as staged_file:
                    observations.tofile(staged_file)
                staged_counts[star_name] += len(observations)

        total_observations = 0
        print("Stage 3 of 3: Writing unfolded observations")
        for star_name, count in tqdm.tqdm(staged_counts.items()):
            observations = np.fromfile(staged_paths[star_name], dtype=_OUTPUT_DTYPE)
            if len(observations) != count:
                raise IOError(
                    f"Staged observation count mismatch for {star_name}: "
                    f"expected {count}, read {len(observations)}"
                )
            output_path = output_dir / star_name / "unfolded.npy"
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

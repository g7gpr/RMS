"""Incrementally compact per-session StarPipeline data across stations.

Raw session files remain authoritative and are never removed. Compacted chunks
and their manifests are published atomically so queries can safely read both
compacted and not-yet-compacted observations. Individual observations with
values outside the int16 range are excluded from compacted chunks.
"""

import argparse
import datetime
import fcntl
import json
import logging
import os
import tempfile
import uuid
import tqdm

from pathlib import Path

import numpy as np

from RMS.Astrometry.Conversions import datetime2JD


_LOG = logging.getLogger(__name__)
_FORMAT_VERSION = 3
_COMPACTION_DIR = ".compacted"
_OBSERVATION_COLUMNS = (
    "session_jd_offset", "magnitude_residual", "level", "amplitude", "fwhm",
    "background", "snr", "saturated_count", "star_count", "xi", "eta",
)


def _session_metadata(filename):
    parts = filename.stem.split("_")
    if len(parts) == 9:
        if parts[1] in {"000", "001"}:
            date_str, time_str, usec_str = parts[2:5]
        elif parts[0] in {"000", "001"}:
            date_str, time_str, usec_str = parts[2:5]
        else:
            raise ValueError(f"Unsupported observation filename: {filename}")
    elif len(parts) == 8:
        date_str, time_str, usec_str = parts[1:4]
    else:
        raise ValueError(f"Unexpected observation filename format: {filename}")

    session_date = datetime.datetime.strptime(
        f"{date_str}_{time_str}_{usec_str}",
        "%Y%m%d_%H%M%S_%f",
    )
    return session_date.year, datetime2JD(session_date)


def _atomic_write_json(filename, data):
    filename.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=filename.parent,
            prefix=f".{filename.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(data, temporary_file, separators=(",", ":"), sort_keys=True, indent=4)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(str(temporary_path), str(filename))
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _atomic_write_chunk(filename, observations):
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


def _read_manifest(manifest_path):
    if not manifest_path.exists():
        return {
            "format_version": _FORMAT_VERSION,
            "source_files": [],
            "chunks": [],
        }
    with manifest_path.open("r", encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    if (
        manifest.get("format_version") != _FORMAT_VERSION
        or not isinstance(manifest.get("source_files"), list)
        or not isinstance(manifest.get("chunks"), list)
    ):
        raise ValueError(f"Unsupported or invalid compaction manifest: {manifest_path}")
    return manifest


def _safe_source_id(path, station_dir):
    relative = path.relative_to(station_dir)
    if any(part.startswith(".") for part in relative.parts):
        return None
    return (Path(station_dir.name) / relative).as_posix()


def _compact_year(star_dir, year, source_files, min_new_files, dry_run, force):
    compact_dir = star_dir / _COMPACTION_DIR / str(year)
    manifest_path = compact_dir / "manifest.json"
    if dry_run:
        manifest = _read_manifest(manifest_path) if not force else {"source_files": [], "chunks": []}
        completed_sources = set(manifest["source_files"])
        pending = [
            (source_id, path)
            for source_id, path in source_files
            if source_id not in completed_sources
        ]
        if not pending or (manifest["chunks"] and len(pending) < min_new_files):
            return 0
        _LOG.info(
            "%s/%s: would compact %d session files",
            star_dir.name,
            year,
            len(pending),
        )
        return len(pending)

    compact_dir.mkdir(parents=True, exist_ok=True)
    lock_path = compact_dir / "manifest.lock"
    with lock_path.open("a+b") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        manifest = _read_manifest(manifest_path) if not force else {
            "format_version": _FORMAT_VERSION,
            "source_files": [],
            "chunks": [],
        }
        completed_sources = set(manifest["source_files"])
        pending = [
            (source_id, path)
            for source_id, path in source_files
            if source_id not in completed_sources
        ]

        if not pending or (manifest["chunks"] and len(pending) < min_new_files):
            return 0

        from Utils.StarPipeline.Query import Query

        observation_arrays = []
        sessions = []
        start = 0
        limits = np.iinfo(np.int16)
        for source_id, source_path in pending:
            metadata = Query._observationFileMetadata(source_path)
            data = Query._validateObservationArray(
                np.load(source_path, allow_pickle=False), metadata, source_path
            )
            discarded = 0
            if data.dtype == np.dtype(np.int32):
                fits = np.all((data >= limits.min) & (data <= limits.max), axis=1)
                discarded = int(np.count_nonzero(~fits))
                if discarded:
                    _LOG.warning(
                        "%s: discarded %d of %d observations outside int16 range",
                        source_path, discarded, len(data),
                    )
                    for row_index in np.flatnonzero(~fits):
                        row = data[row_index]
                        fields = ", ".join(
                            "{}={}{}".format(
                                name, int(value),
                                " [OUT OF RANGE]" if value < limits.min or value > limits.max else "",
                            )
                            for name, value in zip(_OBSERVATION_COLUMNS, row)
                        )
                        _LOG.warning(
                            "%s: discarded observation row %d (zero-based; encoded values): %s",
                            source_path, row_index, fields,
                        )
                data = data[fits].astype(np.int16)
            observation_arrays.append(data)
            sessions.append({
                "source_file": source_id,
                "start": start,
                "count": len(data),
                "discarded_count": discarded,
                "metadata": metadata,
            })
            start += len(data)

        observations = (
            np.concatenate(observation_arrays)
            if observation_arrays
            else np.empty((0, 11), dtype=np.int16)
        )

        chunk_stem = f"chunk_{uuid.uuid4().hex}"
        chunk_name = f"{chunk_stem}.npy"
        sidecar_name = f"{chunk_stem}.json"
        _atomic_write_chunk(compact_dir / chunk_name, observations)
        _atomic_write_json(compact_dir / sidecar_name, {
            "format_version": _FORMAT_VERSION,
            "sessions": sessions,
        })
        manifest["format_version"] = _FORMAT_VERSION
        manifest["source_files"] = sorted(completed_sources | {source_id for source_id, _ in pending})
        manifest["chunks"].append({
            "file": chunk_name,
            "sidecar": sidecar_name,
            "source_files": [source_id for source_id, _ in pending],
            "observation_count": len(observations),
        })
        manifest["year"] = year
        _atomic_write_json(manifest_path, manifest)


        return len(pending)


def compactArchive(archive_root, min_new_files=10, dry_run=False, force=False, star=None):
    """Compact new source files by star and session-start year.

    The first compaction for a year includes all available source sessions.
    Later compactions run when at least ``min_new_files`` un-compacted sessions
    are available across all stations observing that star. Smaller pending
    sets remain readable as raw files. Rows with values outside the int16 range
    are discarded from the compacted output, not from the source files.
    With ``force``, rebuild each star/year with available raw sessions, ignoring
    the existing manifest and threshold. Superseded chunks are retained for readers.

    Keyword arguments:
        star: [str or None] Exact archive directory name of one star, or None
            to compact every star.
    """
    archive_root = Path(archive_root).expanduser()
    if not archive_root.is_dir():
        raise NotADirectoryError(f"Light-curve archive root does not exist: {archive_root}")
    if isinstance(min_new_files, bool) or not isinstance(min_new_files, int) or min_new_files < 1:
        raise ValueError("min_new_files must be a positive integer")

    if star is None:
        star_dirs = sorted(path for path in archive_root.iterdir() if path.is_dir() and not path.name.startswith("."))
    else:
        if (not isinstance(star, str) or not star or star.startswith(".")
                or "/" in star or "\x00" in star):
            raise ValueError("star must be an exact, non-hidden archive directory name")
        star_dir = archive_root / star
        if not star_dir.is_dir():
            raise FileNotFoundError(f"Star directory not found in archive: {star}")
        star_dirs = [star_dir]

    compacted_files = 0
    compaction_start_time = datetime.datetime.now(tz=datetime.timezone.utc)
    for i, star_dir in enumerate(star_dirs):
        if i > 0:

            elapsed = datetime.datetime.now(tz=datetime.timezone.utc) - compaction_start_time
            time_per_star = elapsed / i
            remaining_stars = len(star_dirs) - i
            forecasted_completion = datetime.datetime.now(tz=datetime.timezone.utc) + (time_per_star * remaining_stars)
            _LOG.info(
                f"Starting {star_dir.name} Completed {i}/{len(star_dirs)} forecasted completion time {forecasted_completion}")

        station_dirs = sorted(
            path
            for path in star_dir.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )
        by_year = {}
        for station_dir in station_dirs:
            for filename in station_dir.rglob("*.npy"):
                source_id = _safe_source_id(filename, station_dir)
                if source_id is None:
                    continue
                year, _ = _session_metadata(filename)
                by_year.setdefault(year, []).append((source_id, filename))
        for year, source_files in tqdm.tqdm(sorted(by_year.items()), desc=f"Processing source files for {star_dir.name}"):
            compacted_files += _compact_year(
                star_dir,
                year,
                sorted(source_files),
                min_new_files,
                dry_run,
                force,
            )

    return compacted_files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive-root",
        default="/archive/lightcurves/data/stars/star",
        help="Per-star light-curve archive root",
    )
    parser.add_argument(
        "--min-new-files",
        type=int,
        default=10,
        help="Minimum new session files per star/year before adding a chunk",
    )
    parser.add_argument(
        "--star",
        help="Compact only this exact star directory name (quote names containing spaces)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report compaction work without reading or writing observation arrays",
    )
    parser.add_argument(
        "-f", "--force",
        action="store_true",
        help="Rebuild compacted files from all available raw sessions, ignoring existing manifests",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    compacted_files = compactArchive(
        args.archive_root,
        min_new_files=args.min_new_files,
        dry_run=args.dry_run,
        force=args.force,
        star=args.star,
    )
    _LOG.info("%d source session files selected for compaction", compacted_files)


if __name__ == "__main__":
    main()

"""Persistent, atomically published sky index and light-curve cache."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


DEFAULT_CACHE_DIR = "/archive/lightcurves/plots/webapp/sky-cache"
CACHE_VERSION = 1


def curvePath(cache_dir, name):
    """ Get the cache path for a catalogue star.

    Arguments:
        cache_dir: [str or Path] Sky cache root.
        name: [str] Catalogue star name.

    Return:
        [Path] Curve JSON path.
    """
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()
    return Path(cache_dir).expanduser() / "curves" / digest[:2] / (digest + ".json")


def readJson(path):
    """ Read a JSON document.

    Arguments:
        path: [str or Path] JSON file path.

    Return:
        Parsed JSON value.
    """
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def writeJson(path, data):
    """ Atomically publish a JSON document.

    Arguments:
        path: [str or Path] Destination path.
        data: JSON-serializable value to publish.

    Return:
        None
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".sky-", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            json.dump(data, file, allow_nan=False, separators=(",", ":"))
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def readIndex(cache_dir, archive_path):
    """ Read and validate the sky index for an archive.

    Arguments:
        cache_dir: [str or Path] Sky cache root.
        archive_path: [str or Path] Configured observation archive.

    Return:
        [dict] Validated sky index.
    """
    index = readJson(Path(cache_dir).expanduser() / "index.json")
    if index.get("version") != CACHE_VERSION or index.get("archive") != str(Path(archive_path).expanduser().resolve()):
        raise ValueError("Sky cache is incompatible with the configured archive; run the sky worker")
    return index


def readCurve(cache_dir, name):
    """ Read and validate a cached star curve.

    Arguments:
        cache_dir: [str or Path] Sky cache root.
        name: [str] Catalogue star name.

    Return:
        [dict] Validated curve cache entry.
    """
    entry = readJson(curvePath(cache_dir, name))
    if entry.get("version") != CACHE_VERSION or entry.get("name") != name:
        raise ValueError("Invalid sky light-curve cache entry")
    return entry

"""Persistent, atomically published sky index and light-curve cache."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


DEFAULT_CACHE_DIR = "/archive/lightcurves/plots/webapp/sky-cache"
CACHE_VERSION = 1


def curve_path(cache_dir, name):
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()
    return Path(cache_dir).expanduser() / "curves" / digest[:2] / (digest + ".json")


def read_json(path):
    with Path(path).open(encoding="utf-8") as file:
        return json.load(file)


def write_json(path, data):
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


def read_index(cache_dir, archive_path):
    index = read_json(Path(cache_dir).expanduser() / "index.json")
    if index.get("version") != CACHE_VERSION or index.get("archive") != str(Path(archive_path).expanduser().resolve()):
        raise ValueError("Sky cache is incompatible with the configured archive; run the sky worker")
    return index


def read_curve(cache_dir, name):
    entry = read_json(curve_path(cache_dir, name))
    if entry.get("version") != CACHE_VERSION or entry.get("name") != name:
        raise ValueError("Invalid sky light-curve cache entry")
    return entry

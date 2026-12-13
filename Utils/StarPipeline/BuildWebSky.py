"""Continuously precompute the web sky explorer's light curves."""

import argparse
import fcntl
import hashlib
import json
import logging
import os
import time
import datetime

from pathlib import Path

import RMS.ConfigReader as cr
from RMS.Formats.StarCatalogQueries import Catalog
from Tests.test_AltAzTransforms import test_xy_enu_round_trip
from Utils.StarPipeline.Dispatcher import LIGHT_CURVE_TEMPLATE_PATH
from Utils.StarPipeline.Query import Query
from Utils.StarPipeline.WebApp import _load_variable_stars
from Utils.StarPipeline.WebSky import FOLDED_PERIODS, _reference_candidates, binned_light_curve, sky_stars
from Utils.StarPipeline.WebSkyCache import (
    CACHE_VERSION, DEFAULT_CACHE_DIR, curve_path, read_curve, write_json,
)


log = logging.getLogger(__name__)
SIGNATURE_VERSION = 2


def _star_fingerprint(star_dir):
    """Fingerprint raw sessions and compaction files without reading their contents."""
    if not star_dir.is_dir():
        raise FileNotFoundError("Archived star directory missing: {}".format(star_dir))
    digest = hashlib.sha256()

    def fail(error):
        raise error

    for root, dirs, files in os.walk(star_dir, onerror=fail):
        relative = Path(root).relative_to(star_dir)
        dirs[:] = sorted(name for name in dirs if not name.startswith(".")
                         or (relative == Path(".") and name == ".compacted"))
        for name in sorted(files):
            if name.startswith(".") or name == "manifest.lock":
                continue
            if not (name.endswith(".npy") or (".compacted" in relative.parts and name.endswith(".json"))):
                continue
            path = Path(root) / name
            stat = path.stat()
            digest.update(json.dumps([str(path.relative_to(star_dir)), stat.st_size,
                                      stat.st_mtime_ns, stat.st_ctime_ns]).encode("utf-8"))
    return digest.hexdigest()


def build_pass(catalog, archive_path, cache_dir, variable_stars):
    """Refresh the sky index and build missing or changed known-period curves."""
    archive_path = Path(archive_path).expanduser().resolve()
    if not archive_path.is_dir():
        raise NotADirectoryError("Light-curve archive not found: {}".format(archive_path))
    cache_dir = Path(cache_dir).expanduser()
    stars = sky_stars(catalog, archive_path, variable_stars)
    by_name = {star["name"]: star for star in stars}
    period_stars = [star for star in stars if star["period_days"] is not None]
    write_json(cache_dir / "index.json", {
        "version": CACHE_VERSION, "archive": str(archive_path), "stars": stars,
    })
    fingerprints = {}

    def fingerprint(name):
        if name not in fingerprints:
            fingerprints[name] = _star_fingerprint(archive_path / name)
        return fingerprints[name]

    built = 0
    failed = 0
    start_time = datetime.datetime.now(tz=datetime.timezone.utc)
    for number, star in enumerate(period_stars, 1):
        name = star["name"]
        if number == 1:
            print(f"{time.time()} Starting {name} ({number}/{len(period_stars)})")
        else:
            elapsed_time = datetime.datetime.now(tz=datetime.timezone.utc) - start_time
            average_time = elapsed_time / (number - 1)
            completion_time = datetime.datetime.now(tz=datetime.timezone.utc) + average_time * (len(period_stars) - number + 1)
            print(f"{time.time()} Starting {name} ({number}/{len(period_stars)}), estimated completion at {completion_time.isoformat()} {average_time.total_seconds()} seconds per star")

        previous = None
        try:
            try:
                previous = read_curve(cache_dir, name)
            except FileNotFoundError:
                pass
            except (ValueError, json.JSONDecodeError) as error:
                log.warning("Ignoring invalid cache entry for %s: %s", name, error)
            print(f"{time.time()} Starting query at ra={star['ra']}, dec={star['dec']}")
            query = Query(star["ra"], star["dec"], catalog=catalog,
                          archive_path=archive_path, target_name=name)
            print(f"{time.time()} Finding candidates for {name}")
            candidates = _reference_candidates(query, by_name)
            candidate_names = [candidate[0] for candidate in candidates]

            def signature(checked):
                dependencies = sorted({name} | set(checked))
                state = {"version": SIGNATURE_VERSION, "cache_version": CACHE_VERSION,
                         "folded_periods": FOLDED_PERIODS, "archive": str(archive_path),
                         "star": star, "checked": checked,
                         "dependencies": [(dependency, fingerprint(dependency))
                                          for dependency in dependencies]}
                return hashlib.sha256(json.dumps(state, sort_keys=True).encode("utf-8")).hexdigest()

            if previous and previous.get("error") is None:
                checked = previous.get("reference_candidates_checked")
                exhausted = previous.get("reference_candidates_exhausted")
                if (isinstance(checked, list) and isinstance(exhausted, bool)
                        and candidate_names[:len(checked)] == checked
                        and (not exhausted or len(candidate_names) == len(checked))
                        and previous.get("signature") == signature(checked)):
                    continue
            print(f"{time.time()} Starting binned light curve computation for {name} with period {star['period_days']} days")
            curve = binned_light_curve(query, star["period_days"],
                                       bins=100 if star["period_days"] else 1000,
                                       archived_names=by_name, candidates=candidates)
            checked = curve.pop("reference_candidates_checked")
            curve["period_source"] = star["period_source"]
            print(f"{time.time()} Starting write_json for {name}")
            write_json(curve_path(cache_dir, name), {
                "version": CACHE_VERSION, "name": name, "signature": signature(checked),
                "archive": str(archive_path), "star": star, "curve": curve,
                "reference_candidates_checked": checked,
                "reference_candidates_exhausted": len(curve["references"]) < 5,
                "error": None, "built_at": time.time(),
            })
            built += 1

        except Exception as error:
            failed += 1
            log.exception("Could not build %s (%d/%d)", name, number, len(period_stars))
            entry = {"version": CACHE_VERSION, "name": name, "signature": None,
                     "archive": str(archive_path), "error": str(error), "built_at": None, "curve": None}
            if previous and previous.get("archive") == str(archive_path) and previous.get("curve") is not None:
                entry["curve"] = previous["curve"]
                entry["built_at"] = previous.get("built_at")
                entry["star"] = previous.get("star")
            write_json(curve_path(cache_dir, name), entry)
    log.info("Pass complete: %d known-period stars (%d indexed), %d built, %d failed",
             len(period_stars), len(stars), built, failed)
    return built, failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", default=".config", help="RMS configuration file")
    parser.add_argument("--archive-path", default=LIGHT_CURVE_TEMPLATE_PATH,
                        help="Root of the star observation archive")
    parser.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="Prebuilt sky cache directory")
    parser.add_argument("--interval", type=float, default=300,
                        help="Seconds to wait between complete archive scans (default: 300)")
    parser.add_argument("--once", action="store_true", help="Run one scan and exit")
    args = parser.parse_args(argv)
    if not 0 < args.interval < float("inf"):
        parser.error("--interval must be positive and finite")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cache_dir = Path(args.cache_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (cache_dir / "worker.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another sky worker is already using this cache")
        catalog = Catalog(cr.parse(os.path.expanduser(args.config)))
        while True:
            try:
                variable_stars, skipped = _load_variable_stars()
                if skipped:
                    log.warning("Skipped %d invalid variable-star CSV entries", skipped)
                _, failed = build_pass(catalog, args.archive_path, cache_dir, variable_stars)
                if args.once:
                    return 1 if failed else 0
            except (OSError, ValueError) as error:
                log.exception("Sky worker pass failed: %s", error)
                if args.once:
                    return 1
            time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())

import json
import logging

import numpy as np
import pytest

from Utils.StarPipeline import CompactLightCurves as compact
from Utils.StarPipeline.Query import Query


def write_session(root, station, time, rows, schema="000", filename_prefix=None):
    directory = root / "star" / station
    directory.mkdir(parents=True, exist_ok=True)
    if filename_prefix is None:
        filename_prefix = f"{station}_{schema}"
    path = directory / (
        f"{filename_prefix}_20260102_{time}_123456_"
        "4530000_119565490_-49240900_1234.npy"
    )
    np.save(path, np.asarray(rows, dtype=np.int16 if schema == "000" else np.int32))
    return path


def make_query(root, earliest=None, latest=None):
    query = object.__new__(Query)
    query.archive_path = root
    query.earliest_jd = earliest
    query.latest_jd = latest
    return query


def load_manifest(root):
    path = root / "star" / ".compacted" / "2026" / "manifest.json"
    return path, json.loads(path.read_text())


def test_compaction_reconstructs_sessions_and_filters(tmp_path, monkeypatch):
    rows = [
        [0, -2, 20, 30, 250, 40, 350, 1, 25, -5, 6],
        [10, 4, 21, 31, 260, 41, 360, 0, 26, 4, -7],
    ]
    first = write_session(tmp_path, "NZ003A", "143210", rows)
    second = write_session(tmp_path, "UK0001", "143310", rows[:1], filename_prefix="001_UK0001", schema="001")
    empty = write_session(tmp_path, "UK0001", "143410", [], schema="000")
    expected = [Query.loadObservationFile(p) for p in (first, second, empty)]
    assert compact.compactArchive(tmp_path, min_new_files=10) == 3
    manifest_path, manifest = load_manifest(tmp_path)
    assert manifest["format_version"] == 3
    chunk = manifest["chunks"][0]
    data = np.load(manifest_path.parent / chunk["file"])
    sidecar = json.loads((manifest_path.parent / chunk["sidecar"]).read_text())
    assert data.dtype == np.int16
    assert data.shape == (3, 11)
    assert [(s["start"], s["count"]) for s in sidecar["sessions"]] == [(0, 2), (2, 1), (3, 0)]
    assert sidecar["sessions"][1]["metadata"]["schema"] == "001"

    original_load = np.load
    reads = []

    def counting_load(file, *args, **kwargs):
        reads.append(str(file))
        return original_load(file, *args, **kwargs)

    monkeypatch.setattr(np, "load", counting_load)
    query = make_query(tmp_path)
    actual = query._loadObservations("star")
    np.testing.assert_array_equal(actual, np.concatenate(expected))
    assert reads == [str(manifest_path.parent / chunk["file"])]
    filtered = query._loadObservations("star", ["UK0001"])
    np.testing.assert_array_equal(filtered, expected[1])
    query.earliest_jd = expected[0]["jd"][1]
    query.latest_jd = expected[0]["jd"][1]
    np.testing.assert_array_equal(query._loadObservations("star"), expected[0][1:2])
    assert all(".compacted" not in str(path) for path in query._starFiles("star"))


def test_int32_discards_only_overflowing_rows(tmp_path, caplog):
    rows = [
        [0, 2, 32767, -32768, 0, 0, 0, 0, 0, 0, 0],
        [1, 2, 32768, 0, 0, 0, 0, 0, 0, 0, 0],
        [2, 3, 4, -32769, 0, 0, 0, 0, 0, 40000, 0],
        [3, 4, 5, 6, 0, 0, 0, 0, 0, 0, 0],
    ]
    source = write_session(tmp_path, "NZ003A", "143210", rows, schema="001")
    expected = Query.loadObservationFile(source)[[0, 3]]
    with caplog.at_level(logging.WARNING):
        assert compact.compactArchive(tmp_path) == 1
    assert "discarded 2 of 4 observations" in caplog.text
    records = [record.getMessage() for record in caplog.records
               if "discarded observation row" in record.getMessage()]
    assert len(records) == 2
    assert str(source) in records[0]
    assert "row 1 (zero-based; encoded values)" in records[0]
    assert "level=32768 [OUT OF RANGE]" in records[0]
    assert "amplitude=0," in records[0]
    assert "row 2 (zero-based; encoded values)" in records[1]
    assert "amplitude=-32769 [OUT OF RANGE]" in records[1]
    assert "xi=40000 [OUT OF RANGE]" in records[1]
    assert "eta=0" in records[1]
    assert records[1].count("[OUT OF RANGE]") == 2
    manifest_path, manifest = load_manifest(tmp_path)
    sidecar = json.loads((manifest_path.parent / manifest["chunks"][0]["sidecar"]).read_text())
    assert sidecar["sessions"][0]["discarded_count"] == 2
    np.testing.assert_array_equal(make_query(tmp_path)._loadObservations("star"), expected)
    assert source.exists()


def test_incremental_raw_fallback_and_all_discarded(tmp_path):
    valid = [[0, 0, 10, 10, 10, 10, 10, 0, 1, 0, 0]]
    source = write_session(tmp_path, "NZ003A", "143210", valid)
    assert compact.compactArchive(tmp_path, min_new_files=2) == 1
    pending = write_session(tmp_path, "NZ003A", "143310", valid)
    assert compact.compactArchive(tmp_path, min_new_files=2, dry_run=True) == 0
    assert compact.compactArchive(tmp_path, min_new_files=2) == 0
    np.testing.assert_array_equal(
        make_query(tmp_path)._loadObservations("star"),
        np.concatenate([Query.loadObservationFile(source), Query.loadObservationFile(pending)]),
    )
    rejected = write_session(
        tmp_path, "NZ003A", "143410",
        [[40000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], schema="001",
    )
    assert compact.compactArchive(tmp_path, min_new_files=2, dry_run=True) == 2
    assert compact.compactArchive(tmp_path, min_new_files=2) == 2
    assert compact.compactArchive(tmp_path, min_new_files=2) == 0
    manifest_path, manifest = load_manifest(tmp_path)
    assert len(manifest["chunks"]) == 2
    sidecar = json.loads((manifest_path.parent / manifest["chunks"][1]["sidecar"]).read_text())
    assert sidecar["sessions"][1]["discarded_count"] == 1
    assert len(make_query(tmp_path)._loadObservations("star")) == 2
    assert rejected.exists()


def test_force_rebuilds_all_raw_sessions_and_keeps_old_chunks(tmp_path):
    source = write_session(tmp_path, "NZ003A", "143210", [[0] * 11])
    assert compact.compactArchive(tmp_path) == 1
    manifest_path, previous = load_manifest(tmp_path)
    old_chunk = previous["chunks"][0]
    np.save(source, np.array([[0, 5] + [0] * 9], dtype=np.int16))
    pending = write_session(tmp_path, "UK0001", "143310", [[1] * 11])

    before = {path.name: path.read_bytes() for path in manifest_path.parent.iterdir()}
    assert compact.compactArchive(tmp_path, min_new_files=10, dry_run=True, force=True) == 2
    assert {path.name: path.read_bytes() for path in manifest_path.parent.iterdir()} == before
    assert compact.compactArchive(tmp_path, min_new_files=10, force=True) == 2

    _, rebuilt = load_manifest(tmp_path)
    assert len(rebuilt["chunks"]) == 1
    assert rebuilt["chunks"][0]["file"] != old_chunk["file"]
    assert (manifest_path.parent / old_chunk["file"]).exists()
    assert (manifest_path.parent / old_chunk["sidecar"]).exists()
    np.testing.assert_array_equal(
        make_query(tmp_path)._loadObservations("star"),
        np.concatenate([Query.loadObservationFile(source), Query.loadObservationFile(pending)]),
    )
    assert compact.compactArchive(tmp_path) == 0


def test_force_rebuilds_unsupported_manifest(tmp_path):
    source = write_session(tmp_path, "NZ003A", "143210", [[0] * 11])
    compact.compactArchive(tmp_path)
    manifest_path, manifest = load_manifest(tmp_path)
    manifest["format_version"] = 1
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Unsupported or invalid"):
        compact.compactArchive(tmp_path)
    assert compact.compactArchive(tmp_path, force=True, dry_run=True) == 1
    assert compact.compactArchive(tmp_path, force=True) == 1
    assert load_manifest(tmp_path)[1]["format_version"] == 3
    np.testing.assert_array_equal(
        make_query(tmp_path)._loadObservations("star"), Query.loadObservationFile(source)
    )


def test_failed_force_rebuild_preserves_previous_manifest(tmp_path, monkeypatch):
    source = write_session(tmp_path, "NZ003A", "143210", [[0] * 11])
    compact.compactArchive(tmp_path)
    manifest_path, _ = load_manifest(tmp_path)
    previous = manifest_path.read_bytes()
    original_write = compact._atomic_write_json

    def fail_manifest(path, data):
        if path.name == "manifest.json":
            raise OSError("simulated publication failure")
        return original_write(path, data)

    monkeypatch.setattr(compact, "_atomic_write_json", fail_manifest)
    with pytest.raises(OSError, match="publication failure"):
        compact.compactArchive(tmp_path, force=True)
    assert manifest_path.read_bytes() == previous
    np.testing.assert_array_equal(
        make_query(tmp_path)._loadObservations("star"), Query.loadObservationFile(source)
    )


@pytest.mark.parametrize("option", ["-f", "--force"])
def test_force_command_line_option(tmp_path, option):
    write_session(tmp_path, "NZ003A", "143210", [[0] * 11])
    compact.compactArchive(tmp_path)
    manifest_path, _ = load_manifest(tmp_path)
    previous = manifest_path.read_bytes()
    compact.main(["--archive-root", str(tmp_path), option, "--dry-run"])
    assert manifest_path.read_bytes() == previous
    compact.main(["--archive-root", str(tmp_path), option])
    assert manifest_path.read_bytes() != previous


def test_star_command_line_limits_compaction_and_force(tmp_path):
    row = [[0] * 11]
    write_session(tmp_path, "NZ003A", "143210", row)
    other = tmp_path / "Caph" / "NZ003A"
    other.mkdir(parents=True)
    source = write_session(tmp_path, "NZ003A", "143310", row)
    source.rename(other / source.name)

    compact.main(["--archive-root", str(tmp_path), "--star", "Caph", "--dry-run"])
    assert not (tmp_path / "Caph" / ".compacted").exists()
    compact.main(["--archive-root", str(tmp_path), "--star", "Caph"])
    manifest_path = tmp_path / "Caph" / ".compacted" / "2026" / "manifest.json"
    previous = manifest_path.read_bytes()
    assert not (tmp_path / "star" / ".compacted").exists()
    compact.main(["--archive-root", str(tmp_path), "--star", "Caph", "--force", "--dry-run"])
    assert manifest_path.read_bytes() == previous
    compact.main(["--archive-root", str(tmp_path), "--star", "Caph", "--force"])
    assert manifest_path.read_bytes() != previous
    assert not (tmp_path / "star" / ".compacted").exists()


@pytest.mark.parametrize("star", ["", ".", "..", ".hidden", "../outside", "/tmp", "a/b", "a\0b"])
def test_star_rejects_invalid_directory_names(tmp_path, star):
    with pytest.raises(ValueError, match="exact, non-hidden"):
        compact.compactArchive(tmp_path, star=star)


def test_star_missing_or_not_directory_is_explicit(tmp_path):
    (tmp_path / "not-a-star").write_text("data")
    for name in ("missing", "not-a-star"):
        with pytest.raises(FileNotFoundError, match="Star directory not found"):
            compact.compactArchive(tmp_path, star=name)


def test_star_name_with_spaces(tmp_path):
    write_session(tmp_path, "NZ003A", "143210", [[0] * 11])
    (tmp_path / "star").rename(tmp_path / "Bright Star")
    compact.main(["--archive-root", str(tmp_path), "--star", "Bright Star"])
    assert (tmp_path / "Bright Star" / ".compacted" / "2026" / "manifest.json").is_file()


def test_chunk_with_no_retained_observations(tmp_path):
    source = write_session(
        tmp_path, "NZ003A", "143210",
        [[40000, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], schema="001",
    )
    assert compact.compactArchive(tmp_path) == 1
    manifest_path, manifest = load_manifest(tmp_path)
    chunk = manifest["chunks"][0]
    assert np.load(manifest_path.parent / chunk["file"]).shape == (0, 11)
    assert len(make_query(tmp_path)._loadObservations("star")) == 0
    assert source.exists()


def test_interrupted_publication_keeps_previous_manifest_and_raw_data(tmp_path, monkeypatch):
    rows = [[0] * 11]
    first = write_session(tmp_path, "NZ003A", "143210", rows)
    compact.compactArchive(tmp_path)
    pending = write_session(tmp_path, "NZ003A", "143310", rows)
    manifest_path, _ = load_manifest(tmp_path)
    original_manifest = manifest_path.read_bytes()
    original_write = compact._atomic_write_json

    def fail_manifest(path, data):
        if path.name == "manifest.json":
            raise OSError("simulated publication failure")
        return original_write(path, data)

    monkeypatch.setattr(compact, "_atomic_write_json", fail_manifest)
    with pytest.raises(OSError, match="publication failure"):
        compact.compactArchive(tmp_path, min_new_files=1)
    assert manifest_path.read_bytes() == original_manifest
    np.testing.assert_array_equal(
        make_query(tmp_path)._loadObservations("star"),
        np.concatenate([Query.loadObservationFile(first), Query.loadObservationFile(pending)]),
    )


@pytest.mark.parametrize("shape", [(3, 0), (0, 12)])
def test_invalid_empty_array_shape_is_not_silently_discarded(tmp_path, shape):
    path = write_session(tmp_path, "NZ003A", "143210", [])
    np.save(path, np.empty(shape, dtype=np.int16))
    with pytest.raises(ValueError, match="shape"):
        compact.compactArchive(tmp_path)
    with pytest.raises(ValueError, match="shape"):
        Query.loadObservationFile(path)
    assert not (tmp_path / "star" / ".compacted" / "2026" / "manifest.json").exists()


@pytest.mark.parametrize("corruption", ["offset", "count", "metadata", "source", "dtype", "missing_sidecar"])
def test_corrupt_chunk_never_silently_skips_raw_sources(tmp_path, corruption):
    write_session(tmp_path, "NZ003A", "143210", [[0] * 11])
    compact.compactArchive(tmp_path)
    manifest_path, manifest = load_manifest(tmp_path)
    chunk = manifest["chunks"][0]
    sidecar_path = manifest_path.parent / chunk["sidecar"]
    sidecar = json.loads(sidecar_path.read_text())
    if corruption == "offset":
        sidecar["sessions"][0]["start"] = 1
    elif corruption == "count":
        sidecar["sessions"][0]["count"] = 0
    elif corruption == "metadata":
        sidecar["sessions"][0]["metadata"]["cat_mag"] = 5
    elif corruption == "source":
        sidecar["sessions"][0]["source_file"] = "wrong"
    elif corruption == "dtype":
        np.save(manifest_path.parent / chunk["file"], np.zeros((1, 11), dtype=np.int32))
    else:
        sidecar_path.unlink()
    if corruption != "missing_sidecar":
        sidecar_path.write_text(json.dumps(sidecar))
    with pytest.raises((ValueError, FileNotFoundError)):
        make_query(tmp_path)._loadObservations("star")

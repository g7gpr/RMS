import datetime
from types import SimpleNamespace

import numpy as np
import pytest
from skyfield.api import load

import Utils.TextDisplay as text_display
from Utils.TextDisplay import MAX_SUN_ALT, darkSampleIndices, readURLFile


def test_read_url_file(tmp_path):
    """ Read a URL from the configured data directory and trim its surrounding whitespace. """

    url_file = tmp_path / "coordinates_url.txt"
    url_file.write_text("  https://example.org/coordinates.json \n", encoding="utf-8")

    assert readURLFile(str(tmp_path), "coordinates_url.txt") == "https://example.org/coordinates.json"


def test_read_url_file_rejects_empty_file(tmp_path):
    """ Reject an empty URL file with its path in the error. """

    url_file = tmp_path / "reentries_url.txt"
    url_file.write_text(" \n", encoding="utf-8")

    with pytest.raises(ValueError, match="reentries_url.txt"):
        readURLFile(str(tmp_path), "reentries_url.txt")


@pytest.mark.parametrize("file_name", ["coordinates_url.txt", "reentries_url.txt"])
def test_read_url_file_exits_when_missing(tmp_path, file_name):
    """ Missing URL files produce a clear error naming the required path. """

    with pytest.raises(SystemExit) as exc_info:
        readURLFile(str(tmp_path), file_name)

    assert str(tmp_path / file_name) in str(exc_info.value)
    assert "required" in str(exc_info.value).lower()


@pytest.mark.parametrize("terminal,no_color", [(True, False), (False, False), (True, True)])
def test_print_passes_terminal_colours(monkeypatch, capsys, terminal, no_color):
    """ Colour the header and rows only when terminal colours are enabled. """

    monkeypatch.setattr(text_display.sys.stdout, "isatty", lambda: terminal)
    if no_color:
        monkeypatch.setenv("NO_COLOR", "1")
    else:
        monkeypatch.delenv("NO_COLOR", raising=False)

    now = datetime.datetime(2024, 1, 1)
    passes = [{"station": "XX0001", "object": "object", "aos": now, "los": now,
        "closest": now, "range_km": 10.0, "lambertian_brightness": 0.125}]
    text_display.printPasses(passes, now)
    lines = capsys.readouterr().out.splitlines()
    assert "Lambert (0-1)" in lines[0]
    assert "0.125" in lines[1]

    if terminal and not no_color:
        assert lines[0].startswith("\033[33mStationID") and lines[0].endswith("\033[0m")
        assert lines[1].startswith("\033[32mXX0001") and lines[1].endswith("\033[0m")
    else:
        assert lines[0].startswith("StationID")
        assert lines[1].startswith("XX0001")
        assert "\033" not in "".join(lines)

    text_display.printPasses(passes, now, header=False)
    row = capsys.readouterr().out
    assert "StationID" not in row
    assert row.startswith("\033[32m" if terminal and not no_color else "XX0001")


@pytest.mark.parametrize("offset,amplitude,phase", [
    (0.0, 20.0, 0.0),
    (25.0, 20.0, 0.3),
    (-25.0, 20.0, 0.3),
    (19.999, 20.0, 0.4),
    (-19.999, 20.0, 0.4),
])
def test_dark_sample_indices_match_every_sample(offset, amplitude, phase):
    """ Preserve every dark sample, including very short intervals near polar twilight. """

    ts = load.timescale(builtin=True)
    start = ts.utc(2024, 1, 1)
    times = ts.tt_jd(start.whole, start.tt_fraction + np.arange(36*3600 + 1)/86400)

    def sunAltitude(t):
        """ Return a synthetic daily solar altitude curve. """

        return MAX_SUN_ALT + offset + amplitude*np.cos(2*np.pi*(t.tt - start.tt) + phase)

    expected = np.flatnonzero(sunAltitude(times) < MAX_SUN_ALT)
    np.testing.assert_array_equal(darkSampleIndices(times, sunAltitude), expected)


def test_dark_sample_indices_single_sample():
    """ A single sample is classified without searching for extrema. """

    ts = load.timescale(builtin=True)
    times = ts.utc(2024, 1, 1, 0, 0, [0])

    def sunAltitude(t):
        """ Return an altitude below the darkness threshold. """

        return np.full_like(t.tt, MAX_SUN_ALT - 1)

    np.testing.assert_array_equal(darkSampleIndices(times, sunAltitude), [0])


def test_predict_pass_does_not_join_separate_nights(monkeypatch):
    """ Daylight gaps must still split passes after the daytime samples are skipped. """

    class Satellite(object):
        """ Provide synthetic positions inside the camera field of view. """

        def __sub__(self, observer):
            return self

        def at(self, times):
            if times.shape == ():
                return SimpleNamespace(position=SimpleNamespace(km=np.ones(3)))
            count = len(times)
            return SimpleNamespace(
                position=SimpleNamespace(km=np.ones((3, count))),
                altaz=lambda: (SimpleNamespace(degrees=np.full(count, 45.0)),
                    SimpleNamespace(degrees=np.zeros(count)),
                    SimpleNamespace(km=np.arange(count, 0, -1))),
                is_sunlit=lambda ephemeris: np.ones(count, dtype=bool),
            )

    timescale = load.timescale(builtin=True)
    monkeypatch.setattr(text_display, "darkSampleIndices", lambda times, altitude: np.array([0, 1, 3, 4]))
    monkeypatch.setattr(text_display, "lambertianBrightness", lambda sun, observer: 0.42)
    monkeypatch.setattr(text_display.wgs84, "latlon", lambda lat, lon: object())
    class SunVector:
        def __sub__(self, other):
            return self

        def at(self, t):
            return SimpleNamespace(position=SimpleNamespace(km=np.array([100.0, 0.0, 0.0])))

    monkeypatch.setattr(text_display, "Loader",
        lambda path: lambda name: {"sun": SunVector(), "earth": object()})
    monkeypatch.setattr(text_display.load, "timescale", lambda: timescale)

    start = datetime.datetime(2024, 1, 1)
    stations = {"XX0001": {"lat": 0, "lon": 0, "az": 0, "alt": 45, "fov_h": 30, "fov_v": 30}}
    passes = text_display.predictPasses(stations, [("object", Satellite())], start, hours=4/3600, step_s=1)

    assert len(passes) == 1
    assert passes[0]["aos"] == start
    assert passes[0]["los"] == start + datetime.timedelta(seconds=1)
    assert passes[0]["closest"] == start + datetime.timedelta(seconds=1)
    assert passes[0]["lambertian_brightness"] == 0.42


def test_incremental_predictions_extend_boundary_passes(monkeypatch):
    """ Yield early results and extend a pass through successive chunk boundaries. """

    start = datetime.datetime(2024, 1, 1)
    calls = []

    def fakePredict(stations, objects, chunk_start, **kwargs):
        """ Return synthetic passes for each three-sample chunk. """

        calls.append((chunk_start, kwargs["skip"], kwargs["sample_count"]))
        offset = int((chunk_start - start).total_seconds())
        if offset == 0:
            return [{"station": "A", "object": "sat", "aos": start + datetime.timedelta(seconds=2),
                "los": start + datetime.timedelta(seconds=2), "closest": start + datetime.timedelta(seconds=2),
                "range_km": 10.0, "lambertian_brightness": 0.1, "_incomplete": True}]
        if offset == 3:
            return [{"station": "A", "object": "sat", "aos": chunk_start,
                "los": start + datetime.timedelta(seconds=5), "closest": start + datetime.timedelta(seconds=4),
                "range_km": 5.0, "lambertian_brightness": 0.5, "_incomplete": True},
                {"station": "B", "object": "sat", "aos": start + datetime.timedelta(seconds=4),
                "los": start + datetime.timedelta(seconds=4), "closest": start + datetime.timedelta(seconds=4),
                "range_km": 7.0, "lambertian_brightness": 0.7, "_incomplete": False}]
        return [{"station": "A", "object": "sat", "aos": chunk_start, "los": chunk_start,
            "closest": chunk_start,             "range_km": 8.0, "lambertian_brightness": 0.8, "_incomplete": False}]

    monkeypatch.setattr(text_display, "CHUNK_HOURS", 3/3600)
    monkeypatch.setattr(text_display, "predictPasses", fakePredict)
    monkeypatch.setattr(text_display.load, "timescale", lambda: object())
    monkeypatch.setattr(text_display, "Loader", lambda path: lambda name: object())

    chunks = text_display.predictIncrementally({}, [], start, hours=8/3600, step_s=1)
    first, first_end = next(chunks)
    assert len(calls) == 1
    assert first_end == start + datetime.timedelta(seconds=2)
    assert first[0]["_incomplete"]

    second, second_end = next(chunks)
    assert second_end == start + datetime.timedelta(seconds=5)
    assert second[0]["aos"] == start + datetime.timedelta(seconds=2)
    assert second[0]["los"] == start + datetime.timedelta(seconds=5)
    assert second[0]["closest"] == start + datetime.timedelta(seconds=4)
    assert second[0]["lambertian_brightness"] == 0.5
    assert second[0]["_incomplete"]
    assert first[0]["los"] == start + datetime.timedelta(seconds=2)

    final, final_end = next(chunks)
    assert final_end == start + datetime.timedelta(seconds=8)
    assert final[0]["los"] == start + datetime.timedelta(seconds=6)
    assert final[0]["closest"] == start + datetime.timedelta(seconds=4)
    assert final[0]["lambertian_brightness"] == 0.5
    assert not final[0]["_incomplete"]
    assert calls[2][1] == {("B", "sat")}
    assert all(call[2] == 3 for call in calls)
    with pytest.raises(StopIteration):
        next(chunks)


def test_incremental_predictions_do_not_join_later_pass(monkeypatch):
    """ A later pass after a boundary does not extend an earlier one. """

    start = datetime.datetime(2024, 1, 1)

    def fakePredict(stations, objects, chunk_start, **kwargs):
        """ Return a partial pass followed by a separate pass. """

        offset = int((chunk_start - start).total_seconds())
        when = chunk_start + datetime.timedelta(seconds=1)
        return [{"station": "A", "object": "sat", "aos": when, "los": when, "closest": when,
            "range_km": 10.0 if offset == 0 else 1.0, "lambertian_brightness": 0.1,
            "_incomplete": offset == 0}]

    monkeypatch.setattr(text_display, "CHUNK_HOURS", 2/3600)
    monkeypatch.setattr(text_display, "predictPasses", fakePredict)
    monkeypatch.setattr(text_display.load, "timescale", lambda: object())
    monkeypatch.setattr(text_display, "Loader", lambda path: lambda name: object())
    chunks = list(text_display.predictIncrementally({}, [], start, hours=3/3600, step_s=1))

    assert len(chunks) == 2
    assert chunks[-1][0][0]["los"] == start + datetime.timedelta(seconds=1)
    assert not chunks[-1][0][0]["_incomplete"]
    assert chunks[-1][0][0]["range_km"] == 10.0

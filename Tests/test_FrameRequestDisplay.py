import datetime
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from Utils import FrameRequestDisplay as display


@pytest.mark.parametrize("items,expected", [
    (["au0001", "AU001A-AU001C", "AU001B"], ["AU0001", "AU001A", "AU001B", "AU001C"]),
    (["AU000Y-AU0011"], ["AU000Y", "AU000Z", "AU0010", "AU0011"]),
    (["AU0001,US0001"], ["AU0001", "US0001"]),
])
def test_expand_stations(items, expected):
    assert display.expandStations(items) == expected


@pytest.mark.parametrize("station", ["AU0000", "AU0000-AU0001", "AU0002-AU0001",
    "AU0001-US0002", "AU000!", "../etc", "AU0001-AU0002-AU0003"])
def test_reject_invalid_station_ranges(station):
    with pytest.raises(ValueError):
        display.expandStations([station])


def test_template_loading_and_substitution(tmp_path):
    path = tmp_path / "requests_url.txt"
    with pytest.raises(ValueError, match="missing"):
        display.readRequestURL(tmp_path)
    path.write_text("https://example.test/<country>/<station>?x=1\n")
    template = display.readRequestURL(tmp_path)
    assert display.requestURL(template, "AU001C") == "https://example.test/AU/AU001C.json?x=1"
    with_suffix = "https://example.test/<country>/<station>.json?x=1"
    assert display.requestURL(with_suffix, "AU001C") == "https://example.test/AU/AU001C.json?x=1"
    path.write_text("https://example.test/no-placeholders")
    with pytest.raises(ValueError, match="placeholders"):
        display.readRequestURL(tmp_path)


@pytest.fixture
def camera_server():
    paths = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            if self.path == "/AU/AU0002.json":
                self.send_error(404)
                return
            data = {
                "schema_version": 3, "camera": "AU0001", "country": "AU", "count": 2,
                "windows": [
                    {"start_utc": "2026-12-12T12:05:40Z", "end_utc": "2026-12-12T12:10:40Z"},
                    {"start_utc": "2026-12-12T13:00:00+00:00", "end_utc": "2026-12-12T13:05:00Z"},
                ],
            }
            body = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield "http://127.0.0.1:{}/<country>/<station>".format(server.server_port), paths
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_download_windows_and_report_missing_station(camera_server, monkeypatch):
    monkeypatch.setattr(display, "REQUEST_INTERVAL_S", 0)
    template, paths = camera_server
    schedules, failures = display.downloadSchedules(template, ["AU0001", "AU0002"])
    assert set(paths) == {"/AU/AU0001.json", "/AU/AU0002.json"}
    assert set(schedules) == {"AU0001"}
    assert "404" in failures["AU0002"]
    assert schedules["AU0001"] == [
        {"station": "AU0001", "aos": datetime.datetime(2026, 12, 12, 12, 5, 40),
         "los": datetime.datetime(2026, 12, 12, 12, 10, 40)},
        {"station": "AU0001", "aos": datetime.datetime(2026, 12, 12, 13),
         "los": datetime.datetime(2026, 12, 12, 13, 5)},
    ]


@pytest.mark.parametrize("value", ["2026-12-12T12:00:00", "2026-12-12T12:00:00+01:00",
    "not-a-date", None])
def test_reject_non_utc_timestamp(value):
    with pytest.raises(ValueError):
        display.parseUtc(value)


def test_failed_download_keeps_previous_station_data(monkeypatch, capsys):
    monkeypatch.setattr(display, "REQUEST_INTERVAL_S", 0)
    now = datetime.datetime(2026, 1, 1)
    old = {"station": "AU0001", "aos": now, "los": now + datetime.timedelta(minutes=5)}
    new = {"station": "AU0002", "aos": now, "los": now + datetime.timedelta(minutes=5)}

    def download(template, station):
        if station == "AU0001":
            raise OSError("network down")
        return [new]

    monkeypatch.setattr(display, "downloadSchedule", download)
    schedules, failures = display.downloadSchedules("template", ["AU0001", "AU0002"], {"AU0001": [old]})
    assert schedules == {"AU0001": [old], "AU0002": [new]}
    display.printWindows(schedules, failures, now, 1)
    output = capsys.readouterr().out
    assert "AU0001" in output and "stale" in output and "network down" in output
    assert "AU0002" in output


def test_successful_empty_schedule_replaces_previous_data(monkeypatch):
    monkeypatch.setattr(display, "downloadSchedule", lambda template, station: [])
    schedules, failures = display.downloadSchedules(
        "template", ["AU0001"], {"AU0001": [{"station": "AU0001"}]}
    )
    assert schedules == {"AU0001": []}
    assert failures == {}


@pytest.mark.parametrize("changes", [
    {"schema_version": 2},
    {"camera": "AU0002"},
    {"country": "US"},
    {"windows": None},
    {"windows": [{"start_utc": "2026-01-01T00:00:00Z", "end_utc": "2025-01-01T00:00:00Z"}]},
    {"windows": [{}]},
])
def test_reject_invalid_schedule(monkeypatch, changes):
    schedule = {"schema_version": 3, "camera": "AU0001", "country": "AU", "windows": []}
    schedule.update(changes)

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return json.dumps(schedule).encode()

    monkeypatch.setattr(display.urllib.request, "urlopen", lambda *args, **kwargs: Response())
    with pytest.raises(ValueError):
        display.downloadSchedule("https://example.test/<country>/<station>", "AU0001")


def test_print_windows_filters_and_sorts(capsys):
    now = datetime.datetime(2026, 1, 1, 12)
    def row(station, start, end):
        return {"station": station, "aos": now + datetime.timedelta(minutes=start),
            "los": now + datetime.timedelta(minutes=end)}
    schedules = {"AU0001": [row("AU0001", 20, 25), row("AU0001", -2, 1),
        row("AU0001", -10, -5), row("AU0001", 90, 100)]}
    display.printWindows(schedules, {}, now, 1)
    output = capsys.readouterr().out
    assert output.index("11:58:00") < output.index("12:20:00")
    assert "11:50:00" not in output and "13:30:00" not in output
    assert "00:00:00" in output and "00:20:00" in output


def test_countdown_header_alignment(capsys):
    now = datetime.datetime(2026, 1, 1, 12)
    window = {"station": "AU0001", "aos": now + datetime.timedelta(minutes=20),
        "los": now + datetime.timedelta(minutes=25)}
    display.printWindows({"AU0001": [window]}, {}, now, 1)
    header, row = capsys.readouterr().out.splitlines()
    assert header.index("AOS in") == row.index("00:20:00")


def test_cli_one_shot_with_real_http(monkeypatch, tmp_path, camera_server, capsys):
    monkeypatch.setattr(display, "REQUEST_INTERVAL_S", 0)
    template, _ = camera_server
    (tmp_path / "requests_url.txt").write_text(template)
    monkeypatch.setattr(display.cr, "loadConfigFromDirectory", lambda *args: SimpleNamespace(data_dir=tmp_path))
    monkeypatch.setattr(display, "utcNow", lambda: datetime.datetime(2026, 12, 12, 12))
    assert display.main(["-s", "AU0001-AU0002", "--hours", "2"]) == 1
    output = capsys.readouterr().out
    assert "12:05:40" in output and "13:00:00" in output and "AU0002: HTTP Error 404" in output


def test_refresh_does_not_clear_during_download(monkeypatch, tmp_path):
    (tmp_path / "requests_url.txt").write_text("https://example.test/<country>/<station>")
    monkeypatch.setattr(display.cr, "loadConfigFromDirectory", lambda *args: SimpleNamespace(data_dir=tmp_path))
    calls = []

    def download(template, stations, pacer, hours, cycle_min, next_cycle, previous, failures, initial):
        calls.append(("download", previous.copy()))
        if len([item for item in calls if item[0] == "download"]) == 2:
            assert calls[-2] == ("draw", {"AU0001": []})
            raise KeyboardInterrupt
        return {"AU0001": []}, {}

    monkeypatch.setattr(display, "downloadWithCountdown", download)
    monkeypatch.setattr(display, "drawDisplay",
        lambda schedules, *args: calls.append(("draw", schedules.copy())))
    monkeypatch.setattr(display.time, "monotonic", lambda: 60 if any(
        item[0] == "draw" for item in calls) else 0)
    monkeypatch.setattr(display.time, "sleep", lambda seconds: None)
    assert display.main(["-s", "AU0001", "-r", "1"]) == 0
    assert calls == [("download", {}), ("draw", {"AU0001": []}), ("download", {"AU0001": []})]


def test_requests_are_sequential_and_spaced_across_refreshes(monkeypatch):
    clock = [0.0]
    events = []

    def sleep(seconds):
        events.append(("sleep", seconds))
        clock[0] += seconds

    def download(template, station):
        events.append((station, clock[0]))
        clock[0] += 2
        if station == "AU0002":
            raise OSError("HTTP 429")
        return []

    monkeypatch.setattr(display.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(display.time, "sleep", sleep)
    monkeypatch.setattr(display, "downloadSchedule", download)
    pacer = display.RequestPacer()
    schedules, failures = display.downloadSchedules(
        "template", ["AU0001", "AU0002"], {"AU0002": ["old"]}, pacer
    )
    assert schedules == {"AU0001": [], "AU0002": ["old"]}
    assert failures == {"AU0002": "HTTP 429"}
    clock[0] += 3
    display.downloadSchedules("template", ["AU0003"], schedules, pacer)
    assert events == [
        ("AU0001", 0), ("sleep", 10), ("AU0002", 12),
        ("sleep", 7), ("AU0003", 24),
    ]


@pytest.mark.parametrize("refresh", [False, True])
def test_initial_display_builds_per_window_then_refresh_is_atomic(monkeypatch, tmp_path, refresh, capsys):
    (tmp_path / "requests_url.txt").write_text("https://example.test/<country>/<station>")
    monkeypatch.setattr(display.cr, "loadConfigFromDirectory", lambda *args: SimpleNamespace(data_dir=tmp_path))
    monkeypatch.setattr(display, "REQUEST_INTERVAL_S", 0)
    now = datetime.datetime(2026, 1, 1, 12)
    monkeypatch.setattr(display, "utcNow", lambda: now)
    calls = []

    def download(template, station):
        calls.append(("request", station))
        if station == "AU0001":
            return []
        if station == "AU0003":
            raise OSError("unavailable")
        if station == "AU0004":
            return [{"station": station, "aos": now + datetime.timedelta(hours=3),
                "los": now + datetime.timedelta(hours=4)}]
        return [{"station": station, "aos": now + datetime.timedelta(minutes=1),
            "los": now + datetime.timedelta(minutes=2)}]

    monkeypatch.setattr(display, "downloadSchedule", download)
    monkeypatch.setattr(display.sys.stdout, "isatty", lambda: False)
    original_print = display.printWindows

    def print_table(schedules, failures, current, hours):
        calls.append(("table", tuple(schedules), tuple(failures)))
        original_print(schedules, failures, current, hours)

    monkeypatch.setattr(display, "printWindows", print_table)
    if refresh:
        def draw(schedules, failures, hours, cycle_min, next_cycle, initial=False):
            calls.append(("draw", tuple(schedules), tuple(failures), initial))
            if not initial:
                raise KeyboardInterrupt

        monkeypatch.setattr(display, "drawDisplay", draw)
        assert display.main(["-s", "AU0001-AU0004", "--hours", "1", "-r", "1"]) == 0
        assert [call for call in calls if call[0] == "request"] == [
            ("request", "AU0001"), ("request", "AU0002"),
            ("request", "AU0003"), ("request", "AU0004"),
        ]
        assert [call for call in calls if call[0] == "draw"] == [
            ("draw", ("AU0001", "AU0002"), (), True),
            ("draw", ("AU0001", "AU0002", "AU0004"), ("AU0003",), True),
            ("draw", ("AU0001", "AU0002", "AU0004"), ("AU0003",), False),
        ]
    else:
        assert display.main(["-s", "AU0001-AU0004", "--hours", "1"]) == 1
        assert [call for call in calls if call[0] == "request"] == [
            ("request", "AU0001"), ("request", "AU0002"),
            ("request", "AU0003"), ("request", "AU0004"),
        ]
        assert [call for call in calls if call[0] == "table"] == [
            ("table", ("AU0001", "AU0002"), ()),
            ("table", ("AU0001", "AU0002", "AU0004"), ("AU0003",)),
            ("table", ("AU0001", "AU0002", "AU0004"), ("AU0003",)),
        ]
        output = capsys.readouterr().out
        assert "AU0002" in output and "AU0003: unavailable" in output
        assert "AU0004" not in output


def test_progress_callback_does_not_run_on_empty_or_failed_download(monkeypatch):
    monkeypatch.setattr(display, "REQUEST_INTERVAL_S", 0)
    def download(template, station):
        if station == "AU0002":
            raise OSError("no response")
        return []
    monkeypatch.setattr(display, "downloadSchedule", download)
    updates = []
    _, failures = display.downloadSchedules(
        "template", ["AU0001", "AU0002"], on_windows=lambda *args: updates.append(args))
    assert updates == []
    assert failures == {"AU0002": "no response"}


def test_second_refresh_waits_for_all_downloads_before_redrawing(monkeypatch, tmp_path):
    (tmp_path / "requests_url.txt").write_text("https://example.test/<country>/<station>")
    monkeypatch.setattr(display.cr, "loadConfigFromDirectory", lambda *args: SimpleNamespace(data_dir=tmp_path))
    monkeypatch.setattr(display, "REQUEST_INTERVAL_S", 0)
    clock = [0]
    monkeypatch.setattr(display.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(display.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    events = []
    now = datetime.datetime(2026, 1, 1)

    def download(template, station):
        events.append(("request", station))
        return [{"station": station, "aos": now, "los": now + datetime.timedelta(hours=1)}]

    def draw(schedules, failures, hours, cycle_min, next_cycle, initial=False):
        events.append(("draw", initial))
        if events.count(("draw", False)) == 2:
            raise KeyboardInterrupt

    monkeypatch.setattr(display, "downloadSchedule", download)
    monkeypatch.setattr(display, "drawDisplay", draw)
    assert display.main(["-s", "AU0001-AU0002", "-r", "0.001"]) == 0
    assert [event for event in events if event[0] == "request"] == [
        ("request", "AU0001"), ("request", "AU0002"),
        ("request", "AU0001"), ("request", "AU0002"),
    ]
    assert [event for event in events if event[0] == "draw"] == [
        ("draw", True), ("draw", True), ("draw", False), ("draw", False),
    ]


@pytest.mark.parametrize("initial", [True, False])
def test_countdown_updates_while_next_station_is_blocked(monkeypatch, initial):
    now = datetime.datetime(2026, 1, 1, 12)
    window = {"station": "AU0001", "aos": now + datetime.timedelta(seconds=10),
        "los": now + datetime.timedelta(minutes=1)}
    request_started = threading.Event()
    release_request = threading.Event()
    displayed = []

    def download(template, station):
        if station == "AU0001":
            return [window]
        request_started.set()
        if not release_request.wait(5):
            raise RuntimeError("test timed out waiting for countdown")
        return []

    def draw(schedules, failures, hours, cycle_min, next_cycle, initial=False):
        if not schedules:
            return
        displayed.append(display.formatCountdown(window["aos"] - display.utcNow()))
        if len(displayed) >= 2 and request_started.is_set():
            release_request.set()

    counter = iter([now, now + datetime.timedelta(seconds=1), now + datetime.timedelta(seconds=2)])
    monkeypatch.setattr(display, "utcNow", lambda: next(counter))
    monkeypatch.setattr(display, "downloadSchedule", download)
    monkeypatch.setattr(display, "REQUEST_INTERVAL_S", 0)
    monkeypatch.setattr(display.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(display, "drawDisplay", draw)
    previous = {} if initial else {"AU0001": [window]}
    schedules, failures = display.downloadWithCountdown(
        "template", ["AU0001", "AU0002"], display.RequestPacer(),
        1, 1, 60, previous, {}, initial)
    assert failures == {}
    assert schedules == {"AU0001": [window], "AU0002": []}
    assert displayed[:2] == ["00:00:10", "00:00:09"]


def test_initial_worker_propagates_unexpected_errors(monkeypatch):
    monkeypatch.setattr(display, "downloadSchedules",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("failure")))
    with pytest.raises(RuntimeError, match="failure"):
        display.downloadWithCountdown("template", ["AU0001"], display.RequestPacer(),
            1, None, 0, {}, {}, True)

import base64
import gzip
import json
import shutil
import subprocess
import threading
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from Utils.StarPipeline import BuildWebSky, WebApp, WebSky, WebSkyCache


def catalog():
    cat = np.array([[10., 0., 4.], [10.04, 0., 5.], [200., -30., 6.]])
    return SimpleNamespace(
        names=np.array([b"target", b"nearby", b"other"]),
        cat=cat, ra_col=0, dec_col=1, mag_col=2,
        tree=cKDTree(WebSky._vectors(cat[:, 0], cat[:, 1])),
    )


def test_sky_index_matches_variables_to_full_catalogue(tmp_path):
    (tmp_path / "target").mkdir()
    (tmp_path / "other").mkdir()
    (tmp_path / "missing-from-catalogue").mkdir()
    variables = [{"name": "nearby variable", "ra": 10.04, "dec": 0., "period_days": 4.}]
    gcvs = SimpleNamespace(stars=[SimpleNamespace(ra_deg=200., dec_deg=-30.,
                                                   period_days=3., name="variable")])
    stars = WebSky.skyStars(catalog(), tmp_path, variables, gcvs)
    assert [star["name"] for star in stars] == ["other", "target"]
    assert stars[0]["period_days"] == 3.
    assert stars[1]["period_days"] is None


def test_constellation_catalogues_and_boundaries(tmp_path):
    lines = tmp_path / "lines.csv"
    boundaries = tmp_path / "boundaries.dat"
    lines.write_text("359,10,1,11\n")
    boundaries.write_text("23.9 10 AND I\n0.1 11 AND O\n1 2 CAS I\n2 3 CAS O\n")
    data = WebSky.constellationLines(lines, boundaries)
    assert data["lines"] == [[359., 10., 1., 11.]]
    assert len(data["boundaries"]) == 2
    assert data["boundaries"][0] == pytest.approx([358.5, 10., 1.5, 11.])
    real = WebSky.constellationLines()
    assert len(real["lines"]) > 600
    assert len(real["boundaries"]) > 12000


def test_spherical_camera_geometry_in_browser(tmp_path):
    chromium = shutil.which("chromium") or shutil.which("google-chrome")
    if not chromium:
        pytest.skip("Chromium is not installed")
    geometry = (Path(WebSky.__file__).parent / "WebSkyGeometry.js").as_uri()
    page = tmp_path / "geometry.html"
    page.write_text("""<!doctype html><body>NOT RUN<script src="{}"></script><script>
    try {{
      const g = SkyGeometry, close = (a,b) => Math.abs(a-b) < 1e-8;
      const check = (v, message) => {{ if (!v) throw new Error(message); }};
      const cam = g.camera(), w = 1200, h = 400;
      check(close(g.project(g.vector(180, 0), cam, w, h)[0], w/2), 'centre');
      check(g.project(g.vector(0, 0), cam, w, h) === null, 'back hemisphere');
      check(close(g.dot(g.ray(0, 0, cam, w, h), cam.forward), Math.SQRT1_2), 'diagonal fov');
      const before = g.ray(100, 100, cam, w, h);
      g.zoom(cam, .1, 100, 100, w, h);
      check(close(g.dot(before, g.ray(100, 100, cam, w, h)), 1), 'zoom anchor');
      g.zoom(cam, 1e8, 100, 100, w, h);
      check(close(cam.fov, 90), 'max fov');
      for (let i=0; i<100; i++) g.pan(cam, 500, 200, 600, 200, w, h);
      check(close(g.dot(cam.forward, cam.up), 0), 'orthogonal after pan');
      check(close(g.dot(cam.forward, cam.right), 0), 'orthogonal right');
      const seam = g.arc(g.vector(359, 0), g.vector(1, 0));
      check(seam.length <= 3 && seam.every(v => v[0] > .99), 'seam arc');
      const shortened = g.shortenSegment([0, 0], [30, 40], 5);
      check(close(shortened[0][0], 3) && close(shortened[0][1], 4) &&
            close(shortened[1][0], 27) && close(shortened[1][1], 36), 'five pixel endpoint gaps');
      check(g.shortenSegment([0, 0], [10, 0], 5) === null, 'short line hidden');
      const oneEnd = g.shortenSegment([0, 0], [20, 0], 5, 0);
      check(close(oneEnd[0][0], 5) && close(oneEnd[1][0], 20), 'horizon endpoint');
      const pole = g.camera();
      for (let i=0; i<12; i++) g.pan(pole, 600, 200, 600, 300, w, h);
      check(pole.up[2] < 0, 'continuous across pole');
      for (const [ra, dec] of [[0, 0], [359.9, 45], [120, 90], [240, -90]]) {{
        g.center(cam, ra, dec, 5);
        const centre = g.project(g.vector(ra, dec), cam, w, h);
        check(close(centre[0], w/2) && close(centre[1], h/2), 'search centre');
        check(close(cam.fov, 5) && close(g.dot(cam.forward, cam.up), 0), 'search field of view');
        const coords = g.coordinates(g.ray(w/2, h/2, cam, w, h));
        check(close(coords[0], ra) && close(coords[1], dec), 'centre coordinates');
      }}
      check(close(g.coordinates(g.vector(359.9, -45))[0], 359.9), 'RA wraps to positive degrees');
      document.body.textContent = 'PASS';
    }} catch (e) {{ document.body.textContent = 'FAIL: ' + e.message; }}
    </script>""".format(geometry), encoding="utf-8")
    result = subprocess.run(
        [chromium, "--headless", "--disable-gpu", "--disable-dev-shm-usage",
         "--allow-file-access-from-files", "--dump-dom", page.as_uri()],
        capture_output=True, text=True, timeout=30, check=True,
    )
    assert "<body>PASS</body>" in result.stdout, result.stdout + result.stderr


class FakeQuery:
    target_name = "target"
    target_ra = 10.
    target_dec = 0.
    target_mag = 4.
    catalog = SimpleNamespace(
        names=["target", "reference"],
        queryRaDec=lambda *args, **kwargs: [[("reference", 10., 0., 4., .1, 0, 0, 0)]],
    )

    def selectReferenceStars(self, **kwargs):
        return ["reference"]

    def rawLightCurve(self):
        return self._getObservations("target")

    def _getObservations(self, name, stations=None):
        data = {
            "target": [(2450000., "AA0001", 2.), (2450000., "BB0001", 4.),
                       (2450001., "AA0001", 4.), (2450001., "CC0001", 4.)],
            "reference": [(2450000., "AA0001", 1.), (2450000., "BB0001", 1.),
                          (2450001., "AA0001", 1.)],
        }
        rows = data[name]
        if stations is not None:
            rows = [row for row in rows if row[1] in stations]
        return np.array([(jd, station, residual, 0.) for jd, station, residual in rows],
                        dtype=[("jd", float), ("station", "U6"),
                               ("obs_mag", np.float32), ("cat_mag", np.float32)])

    def applyReferenceStars(self, names):
        self.reference_names = names

    def _build_frame_dict(self):
        def frame(target, reference):
            return {"target": {"residual": target}, "reference": {"residual": reference}}

        return {
            2450000.: {"AA0001": frame(2., 1.), "BB0001": frame(4., 1.)},
            2450001.: {"AA0001": frame(4., 1.), "CC0001": {"target": {"residual": 4.}}},
        }


def test_individual_station_curves_match_reference_frames_and_report_empty():
    class DuplicateQuery(FakeQuery):
        def _getObservations(self, name, stations=None):
            rows = super()._getObservations(name, stations)
            if name == "target" and (stations is None or "AA0001" in stations):
                duplicate = np.array([(2450000., "AA0001", 6., 0.)], dtype=rows.dtype)
                rows = np.concatenate((rows, duplicate))
            return rows

    curves = WebSky.stationLightCurves(DuplicateQuery(), ["reference"],
                                       ["AA0001", "BB0001", "CC0001"], bins=1)
    assert [item["station"] for item in curves] == ["AA0001", "BB0001", "CC0001"]
    assert curves[0]["bins"][0] == {
        "x": 2450000.5, "mean": 4., "error": pytest.approx(1.), "count": 2}
    assert curves[1]["bins"][0] == {
        "x": 2450000., "mean": 3., "error": None, "count": 1}
    assert curves[2]["bins"] == []
    with pytest.raises(ValueError, match="No differential observations"):
        WebSky.stationLightCurves(DuplicateQuery(), ["reference"], ["CC0001"])


def test_unfolded_bins_include_last_time_and_station_errors():
    curve = WebSky.binnedLightCurve(FakeQuery(), None, bins=1000)
    first, last = curve["bins"]
    assert (first["index"], last["index"]) == (0, 999)
    assert first["mean"] == pytest.approx(2.)
    assert first["error"] == pytest.approx(1.)
    assert [s["station"] for s in first["stations"]] == ["AA0001", "BB0001"]
    assert all(s["error"] is None for s in first["stations"])
    assert last["stations"][0]["station"] == "AA0001"
    assert last["count"] == 1


def test_folded_bins_preserve_station_contributions():
    curve = WebSky.binnedLightCurve(FakeQuery(), 1., bins=100)
    assert (curve["x_min"], curve["x_max"], curve["bin_count"]) == (-1.5, 1.5, 300)
    first, second = curve["bins"]
    assert first["x"] == pytest.approx(0.)
    assert first["count"] == 2
    assert first["error"] == pytest.approx(1.)
    assert [s["station"] for s in first["stations"]] == ["AA0001", "BB0001"]
    assert second["x"] == pytest.approx(1.)
    assert second["count"] == 1
    assert second["stations"][0]["station"] == "AA0001"


def test_folded_three_periods_wrap_and_keep_station_bins_distinct():
    class ThreePeriodQuery(FakeQuery):
        def _getObservations(self, name, stations=None):
            return np.array([(2450000. + i, station, mag if name == "target" else 0., 0.)
                             for i, (station, mag) in enumerate(
                                 [("AA0001", 1.), ("BB0001", 2.), ("CC0001", 3.), ("DD0001", 5.)])],
                            dtype=[("jd", float), ("station", "U6"),
                                   ("obs_mag", np.float32), ("cat_mag", np.float32)])

    curve = WebSky.binnedLightCurve(ThreePeriodQuery(), 1., bins=100)
    assert [bin["x"] for bin in curve["bins"]] == pytest.approx([-1., 0., 1.])
    assert [bin["mean"] for bin in curve["bins"]] == pytest.approx([3., 3., 2.])
    assert [[s["station"] for s in bin["stations"]] for bin in curve["bins"]] == [
        ["CC0001"], ["AA0001", "DD0001"], ["BB0001"]
    ]


def test_unfolded_bins_cover_target_dates_without_references():
    query = FakeQuery()
    original = query._getObservations
    query._getObservations = lambda name, stations=None: (
        np.concatenate([original(name, stations), np.array(
            [(2449999., "AA0001", 0., 0.), (2450002., "AA0001", 0., 0.)],
            dtype=original(name, stations).dtype)]) if name == "target" else original(name, stations))
    curve = WebSky.binnedLightCurve(query, None, bins=3)
    assert [item["index"] for item in curve["bins"]] == [1, 2]
    assert curve["epoch_jd"] == 2449999.
    assert (curve["x_min"], curve["x_max"]) == (2449999., 2450002.)


def test_no_references_is_explicit():
    query = FakeQuery()
    query.selectReferenceStars = lambda **kwargs: []
    with pytest.raises(ValueError, match="No reference stars"):
        WebSky.binnedLightCurve(query, None)


def test_selects_references_only_with_coincident_frames():
    query = FakeQuery()
    original = query._getObservations
    query._getObservations = lambda name, stations=None: (
        np.array([(2450002., "AA0001", 0., 0.)], dtype=original("target").dtype)
        if name == "reference" else original(name, stations))
    with pytest.raises(ValueError, match="No reference stars"):
        WebSky.binnedLightCurve(query, None, archived_names={"reference"})
    assert query.reference_names == []


def test_reference_selection_reports_selected_and_checked():
    curve = WebSky.binnedLightCurve(FakeQuery(), 1., archived_names={"reference"})
    assert curve["references"] == ["reference"]
    assert curve["reference_candidates_checked"] == ["reference"]


def test_array_matching_matches_frame_dictionary_for_duplicate_and_missing_frames():
    from Utils.StarPipeline.Query import Query

    def observations(rows):
        data = np.zeros(len(rows), dtype=Query.OBSERVATION_DTYPE)
        for i, (jd, station, magnitude) in enumerate(rows):
            data[i]["jd"] = jd
            data[i]["station"] = station
            data[i]["obs_mag"] = magnitude
            data[i]["cat_mag"] = 4.
        return data

    arrays = {
        "target": observations([(10., "AA0001", 5.), (12., "AA0001", 6.),
                                (10., "AA0001", 7.), (10., "BB0001", 3.),
                                (14., "AA0001", 8.), (15., "AA0001", float("nan"))]),
        "a": observations([(10., "AA0001", 4.5), (10., "AA0001", 5.),
                           (10., "BB0001", 3.), (12., "AA0001", float("nan")),
                           (15., "AA0001", 5.)]),
        "b": observations([(10., "AA0001", 6.), (12., "AA0001", 4.5),
                           (14., "CC0001", 5.)]),
    }
    query = object.__new__(Query)
    query.target_name, query.reference_names, query._frame_dict = "target", ["a", "b"], None
    query._getObservations = lambda name, stations=None: arrays[name]
    frames = query._buildFrameDictData()
    expected = {}
    for jd, stations in frames.items():
        for station, frame in stations.items():
            if "target" not in frame:
                continue
            refs = [frame[name]["residual"] for name in query.reference_names if name in frame]
            if refs:
                value = frame["target"]["residual"] - np.mean(refs)
                if np.isfinite(value):
                    expected[(jd, station)] = value
    jds, magnitudes, stations = WebSky._differentialArrays(arrays["target"], [arrays["a"], arrays["b"]])
    actual = {(jd, station): value for jd, station, value in zip(jds, stations, magnitudes)}
    assert actual.keys() == expected.keys()
    assert actual == pytest.approx(expected)


def test_array_path_loads_selected_observations_only_once():
    query = FakeQuery()
    original = query._getObservations
    calls = []

    def observations(name, stations=None):
        calls.append(name)
        return original(name, stations)

    query._getObservations = observations
    WebSky.binnedLightCurve(query, 1., archived_names={"reference"})
    assert calls == ["target", "reference"]


@pytest.mark.parametrize(("header", "expected"), [
    ("", False), ("gzip", True), ("br, GZIP;q=0.5", True),
    ("gzip;q=0", False), ("*;q=1, gzip;q=0", False), ("*;q=0.2", True),
    ("gzip;q=bogus", False), ("gzip;q=nan", False), ("gzip;q=1.1", False),
])
def test_gzip_negotiation(header, expected):
    assert WebApp._accepts_gzip(header) is expected


def test_json_gzip_http_responses(tmp_path):
    star = {"name": "target", "ra": 10., "dec": 0., "mag": 4.,
            "period_days": None, "period_source": None}
    cache = tmp_path / "cache"
    WebSkyCache.writeJson(cache / "index.json", {
        "version": WebSkyCache.CACHE_VERSION, "archive": str(tmp_path.resolve()), "stars": [star]
    })
    curve = WebSky.binnedLightCurve(FakeQuery(), None)
    WebSkyCache.writeJson(WebSkyCache.curvePath(cache, "target"), {
        "version": WebSkyCache.CACHE_VERSION, "name": "target", "star": star,
        "archive": str(tmp_path.resolve()), "curve": curve, "error": None, "built_at": 1,
    })
    handler = WebApp.create_handler(catalog(), tmp_path, tmp_path / "output", "user", "pass", cache)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    base = "http://127.0.0.1:{}".format(server.server_port)
    auth = "Basic " + base64.b64encode(b"user:pass").decode()

    def request(path, encoding, data=None, authorized=True):
        headers = {"Accept-Encoding": encoding, "Content-Type": "application/json"}
        if authorized:
            headers["Authorization"] = auth
        body = json.dumps(data).encode() if data is not None else None
        try:
            return urlopen(Request(base + path, data=body, headers=headers), timeout=5)
        except HTTPError as error:
            return error

    try:
        for path, data in [("/api/sky/stars", None), ("/api/sky/constellations", None),
                           ("/api/sky/query", {"name": "target"})]:
            with request(path, "gzip", data) as response:
                body = response.read()
                assert response.headers["Content-Encoding"] == "gzip"
                assert response.headers["Vary"] == "Accept-Encoding"
                assert int(response.headers["Content-Length"]) == len(body)
                compressed_payload = json.loads(gzip.decompress(body))
            with request(path, "gzip;q=0", data) as response:
                assert response.headers.get("Content-Encoding") is None
                assert json.load(response) == compressed_payload

        with request("/api/sky/stars", "gzip", authorized=False) as response:
            assert response.code == 401
            assert response.headers["WWW-Authenticate"].startswith("Basic")
            assert json.loads(gzip.decompress(response.read()))["error"] == "Authentication required"
        with request("/api/sky/query", "gzip", {"name": "missing"}) as response:
            assert response.code == 400
            assert "not in the sky index" in json.loads(gzip.decompress(response.read()))["error"]
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_local_debug_authentication_bypass(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("STARPIPELINE_WEB_USERNAME", raising=False)
    monkeypatch.delenv("STARPIPELINE_WEB_PASSWORD", raising=False)
    with pytest.raises(SystemExit) as error:
        WebApp.main(["--debug-no-auth", "--host", "0.0.0.0"])
    assert error.value.code == 2
    assert "requires --host 127.0.0.1" in capsys.readouterr().err
    with pytest.raises(SystemExit) as error:
        WebApp.main([])
    assert error.value.code == 2
    assert "STARPIPELINE_WEB_USERNAME" in capsys.readouterr().err

    cache = tmp_path / "cache"
    WebSkyCache.writeJson(cache / "index.json", {
        "version": WebSkyCache.CACHE_VERSION, "archive": str(tmp_path.resolve()), "stars": []
    })
    handler = WebApp.create_handler(catalog(), tmp_path, tmp_path / "output", "", "", cache,
                                    debug_no_auth=True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    base = "http://127.0.0.1:{}".format(server.server_port)
    try:
        with urlopen(base + "/api/sky/stars", timeout=5) as response:
            assert json.load(response)["stars"] == []
        body = json.dumps({"name": "missing"}).encode()
        with pytest.raises(HTTPError) as error:
            urlopen(Request(base + "/api/sky/query", data=body,
                           headers={"Content-Type": "application/json"}), timeout=5)
        assert error.value.code == 400
        server.server_address = ("0.0.0.0", server.server_port)
        with pytest.raises(HTTPError) as error:
            urlopen(base + "/api/sky/stars", timeout=5)
        assert error.value.code == 401
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_authenticated_sky_query_endpoints(tmp_path, monkeypatch):
    star = {"name": "target", "ra": 10., "dec": 0., "mag": 4.,
            "period_days": None, "period_source": None}
    reference = {"name": "reference", "ra": 10., "dec": 0., "mag": 4.,
                 "period_days": None, "period_source": None}
    calls = []

    class Model:
        def expectedMagnitude(self, ra, dec, dates):
            calls.append((ra, dec, dates.copy()))
            return np.full_like(dates, 4.25)

        def nearestStar(self, ra, dec):
            return SimpleNamespace(name="GCVS target")

    monkeypatch.setattr(WebApp, "_default_gcvs_catalog", lambda: Model())
    monkeypatch.setattr(WebApp, "getStationCoordinates", lambda names: {"AA0001": (10., 20.)})
    monkeypatch.setattr(WebApp, "_world_coastline_segments", lambda: [[[-1, 0], [1, 0]]])
    monkeypatch.setattr(WebApp, "Query", lambda *args, **kwargs: FakeQuery())
    cache = tmp_path / "cache"
    WebSkyCache.writeJson(cache / "index.json", {
        "version": WebSkyCache.CACHE_VERSION, "archive": str(tmp_path.resolve()), "stars": [star, reference]
    })
    handler = WebApp.create_handler(catalog(), tmp_path, tmp_path / "output", "user", "pass", cache)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    base = "http://127.0.0.1:{}".format(server.server_port)
    auth = "Basic " + base64.b64encode(b"user:pass").decode()

    def request(path, data=None):
        body = json.dumps(data).encode() if data is not None else None
        headers = {"Authorization": auth, "Content-Type": "application/json"}
        with urlopen(Request(base + path, data=body, headers=headers), timeout=5) as response:
            return json.load(response)

    try:
        with pytest.raises(HTTPError) as error:
            urlopen(base + "/api/sky/stars", timeout=5)
        assert error.value.code == 401
        constellation_data = request("/api/sky/constellations")
        assert len(constellation_data["lines"]) > 600
        assert len(constellation_data["boundaries"]) > 12000
        assert request("/api/sky/stars")["stars"] == []
        with pytest.raises(HTTPError) as error:
            request("/api/sky/query", {"name": "../invalid"})
        assert error.value.code == 400
        with pytest.raises(HTTPError) as error:
            request("/api/sky/query", {"name": "target"})
        assert error.value.code == 503
        legacy = WebSky.binnedLightCurve(FakeQuery(), 1., bins=100)
        legacy.update(x_min=-0.5, x_max=0.5)
        WebSkyCache.writeJson(WebSkyCache.curvePath(cache, "target"), {
            "version": WebSkyCache.CACHE_VERSION, "name": "target", "star": star,
            "archive": str(tmp_path.resolve()), "curve": legacy, "error": None, "built_at": 1,
        })
        with pytest.raises(HTTPError) as error:
            request("/api/sky/query", {"name": "target"})
        assert error.value.code == 503
        assert "Three-period" in error.value.read().decode()
        assert request("/api/sky/stars")["stars"] == []
        curve = WebSky.binnedLightCurve(FakeQuery(), None)
        WebSkyCache.writeJson(WebSkyCache.curvePath(cache, "target"), {
            "version": WebSkyCache.CACHE_VERSION, "name": "target", "star": star,
            "archive": str(tmp_path.resolve()), "curve": curve, "error": None, "built_at": 1,
        })
        result = request("/api/sky/query", {"name": "target"})
        assert result["curve"]["bin_count"] == 1000
        assert result["curve"]["bins"][0]["stations"][0]["station"] == "AA0001"
        assert result["curve"]["bins"][0]["mean"] == pytest.approx(2.)
        assert result["star"] == star
        assert result["prediction"] is None
        assert result["warning"] is None
        assert request("/api/sky/stars")["stars"] == [star]
        assert WebSkyCache.readIndex(cache, tmp_path)["stars"] == [star, reference]
        selection = {"name": "target", "bin_index": curve["bins"][0]["index"],
                     "stations": ["AA0001", "BB0001"]}
        with pytest.raises(HTTPError) as error:
            urlopen(Request(base + "/api/sky/station-curves",
                           data=json.dumps(selection).encode(),
                           headers={"Content-Type": "application/json"}), timeout=5)
        assert error.value.code == 401
        individual = request("/api/sky/station-curves", selection)
        assert individual["catalog_magnitude"] == 4.
        assert individual["references"] == ["reference"]
        assert [item["station"] for item in individual["stations"]] == selection["stations"]
        assert individual["stations"][0]["bins"][-1]["x"] == 2450001.
        assert individual["stations"][1]["bins"][0]["mean"] == 3.
        class MissingStationQuery(FakeQuery):
            def _getObservations(self, name, stations=None):
                observations = super()._getObservations(name, stations)
                return observations[observations["station"] != "BB0001"]

        monkeypatch.setattr(WebApp, "Query", lambda *args, **kwargs: MissingStationQuery())
        individual = request("/api/sky/station-curves", selection)
        assert individual["stations"][1]["bins"] == []
        with pytest.raises(HTTPError) as error:
            request("/api/sky/station-curves", {**selection, "stations": ["BB0001"]})
        assert error.value.code == 400
        assert "No differential observations" in error.value.read().decode()
        monkeypatch.setattr(WebApp, "Query", lambda *args, **kwargs: FakeQuery())
        for invalid in ([], ["AA0001", "AA0001"], [["AA0001"]], ["CC0001"]):
            with pytest.raises(HTTPError) as error:
                request("/api/sky/station-curves", {**selection, "stations": invalid})
            assert error.value.code == 400
        with pytest.raises(HTTPError) as error:
            request("/api/sky/station-curves", {**selection, "bin_index": True})
        assert error.value.code == 400
        with pytest.raises(HTTPError) as error:
            request("/api/sky/station-curves", {**selection, "name": "../invalid"})
        assert error.value.code == 400
        folded = WebSky.binnedLightCurve(FakeQuery(), 2., bins=100)
        cached = WebSkyCache.readCurve(cache, "target")
        cached["curve"] = folded
        WebSkyCache.writeJson(WebSkyCache.curvePath(cache, "target"), cached)
        predicted = request("/api/sky/query", {"name": "target"})["prediction"]
        assert predicted["name"] == "GCVS target"
        assert len(predicted["points"]) == 1001
        assert predicted["points"][0] == [-1.5, 4.25]
        assert predicted["points"][-1] == [1.5, 4.25]
        assert calls[0][2][0] == pytest.approx(folded["epoch_jd"] - 3.)
        def unavailable():
            raise FileNotFoundError("missing GCVS catalogue")

        monkeypatch.setattr(WebApp, "_default_gcvs_catalog", unavailable)
        unavailable_result = request("/api/sky/query", {"name": "target"})
        assert unavailable_result["prediction"] is None
        assert "missing GCVS catalogue" in unavailable_result["prediction_warning"]
        station_map = request("/api/sky/stations", {"stations": ["AA0001", "BB0001"]})
        assert station_map["coordinates"] == {"AA0001": [10., 20.]}
        assert station_map["missing"] == ["BB0001"]
        assert station_map["coastlines"] == [[[-1, 0], [1, 0]]]
        cached = WebSkyCache.readCurve(cache, "target")
        cached["star"]["mag"] = 6.
        WebSkyCache.writeJson(WebSkyCache.curvePath(cache, "target"), cached)
        stale = request("/api/sky/query", {"name": "target"})
        assert stale["star"]["mag"] == 6.
        assert stale["warning"] is None
        del cached["star"]["mag"]
        WebSkyCache.writeJson(WebSkyCache.curvePath(cache, "target"), cached)
        with pytest.raises(HTTPError) as error:
            request("/api/sky/query", {"name": "target"})
        assert error.value.code == 503
        assert "catalogue magnitude unavailable" in error.value.read().decode()
        assert request("/api/sky/stars")["stars"] == []
        folded_selection = {**selection, "bin_index": folded["bins"][0]["index"]}
        with pytest.raises(HTTPError) as error:
            request("/api/sky/station-curves", folded_selection)
        assert error.value.code == 503
        cached["star"] = star
        cached["error"] = "rebuild failed"
        WebSkyCache.writeJson(WebSkyCache.curvePath(cache, "target"), cached)
        assert request("/api/sky/query", {"name": "target"})["warning"] == "rebuild failed"
        assert request("/api/sky/stars")["stars"] == [star]
        cached["archive"] = "/another/archive"
        WebSkyCache.writeJson(WebSkyCache.curvePath(cache, "target"), cached)
        assert request("/api/sky/stars")["stars"] == []
        cached["archive"] = str(tmp_path.resolve())
        cached["curve"] = None
        WebSkyCache.writeJson(WebSkyCache.curvePath(cache, "target"), cached)
        assert request("/api/sky/stars")["stars"] == []
        WebSkyCache.curvePath(cache, "target").write_text("invalid json")
        assert request("/api/sky/stars")["stars"] == []
        with pytest.raises(HTTPError) as error:
            request("/api/sky/query", {"name": "target"})
        assert error.value.code == 503
        with pytest.raises(HTTPError) as error:
            request("/api/sky/station-curves", selection)
        assert error.value.code == 503
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_sky_view_loads_in_browser(tmp_path, monkeypatch):
    chromium = shutil.which("chromium") or shutil.which("google-chrome")
    if not chromium:
        pytest.skip("Chromium is not installed")
    monkeypatch.setattr(WebApp, "getStationCoordinates", lambda names: {"AA0001": (10., 20.)})
    monkeypatch.setattr(WebApp, "_world_coastline_segments", lambda: [[[-180, 0], [180, 0]]])
    monkeypatch.setattr(WebApp, "Query", lambda *args, **kwargs: FakeQuery())
    star = {"name": "target", "ra": 20., "dec": 80., "mag": 4.,
            "period_days": None, "period_source": None}
    cache = tmp_path / "cache"
    WebSkyCache.writeJson(cache / "index.json", {
        "version": WebSkyCache.CACHE_VERSION, "archive": str(tmp_path.resolve()), "stars": [star]
    })
    curve = WebSky.binnedLightCurve(FakeQuery(), None)
    curve["period_source"] = None
    WebSkyCache.writeJson(WebSkyCache.curvePath(cache, "target"), {
        "version": WebSkyCache.CACHE_VERSION, "name": "target", "star": star,
        "archive": str(tmp_path.resolve()), "curve": curve, "error": None, "built_at": 1,
    })
    handler = WebApp.create_handler(catalog(), tmp_path, tmp_path / "output", "user", "pass", cache)
    map_requests = []

    class ProbeHandler(handler):
        def _authorized(self):
            return True

        def do_GET(self):
            if self.path in ("/api/sky/stars", "/api/sky/constellations"):
                map_requests.append(self.path)
            if self.path != "/probe":
                return super().do_GET()
            body = b"""<!doctype html><body><p id="result">WAIT</p>
            <iframe src="/sky" style="width: 800px; height: 500px"></iframe>
            <script>
            const frame = document.querySelector('iframe');
            const timer = setInterval(() => {
              const doc = frame.contentDocument;
              if (!doc || !doc.getElementById('map-view') || doc.getElementById('map-view').hidden) return;
              clearInterval(timer);
              const canvas = doc.getElementById('sky').getBoundingClientRect();
              const win = frame.contentWindow;
              const button = doc.getElementById('map-menu-button');
              const controls = doc.getElementById('map-controls');
              const initiallyHidden = controls.hidden;
              const input = doc.getElementById('find-star');
              input.value = 'old search';
              const shortcut = new win.KeyboardEvent('keydown', {key: 'f', ctrlKey: true,
                bubbles: true, cancelable: true});
              doc.dispatchEvent(shortcut);
              const shortcutOpened = shortcut.defaultPrevented && !controls.hidden &&
                button.getAttribute('aria-expanded') === 'true' && doc.activeElement === input &&
                input.selectionStart === 0 && input.selectionEnd === input.value.length;
              const repeatShortcut = new win.KeyboardEvent('keydown', {key: 'F', ctrlKey: true,
                bubbles: true, cancelable: true});
              input.dispatchEvent(repeatShortcut);
              const shortcutStayedOpen = repeatShortcut.defaultPrevented && !controls.hidden;
              let opened = null;
              win.open = url => { opened = url; };
              input.value = 'target';
              input.dispatchEvent(new Event('input'));
              input.dispatchEvent(new Event('change'));
              const state = win.eval(`({
                fov: camera.fov, forward: camera.forward,
                point: visibleStars.find(item => item.star.name === 'target')
              })`);
              const centered = state.point && Math.abs(state.point.x - canvas.width / 2) < 1e-6 &&
                Math.abs(state.point.y - canvas.height / 2) < 1e-6 && state.fov === 5;
              const noOpen = opened === null && doc.getElementById('curve-view').hidden;
              const canvasElement = doc.getElementById('sky');
              canvasElement.setPointerCapture = () => {};
              const options = {pointerId: 1, bubbles: true,
                clientX: canvas.left + canvas.width / 2, clientY: canvas.top + canvas.height / 2};
              canvasElement.dispatchEvent(new win.PointerEvent('pointermove', options));
              const readout = doc.getElementById('sky-coordinates');
              const initialCoordinates = readout.textContent === 'RA: 20.000\\u00b0  Dec: 80.000\\u00b0';
              const corner = {...options, clientX: canvas.left + 20, clientY: canvas.top + 20};
              canvasElement.dispatchEvent(new win.PointerEvent('pointermove', corner));
              const movedCoordinates = readout.textContent !== 'RA: 20.000\\u00b0  Dec: 80.000\\u00b0' &&
                readout.textContent.startsWith('RA: ');
              canvasElement.dispatchEvent(new win.PointerEvent('pointerleave', corner));
              const hiddenCoordinates = readout.textContent === '';
              const touch = (type, id, x, y) => canvasElement.dispatchEvent(
                new win.PointerEvent(type, {pointerId: id, pointerType: 'touch', bubbles: true,
                  clientX: canvas.left + x, clientY: canvas.top + y}));
              const cx = canvas.width / 2, cy = canvas.height / 2;
              const evaluate = expression => win.eval(expression);
              const context = canvasElement.getContext('2d'), texts = [];
              const originalFillText = context.fillText;
              context.fillText = function(text, ...args) {
                texts.push(text); return originalFillText.call(this, text, ...args);
              };
              evaluate('SkyGeometry.center(camera, 20, 80, 8); drawMap()');
              const noLabelsAtEight = !texts.includes('target');
              texts.length = 0;
              evaluate('SkyGeometry.center(camera, 20, 80, 7.999); drawMap()');
              const labelsBelowEight = texts.includes('target');
              context.fillText = originalFillText;
              evaluate('SkyGeometry.center(camera, 20, 80, 5); drawMap()');
              const beforePinch = evaluate(`SkyGeometry.ray(${cx + 25}, ${cy}, camera, ${canvas.width}, ${canvas.height})`);
              touch('pointerdown', 1, cx, cy);
              touch('pointerdown', 2, cx + 50, cy);
              touch('pointermove', 2, cx + 100, cy);
              const afterPinch = evaluate(`SkyGeometry.ray(${cx + 50}, ${cy}, camera, ${canvas.width}, ${canvas.height})`);
              const zoomedIn = evaluate('camera.fov') < 5 &&
                beforePinch.reduce((sum, v, i) => sum + v * afterPinch[i], 0) > 1 - 1e-8;
              touch('pointermove', 2, cx + 25, cy);
              const zoomedOut = evaluate('camera.fov') > 5;
              touch('pointermove', 2, cx + 0.00001, cy);
              const maxZoom = evaluate('camera.fov') === 90;
              touch('pointermove', 2, cx + 10000000, cy);
              const minZoom = evaluate('camera.fov') === .1;
              touch('pointerup', 2, cx + 10000000, cy);
              const beforePan = evaluate('camera.forward.slice()');
              touch('pointermove', 1, cx + 50, cy);
              const afterPan = evaluate('camera.forward.slice()');
              const continuedPan = beforePan.some((v, i) => Math.abs(v - afterPan[i]) > 1e-9);
              touch('pointerup', 1, cx + 50, cy);
              const pinchDidNotOpen = win.location.search === '';
              evaluate('SkyGeometry.center(camera, 20, 80, 5); drawMap()');
              touch('pointerdown', 1, cx, cy);
              touch('pointerdown', 2, cx + 50, cy);
              touch('pointercancel', 2, cx + 50, cy);
              touch('pointerup', 1, cx, cy);
              const cancelledDidNotOpen = win.location.search === '';
              evaluate('SkyGeometry.center(camera, 20, 80, 5); drawMap()');
              const passed = canvas.left === 0 && canvas.top === 0 &&
                canvas.width === win.innerWidth && canvas.height === win.innerHeight &&
                doc.getElementById('status').textContent === '' &&
                win.getComputedStyle(doc.getElementById('page-nav')).display === 'none' &&
                initiallyHidden && shortcutOpened && shortcutStayedOpen && controls.hidden &&
                button.getAttribute('aria-expanded') === 'false' &&
                centered && noOpen && opened === null && initialCoordinates &&
                movedCoordinates && hiddenCoordinates && zoomedIn && zoomedOut && maxZoom &&
                minZoom && continuedPan && pinchDidNotOpen && cancelledDidNotOpen &&
                noLabelsAtEight && labelsBelowEight;
              if (!passed) { document.getElementById('result').textContent = 'FAIL: map'; return; }
              canvasElement.dispatchEvent(new win.PointerEvent('pointerdown', options));
              canvasElement.dispatchEvent(new win.PointerEvent('pointerup', options));
              const curveTimer = setInterval(() => {
                const current = frame.contentDocument;
                if (!current || frame.contentWindow.location.search !== '?star=target' ||
                    !current.getElementById('curve-view') || current.getElementById('curve-view').hidden) return;
                clearInterval(curveTimer);
                const curveWin = frame.contentWindow, graph = current.getElementById('curve');
                const curveShortcut = new curveWin.KeyboardEvent('keydown', {key: 'f', ctrlKey: true,
                  bubbles: true, cancelable: true});
                current.dispatchEvent(curveShortcut);
                if (curveShortcut.defaultPrevented) {
                  document.getElementById('result').textContent = 'FAIL: curve shortcut'; return;
                }
                const graphContext = graph.getContext('2d'), graphTexts = [];
                const yTicks = [], graphBounds = [], graphRectStroke = graphContext.strokeRect;
                graphContext.strokeRect = function(x, y, width, height) {
                  graphBounds.push({y, height}); return graphRectStroke.call(this, x, y, width, height);
                };
                const graphFillText = graphContext.fillText;
                const pathSegments = [], graphBeginPath = graphContext.beginPath, dotColors = [];
                const graphMoveTo = graphContext.moveTo, graphLineTo = graphContext.lineTo;
                let path = [];
                graphContext.beginPath = function() { path = []; return graphBeginPath.call(this); };
                graphContext.moveTo = function(x, y) {
                  path.push(['move', x, y]); return graphMoveTo.call(this, x, y);
                };
                graphContext.lineTo = function(x, y) {
                  path.push(['line', x, y]); return graphLineTo.call(this, x, y);
                };
                const graphStroke = graphContext.stroke;
                graphContext.stroke = function() {
                  pathSegments.push({segments: path.slice(), color: this.strokeStyle});
                  return graphStroke.call(this);
                };
                const graphFill = graphContext.fill;
                graphContext.fill = function() {
                  dotColors.push(this.fillStyle); return graphFill.call(this);
                };
                graphContext.fillText = function(text, ...args) {
                  graphTexts.push(text);
                  if (this.textAlign === 'right') yTicks.push({value: Number(text), y: args[1] - 4});
                  return graphFillText.call(this, text, ...args);
                };
                curveWin.eval('drawCurve()');
                const plotted = curveWin.eval('points');
                const connected = pathSegments.some(path => path.color === '#ff7f0e' &&
                  path.segments.length === plotted.length &&
                  path.segments.every((segment, i) => segment[0] === (i ? 'line' : 'move') &&
                    Math.abs(segment[1] - plotted[i].x) < 1e-8 &&
                    Math.abs(segment[2] - plotted[i].y) < 1e-8));
                const errorBars = pathSegments.filter(path => path.segments.length === 6);
                const colorsCorrect = dotColors.length === plotted.length &&
                  dotColors.every(color => color === '#000000') &&
                  errorBars.length > 0 && errorBars.every(path => path.color === '#c0c0c0');
                const curveReference = pathSegments.find(path => path.color === 'rgba(200, 0, 0, 0.4)' &&
                  path.segments.length === 2 && path.segments[0][2] === path.segments[1][2]);
                const zero = yTicks.find(tick => tick.value === 0);
                const spacing = yTicks[1].value - yTicks[0].value;
                const axisCases = curveWin.eval(`[
                  [0, .1, 1], [.001, .0005, 4], [.3, .1, 1],
                  [.7, .2, 1], [.9, .25, 2], [1.3, .5, 1], [30, 10, 0]
                ].every(([offset, step, decimals]) => {
                  const axis = magnitudeAxis(offset);
                  return Math.abs(axis.step - step) < step * 1e-10 && axis.decimals === decimals &&
                         axis.step * 4 >= offset * 1.1 - 1e-10;
                })`);
                const ticksCorrect = axisCases && yTicks.length === 9 && yTicks.every((tick, i) =>
                  !i || (Math.abs(tick.value - yTicks[i - 1].value - spacing) < 1e-8 &&
                         tick.y - yTicks[i - 1].y >= 15)) &&
                  Math.abs(yTicks[0].value + yTicks[yTicks.length - 1].value) < 1e-8 &&
                  zero && Math.abs(zero.y - (graphBounds[0].y + graphBounds[0].height / 2)) < 1e-8 &&
                  curveReference && Math.abs(curveReference.segments[0][2] - zero.y) < 1e-8;
                const plotCorrect = ticksCorrect &&
                  graphTexts.includes('Magnitude relative to catalogue') &&
                  current.getElementById('curve-info').textContent.includes('Catalogue magnitude: 4.000') &&
                  connected && colorsCorrect && curveReference;
                pathSegments.length = 0; yTicks.length = 0; graphBounds.length = 0;
                curveWin.eval("prediction = {name: 'test', points: [[2450000, 4], [2450001, 12]]}; drawCurve()");
                const predictedLine = pathSegments.some(path => path.color === '#9467bd' &&
                  path.segments.length === 2 && path.segments.every(segment =>
                    segment[2] >= graphBounds[0].y &&
                    segment[2] <= graphBounds[0].y + graphBounds[0].height)) &&
                  yTicks.length === 9 && yTicks[0].value <= -8 && yTicks[8].value >= 8;
                curveWin.eval('prediction = null; drawCurve()');
                const point = curveWin.eval('points[0]');
                const graphRect = graph.getBoundingClientRect();
                graph.dispatchEvent(new curveWin.MouseEvent('click', {bubbles: true,
                  clientX: graphRect.left + point.x, clientY: graphRect.top + point.y}));
                const rows = current.querySelectorAll('#station-table tr');
                const binCorrect = current.getElementById('bin-title').textContent.includes('mean 6.00000') &&
                  rows[0].cells[1].textContent === '5.00000' &&
                  rows[1].cells[1].textContent === '7.00000' &&
                  rows[0].cells[2].textContent === 'not estimable';
                const stationContext = current.getElementById('station-chart').getContext('2d');
                const stationText = stationContext.fillText, positions = [], stationLabels = [], chartText = [];
                const stationArc = stationContext.arc, dots = [];
                stationContext.arc = function(x, y, ...rest) {
                  dots.push(x); return stationArc.call(this, x, y, ...rest);
                };
                const stationRect = stationContext.strokeRect, bounds = [];
                const stationMove = stationContext.moveTo, stationLine = stationContext.lineTo;
                const stationStroke = stationContext.stroke, referenceLines = [];
                let lineStart, lineEnd;
                stationContext.moveTo = function(x, y) {
                  lineStart = [x, y]; return stationMove.call(this, x, y);
                };
                stationContext.lineTo = function(x, y) {
                  lineEnd = [x, y]; return stationLine.call(this, x, y);
                };
                stationContext.stroke = function() {
                  if (this.strokeStyle === 'rgba(200, 0, 0, 0.4)') {
                    referenceLines.push({start: lineStart, end: lineEnd});
                  }
                  return stationStroke.call(this);
                };
                stationContext.strokeRect = function(x, y, width, height) {
                  bounds.push([x, x + width]); return stationRect.call(this, x, y, width, height);
                };
                stationContext.fillText = function(text, x, y, ...rest) {
                  chartText.push(text);
                  if (/^-?\\d+\\.\\d{3}$/.test(text)) {
                    positions.push({left: x - this.measureText(text).width, align: this.textAlign});
                  }
                  if (text === 'AA0001' || text === 'BB0001') {
                    stationLabels.push({text, x: this.getTransform().e / curveWin.devicePixelRatio});
                  }
                  return stationText.call(this, text, x, y, ...rest);
                };
                curveWin.eval('drawStationChart()');
                const axisSpacing = positions.length === 5 &&
                  positions.every(position => position.align === 'right' && position.left >= 35);
                const stationLayout = bounds.length === 1 && dots.length === 2 &&
                  dots.every(x => x > bounds[0][0] && x < bounds[0][1]) &&
                  stationLabels.map(label => label.text).join(',') === 'AA0001,BB0001' &&
                  stationLabels.every((label, i) => Math.abs(label.x - dots[i]) < 1e-8);
                const referenceLine = referenceLines.length === 1 &&
                  referenceLines[0].start[0] === bounds[0][0] &&
                  referenceLines[0].end[0] === bounds[0][1] &&
                  referenceLines[0].start[1] === referenceLines[0].end[1] &&
                  referenceLines[0].start[1] > 25 &&
                  referenceLines[0].start[1] < current.getElementById('station-chart').getBoundingClientRect().height - 100 &&
                  chartText.includes('Catalogue magnitude: 4.000');
                if (!plotCorrect || !predictedLine || !binCorrect || !axisSpacing || !stationLayout || !referenceLine) {
                  document.getElementById('result').textContent = 'FAIL: curve ' +
                    JSON.stringify({plotCorrect, ticksCorrect, binCorrect, axisSpacing, stationLayout, bounds, dots, stationLabels}); return;
                }
                const mapTimer = setInterval(() => {
                  if (current.getElementById('station-map-status').textContent === 'Loading station map\\u2026') return;
                  clearInterval(mapTimer);
                  if (current.getElementById('station-map-status').textContent !== 'Coordinates unavailable: BB0001') {
                    document.getElementById('result').textContent = 'FAIL: station map'; return;
                  }
                  const mapContext = current.getElementById('station-map').getContext('2d');
                  const mapText = mapContext.fillText, mapArc = mapContext.arc, mapLabels = [], mapDots = [];
                  mapContext.fillText = function(text, ...args) {
                    mapLabels.push(text); return mapText.call(this, text, ...args);
                  };
                  mapContext.arc = function(...args) { mapDots.push(args); return mapArc.call(this, ...args); };
                  curveWin.eval('drawStationMap()');
                  const checks = current.querySelectorAll('#station-table input[type=checkbox]');
                  const button = current.getElementById('plot-stations');
                  button.click();
                  if (mapLabels.length || mapDots.length !== 1 || checks.length !== 2 ||
                      !current.getElementById('individual-status').textContent.includes('Select at least one')) {
                    document.getElementById('result').textContent = 'FAIL: selection or map labels'; return;
                  }
                  checks.forEach(input => { input.checked = true; input.dispatchEvent(new Event('change', {bubbles: true})); });
                  button.click();
                  const individualTimer = setInterval(() => {
                    if (current.getElementById('individual-status').textContent === 'Loading individual light curves\\u2026') return;
                    clearInterval(individualTimer);
                    const individual = current.getElementById('individual-view');
                    const legend = current.getElementById('individual-legend');
                    const series = curveWin.eval('individualCurves');
                    if (individual.hidden || !series || series.stations.length !== 2 ||
                        legend.children.length !== 2 || legend.children[0].textContent.trim() !== 'AA0001' ||
                        legend.children[1].textContent.trim() !== 'BB0001') {
                      document.getElementById('result').textContent = 'FAIL: individual curves ' +
                        current.getElementById('individual-status').textContent; return;
                    }
                    const ctx = current.getElementById('individual-chart').getContext('2d');
                    const text = ctx.fillText, arc = ctx.arc, texts = [], colors = [];
                    ctx.fillText = function(value, ...args) { texts.push(value); return text.call(this, value, ...args); };
                    ctx.arc = function(...args) { colors.push(this.fillStyle); return arc.call(this, ...args); };
                    curveWin.eval('drawIndividualCurves()');
                    if (!texts.includes('Julian date') || !texts.includes('Catalogue-referenced magnitude') ||
                        !colors.includes('#0072b2') || !colors.includes('#d55e00')) {
                      document.getElementById('result').textContent = 'FAIL: individual chart'; return;
                    }
                    curveWin.eval(`window.savedJson = json; window.pendingStationResponse = null;
                      json = () => new Promise(resolve => { window.pendingStationResponse = resolve; });`);
                    button.click();
                    checks[0].checked = false;
                    checks[0].dispatchEvent(new Event('change', {bubbles: true}));
                    curveWin.pendingStationResponse(series);
                    setTimeout(() => {
                      if (!individual.hidden || current.getElementById('individual-status').textContent) {
                        document.getElementById('result').textContent = 'FAIL: stale station response'; return;
                      }
                      curveWin.eval('json = window.savedJson');
                      current.querySelector('#page-nav a[href="/sky"]').click();
                      const returnTimer = setInterval(() => {
                        const restored = frame.contentDocument;
                        if (frame.contentWindow.location.pathname !== '/sky' ||
                            frame.contentWindow.location.search || !restored.getElementById('map-view') ||
                            restored.getElementById('map-view').hidden) return;
                        clearInterval(returnTimer);
                        if (restored !== doc || Math.abs(curveWin.eval('camera.fov') - 5) > 1e-8) {
                          document.getElementById('result').textContent = 'FAIL: map reloaded'; return;
                        }
                        curveWin.history.back();
                        const backTimer = setInterval(() => {
                          if (curveWin.location.search !== '?star=target' || current.getElementById('curve-view').hidden) return;
                          clearInterval(backTimer);
                          curveWin.history.forward();
                          const forwardTimer = setInterval(() => {
                            if (curveWin.location.search || current.getElementById('map-view').hidden) return;
                            clearInterval(forwardTimer);
                            document.getElementById('result').textContent = 'PASS';
                          }, 50);
                        }, 50);
                      }, 50);
                    }, 0);
                  }, 50);
                }, 50);
              }, 50);
            }, 50);
            </script></body>"""
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), ProbeHandler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        result = subprocess.run(
            [chromium, "--headless", "--disable-gpu", "--disable-dev-shm-usage",
             "--virtual-time-budget=10000", "--dump-dom",
             "http://127.0.0.1:{}/probe".format(server.server_port)],
            capture_output=True, text=True, timeout=30, check=True,
        )
        assert '<p id="result">PASS</p>' in result.stdout, result.stdout + result.stderr
        assert sorted(map_requests) == ["/api/sky/constellations", "/api/sky/stars"]
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_worker_skips_existing_curves_after_observation_and_metadata_changes(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    root.mkdir()
    cache = tmp_path / "cache"
    stars = [
        {"name": "target", "ra": 10., "dec": 0., "mag": 4., "period_days": 1., "period_source": "test"},
        {"name": "reference", "ra": 10.04, "dec": 0., "mag": 4., "period_days": None, "period_source": None},
    ]
    for star in stars:
        station = root / star["name"] / "AA0001"
        station.mkdir(parents=True)
        (station / "session.npy").write_bytes(b"old")
    monkeypatch.setattr(BuildWebSky, "skyStars", lambda *args: stars)
    monkeypatch.setattr(BuildWebSky, "Query", lambda *args, **kwargs: FakeQuery())
    monkeypatch.setattr(BuildWebSky, "_referenceCandidates", lambda query, names: [
        ("reference", 10., 0., 4., .1, 0, 0, 0)
    ])
    calls = []

    def build(query, period, **kwargs):
        calls.append(period)
        return {"bins": [], "references": ["reference"],
                "reference_candidates_checked": [candidate[0] for candidate in kwargs["candidates"]]}

    monkeypatch.setattr(BuildWebSky, "binnedLightCurve", build)
    assert BuildWebSky.buildPass(catalog(), root, cache, []) == (2, 0)
    assert len(WebSkyCache.readIndex(cache, root)["stars"]) == 2
    assert WebSkyCache.curvePath(cache, "reference").exists()
    assert calls == [1., None]
    original = WebSkyCache.curvePath(cache, "target").read_bytes()
    assert BuildWebSky.buildPass(catalog(), root, cache, []) == (0, 0)
    (root / "reference" / "AA0001" / "session.npy").write_bytes(b"new observation")
    assert BuildWebSky.buildPass(catalog(), root, cache, []) == (0, 0)
    stars[0]["period_days"] = 2.
    assert BuildWebSky.buildPass(catalog(), root, cache, []) == (0, 0)
    assert len(calls) == 2
    assert WebSkyCache.curvePath(cache, "target").read_bytes() == original
    assert WebSkyCache.readIndex(cache, root)["stars"][0]["period_days"] == 2.
    assert WebSkyCache.readCurve(cache, "target")["curve"]["period_source"] == "test"
    stars[1]["period_days"] = 3.
    assert BuildWebSky.buildPass(catalog(), root, cache, []) == (0, 0)
    assert WebSkyCache.curvePath(cache, "reference").exists()


def test_worker_selects_missing_star_without_restricting_reference_index(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    root.mkdir()
    cache = tmp_path / "cache"
    stars = [
        {"name": "target", "ra": 10., "dec": 0., "mag": 4., "period_days": 1., "period_source": "test"},
        {"name": "reference", "ra": 10.04, "dec": 0., "mag": 4., "period_days": None, "period_source": None},
    ]
    for star in stars:
        (root / star["name"]).mkdir()
    monkeypatch.setattr(BuildWebSky, "skyStars", lambda *args: stars)
    monkeypatch.setattr(BuildWebSky, "Query", lambda *args, **kwargs: SimpleNamespace(target_name=kwargs["target_name"]))
    candidate_indexes, builds = [], []

    def candidates(query, names):
        candidate_indexes.append(set(names))
        other = "target" if query.target_name == "reference" else "reference"
        return [(other,)]

    def build(query, period, **kwargs):
        builds.append((query.target_name, period, kwargs["bins"], set(kwargs["archived_names"])))
        return {"bins": [], "references": [kwargs["candidates"][0][0]],
                "reference_candidates_checked": [kwargs["candidates"][0][0]]}

    monkeypatch.setattr(BuildWebSky, "_referenceCandidates", candidates)
    monkeypatch.setattr(BuildWebSky, "binnedLightCurve", build)
    assert BuildWebSky.buildPass(catalog(), root, cache, [], star_name="target") == (1, 0)
    assert not WebSkyCache.curvePath(cache, "reference").exists()
    assert BuildWebSky.buildPass(catalog(), root, cache, [], star_name="target") == (0, 0)
    assert BuildWebSky.buildPass(catalog(), root, cache, [], star_name="reference") == (1, 0)
    assert BuildWebSky.buildPass(catalog(), root, cache, [], star_name="reference") == (0, 0)
    assert builds == [
        ("target", 1., 100, {"target", "reference"}),
        ("reference", None, 1000, {"target", "reference"}),
    ]
    assert all(names == {"target", "reference"} for names in candidate_indexes)
    assert len(WebSkyCache.readIndex(cache, root)["stars"]) == 2
    assert WebSkyCache.readCurve(cache, "reference")["curve"]["period_source"] is None
    with pytest.raises(ValueError, match="Star is not in the sky index"):
        BuildWebSky.buildPass(catalog(), root, cache, [], star_name="../missing")
    assert len(builds) == 2


def test_worker_star_command_line_forwards_selection(tmp_path, monkeypatch):
    monkeypatch.setattr(BuildWebSky.cr, "parse", lambda config: object())
    monkeypatch.setattr(BuildWebSky, "Catalog", lambda config: object())
    monkeypatch.setattr(BuildWebSky, "_load_variable_stars", lambda: ([], 0))
    calls = []

    def build(*args, **kwargs):
        calls.append(kwargs["star_name"])
        return (1, 0)

    monkeypatch.setattr(BuildWebSky, "buildPass", build)
    assert BuildWebSky.main(["--once", "--star", "target name", "--cache-dir", str(tmp_path)]) == 0
    assert calls == ["target name"]


def test_worker_skips_candidate_search_and_fingerprinting_for_existing_curve(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    root.mkdir()
    cache = tmp_path / "cache"
    names = ["target", "unmatched", "ref1", "ref2", "ref3", "ref4", "ref5", "later"]
    stars = [{"name": name, "ra": 10., "dec": 0., "mag": 4.,
              "period_days": 1. if name == "target" else None, "period_source": "test"}
             for name in names]
    for name in names:
        (root / name).mkdir()
        (root / name / "session.npy").write_bytes(b"old")
    monkeypatch.setattr(BuildWebSky, "skyStars", lambda *args: stars[:1])
    monkeypatch.setattr(BuildWebSky, "Query", lambda *args, **kwargs: FakeQuery())
    candidate_names = names[1:]
    candidate_calls = []

    def candidates(query, archived):
        candidate_calls.append(True)
        return [(name,) for name in candidate_names]

    def curve(query, period, **kwargs):
        selected = kwargs["candidates"]
        checked = [item[0] for item in selected[:6]]
        return {"bins": [], "references": checked[1:],
                "reference_candidates_checked": checked}

    monkeypatch.setattr(BuildWebSky, "_referenceCandidates", candidates)
    monkeypatch.setattr(BuildWebSky, "binnedLightCurve", curve)
    original = BuildWebSky._starFingerprint
    fingerprints = []

    def fingerprint(path):
        fingerprints.append(path.name)
        return original(path)

    monkeypatch.setattr(BuildWebSky, "_starFingerprint", fingerprint)
    assert BuildWebSky.buildPass(catalog(), root, cache, []) == (1, 0)
    assert len(candidate_calls) == 1
    assert set(fingerprints) == set(names[:-1])
    fingerprints.clear()
    (root / "later" / "session.npy").write_bytes(b"changed")
    assert BuildWebSky.buildPass(catalog(), root, cache, []) == (0, 0)
    assert "later" not in fingerprints
    (root / "unmatched" / "session.npy").write_bytes(b"new")
    assert BuildWebSky.buildPass(catalog(), root, cache, []) == (0, 0)
    (root / "ref5" / "session.npy").write_bytes(b"new")
    assert BuildWebSky.buildPass(catalog(), root, cache, []) == (0, 0)
    candidate_names.insert(0, candidate_names.pop())
    assert BuildWebSky.buildPass(catalog(), root, cache, []) == (0, 0)
    assert BuildWebSky.buildPass(catalog(), root, cache, []) == (0, 0)
    candidate_names.append("target")
    assert BuildWebSky.buildPass(catalog(), root, cache, []) == (0, 0)
    assert len(candidate_calls) == 1
    assert fingerprints == []


def test_reference_selection_reuses_supplied_candidates(monkeypatch):
    query = FakeQuery()
    monkeypatch.setattr(query.catalog, "queryRaDec",
                        lambda *args, **kwargs: pytest.fail("candidate search repeated"))
    candidates = [("reference",)]
    curve = WebSky.binnedLightCurve(query, 1., archived_names={"reference"}, candidates=candidates)
    assert curve["references"] == ["reference"]
    assert curve["reference_candidates_checked"] == ["reference"]


def test_reference_selection_records_failed_candidates_and_stops_at_five():
    query = FakeQuery()
    checked = []
    target = query.rawLightCurve()

    def observations(name, stations=None):
        if name == "target":
            return target
        checked.append(name)
        if name == "unmatched":
            return np.array([(2451000., "AA0001")],
                            dtype=[("jd", float), ("station", "U6")])
        return target

    query._getObservations = observations
    names = ["unmatched", "a", "b", "c", "d", "e", "later"]
    references, _, recorded, _ = WebSky._selectReferences(
        query, set(names), [(name,) for name in names])
    assert references == ["a", "b", "c", "d", "e"]
    assert recorded == checked == names[:-1]


def test_worker_skips_when_exhausted_candidate_list_grows(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    root.mkdir()
    cache = tmp_path / "cache"
    stars = [{"name": "target", "ra": 10., "dec": 0., "mag": 4.,
              "period_days": 1., "period_source": "test"}]
    for name in ("target", "first", "second"):
        (root / name).mkdir()
    names = ["first"]
    monkeypatch.setattr(BuildWebSky, "skyStars", lambda *args: stars)
    monkeypatch.setattr(BuildWebSky, "Query", lambda *args, **kwargs: FakeQuery())
    monkeypatch.setattr(BuildWebSky, "_referenceCandidates",
                        lambda *args: [(name,) for name in names])
    monkeypatch.setattr(BuildWebSky, "binnedLightCurve", lambda *args, **kwargs: {
        "bins": [], "references": names[:],
        "reference_candidates_checked": [candidate[0] for candidate in kwargs["candidates"]]})
    assert BuildWebSky.buildPass(catalog(), root, cache, []) == (1, 0)
    assert BuildWebSky.buildPass(catalog(), root, cache, []) == (0, 0)
    names.append("second")
    assert BuildWebSky.buildPass(catalog(), root, cache, []) == (0, 0)


def test_worker_does_not_retry_existing_failure_file(tmp_path, monkeypatch):
    root = tmp_path / "archive"
    (root / "target").mkdir(parents=True)
    cache = tmp_path / "cache"
    stars = [{"name": "target", "ra": 10., "dec": 0., "mag": 4.,
              "period_days": 1., "period_source": "test"}]
    monkeypatch.setattr(BuildWebSky, "skyStars", lambda *args: stars)
    monkeypatch.setattr(BuildWebSky, "Query", lambda *args, **kwargs: FakeQuery())
    monkeypatch.setattr(BuildWebSky, "_referenceCandidates", lambda *args: [])

    def fail(*args, **kwargs):
        raise ValueError("no coincident observations")

    monkeypatch.setattr(BuildWebSky, "binnedLightCurve", fail)
    assert BuildWebSky.buildPass(catalog(), root, cache, []) == (0, 1)
    result = WebSkyCache.readCurve(cache, "target")
    assert result["curve"] is None
    assert result["error"] == "no coincident observations"
    assert BuildWebSky.buildPass(catalog(), root, cache, []) == (0, 0)
    WebSkyCache.curvePath(cache, "target").unlink()
    assert BuildWebSky.buildPass(catalog(), root, cache, []) == (0, 1)


@pytest.mark.parametrize("content", [b"invalid JSON", b'{"version": -1}', b""])
def test_worker_does_not_replace_invalid_curve_file(tmp_path, monkeypatch, content):
    root = tmp_path / "archive"
    (root / "target").mkdir(parents=True)
    cache = tmp_path / "cache"
    stars = [{"name": "target", "ra": 10., "dec": 0., "mag": 4.,
              "period_days": 1., "period_source": "test"}]
    monkeypatch.setattr(BuildWebSky, "skyStars", lambda *args: stars)
    monkeypatch.setattr(BuildWebSky, "Query", lambda *args, **kwargs: pytest.fail("unexpected query"))
    path = WebSkyCache.curvePath(cache, "target")
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    assert BuildWebSky.buildPass(catalog(), root, cache, [], star_name="target") == (0, 0)
    assert path.read_bytes() == content

import datetime
from pathlib import Path

import numpy as np
import pytest
from skyfield.api import EarthSatellite, load, wgs84

import Utils.TextDisplay as display


@pytest.mark.parametrize("observer,expected", [
    ([2, 0, 0], 1.0),
    ([0, 4, 0], 1.0/np.pi),
    ([-3, 0, 0], 0.0),
    ([1, 1, 0], (np.sin(np.pi/4) + 3*np.pi/4*np.cos(np.pi/4))/np.pi),
])
def test_lambertian_phase_function(observer, expected):
    assert display.lambertianBrightness([100, 0, 0], observer) == pytest.approx(expected)


@pytest.mark.parametrize("sun,observer", [
    ([0, 0, 0], [1, 0, 0]),
    ([1, 0, 0], [0, 0, 0]),
    ([np.nan, 0, 0], [1, 0, 0]),
    ([1, 0], [1, 0, 0]),
])
def test_invalid_phase_geometry_is_rejected(sun, observer):
    with pytest.raises(ValueError):
        display.lambertianBrightness(sun, observer)


def test_actual_skyfield_phase_geometry_at_closest_approach(monkeypatch):
    ephemeris_path = Path(display.getRmsRootDir()) / ".skyfield_cache" / "de421.bsp"
    if not ephemeris_path.is_file():
        pytest.skip("local Skyfield ephemeris not available")
    ts = load.timescale(builtin=True)
    eph = load(str(ephemeris_path))
    line1 = "1 25544U 98067A   24001.50000000  .00010000  00000+0  18000-3 0  9995"
    line2 = "2 25544  51.6400  20.0000 0005000  30.0000  40.0000 15.50000000430000"
    satellite = EarthSatellite(line1, line2, "ISS", ts)
    start = datetime.datetime(2024, 1, 1, 12)
    monkeypatch.setattr(display, "darkSampleIndices", lambda times, altitude: np.arange(len(times)))
    monkeypatch.setattr(display, "MIN_ALT", -90)
    monkeypatch.setattr(type(satellite.at(ts.utc(2024, 1, 1))), "is_sunlit",
        lambda self, ephemeris: np.ones(self.t.shape, dtype=bool))
    station = {"lat": 51.5, "lon": -0.1, "az": 0, "alt": 0, "fov_h": 720, "fov_v": 360}
    passes = display.predictPasses({"UK0001": station}, [("ISS", satellite)], start,
        hours=30/3600, step_s=10, timescale=ts, ephemeris=eph)
    assert len(passes) == 1
    result = passes[0]
    time = ts.from_datetime(result["closest"].replace(tzinfo=datetime.timezone.utc))
    observer = wgs84.latlon(station["lat"], station["lon"])
    sat_position = satellite.at(time).position.km
    observer_position = observer.at(time).position.km
    sun_position = (eph["sun"] - eph["earth"]).at(time).position.km
    sun_vector = sun_position - sat_position
    observer_vector = observer_position - sat_position
    angle = np.arccos(np.clip(np.dot(sun_vector, observer_vector) /
        (np.linalg.norm(sun_vector)*np.linalg.norm(observer_vector)), -1, 1))
    expected = (np.sin(angle) + (np.pi - angle)*np.cos(angle))/np.pi
    assert result["lambertian_brightness"] == pytest.approx(expected)

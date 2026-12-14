import datetime

import pytest

import Utils.TextDisplay as display


def test_refresh_keeps_existing_display_until_predictions_complete(monkeypatch):
    start = datetime.datetime(2024, 1, 1)
    end = start + datetime.timedelta(hours=2)
    drawn = []
    partial = [{"object": "partial"}]
    final = [{"object": "final"}]

    def predictions(stations, objects, prediction_start, hours):
        assert (stations, objects, prediction_start, hours) == ({}, [], start, 2)
        assert not drawn
        yield partial, start + datetime.timedelta(hours=1)
        assert not drawn
        yield final, end
        assert not drawn

    monkeypatch.setattr(display, "predictIncrementally", predictions)
    monkeypatch.setattr(display, "drawDisplay", lambda *args: drawn.append(args))
    monkeypatch.setattr(display.time, "monotonic", lambda: 10)

    assert display.refreshDisplay({}, [], start, 2, end, 5, 100) == (final, end)
    assert drawn == [(final, end, end, 5, 90)]


@pytest.mark.parametrize("results", [[], [([], datetime.datetime(2024, 1, 1))]])
def test_incomplete_refresh_does_not_clear_display(monkeypatch, results):
    start = datetime.datetime(2024, 1, 1)
    drawn = []
    monkeypatch.setattr(display, "predictIncrementally", lambda *args: iter(results))
    monkeypatch.setattr(display, "drawDisplay", lambda *args: drawn.append(args))
    with pytest.raises(RuntimeError, match="did not finish"):
        display.refreshDisplay({}, [], start, 1, start + datetime.timedelta(hours=1), 5, 100)
    assert not drawn


def test_failed_refresh_does_not_clear_display(monkeypatch):
    start = datetime.datetime(2024, 1, 1)
    drawn = []

    def predictions(*args):
        yield [], start
        raise OSError("prediction failed")

    monkeypatch.setattr(display, "predictIncrementally", predictions)
    monkeypatch.setattr(display, "drawDisplay", lambda *args: drawn.append(args))
    with pytest.raises(OSError, match="prediction failed"):
        display.refreshDisplay({}, [], start, 1, start + datetime.timedelta(hours=1), 5, 100)
    assert not drawn

from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from Utils.StarPipeline import Plots
from Utils.StarPipeline.Query import Query
from Utils.StarPipeline.QueryClient import QueryClient


@pytest.mark.parametrize("n_periods", [2, 5])
def test_fold_distinct_periods_and_wrap(n_periods):
    jd = np.array([-2.4, -1.4, -0.4, 0.6, 1.6, 2.6]) * 0.3
    mag = np.arange(len(jd), dtype=float)
    phase, values, epoch = Query._phase_fold_data(jd, mag, 0.3, 0, n_periods)
    expected = (jd / 0.3 + n_periods / 2) % n_periods - n_periods / 2
    np.testing.assert_allclose(phase, expected)
    np.testing.assert_array_equal(values, mag)
    assert epoch == 0
    assert np.all(phase >= -n_periods / 2)
    assert np.all(phase < n_periods / 2)
    assert phase[0] == pytest.approx(phase[n_periods])


def test_default_fold_and_bins_remain_three_copies():
    phase, values, epoch = Query._phase_fold_data([10, 10.25], [2, 3], 1)
    np.testing.assert_allclose(phase, [-1, -0.75, 0, 0.25, 1, 1.25])
    np.testing.assert_array_equal(values, [2, 3, 2, 3, 2, 3])
    assert epoch == 10
    x, y, counts = Plots._binned_phase_display(phase, values, 10, 1)
    np.testing.assert_allclose(x[:2] + 1, x[2:4])
    np.testing.assert_array_equal(y, [2, 3, 2, 3, 2, 3])
    np.testing.assert_array_equal(counts, [1, 1])


@pytest.mark.parametrize("invalid", [0, -1, 1.5, 1.0, True])
def test_invalid_period_count(invalid):
    with pytest.raises(ValueError, match="n_periods"):
        Query._phase_fold_data([0], [1], 1, n_periods=invalid)
    client = object.__new__(QueryClient)
    with pytest.raises(ValueError, match="n_periods"):
        client.phaseFold(1, n_periods=invalid)


def test_remote_forwards_new_option_and_omits_default(monkeypatch):
    client = object.__new__(QueryClient)
    calls = []
    monkeypatch.setattr(client, "_request", lambda *args, **kwargs: calls.append((args, kwargs)))
    client.phaseFold(0.3)
    client.phaseFoldDifferential(0.3, epoch=42, n_periods=5)
    assert calls[0] == (("phaseFold", 0.3), {"epoch": None})
    assert calls[1] == (
        ("phaseFoldDifferential", 0.3),
        {"method": "ensemble_mean", "epoch": 42, "n_periods": 5},
    )


def test_public_query_folds_raw_and_differential_with_same_epoch():
    query = object.__new__(Query)
    observations = np.zeros(5, dtype=Query.OBSERVATION_DTYPE)
    observations["jd"] = np.arange(5) * 0.3
    observations["obs_mag"] = np.arange(5)
    query.rawLightCurve = lambda: observations
    query.differentialLightCurve = lambda method: (
        observations["jd"][1:], observations["obs_mag"][1:]
    )
    raw_phase, _, epoch = query.phaseFold(0.3, n_periods=5)
    diff_phase, diff_mag, _ = query.phaseFoldDifferential(
        0.3, epoch=epoch, n_periods=5
    )
    np.testing.assert_allclose(diff_phase, raw_phase[1:])
    np.testing.assert_array_equal(diff_mag, np.arange(1, 5))


class FakeQuery(Query):
    def __new__(cls, ra, dec, catalog=None, archive_path=None, target_name=None):
        return object.__new__(cls)

    def __init__(self, ra, dec, catalog=None, archive_path=None, target_name=None):
        self.target_name = target_name or "target"
        self.target_ra = ra
        self.target_dec = dec
        self.target_mag = 8.0
        self.data = np.zeros(5, dtype=Query.OBSERVATION_DTYPE)
        self.data["jd"] = 2400000.0 + np.arange(5) * 0.3
        self.data["obs_mag"] = np.arange(5) + 8
        self.data["cat_mag"] = 8
        self.data["ra_cat"] = ra
        self.data["dec_cat"] = dec
        self.data["station"] = "UK0001"

    def rawLightCurve(self):
        return self.data

    def usedReferenceLightCurves(self):
        return {}

    def differentialLightCurve(self, method="ensemble_mean"):
        return self.data["jd"], self.data["obs_mag"] - 8

    def phaseFold(self, period_days, epoch=None, n_periods=1):
        return Query._phase_fold_data(
            self.data["jd"], self.data["obs_mag"], period_days, epoch, n_periods
        )

    def phaseFoldDifferential(self, period_days, method="ensemble_mean", epoch=None, n_periods=1):
        jd, mag = self.differentialLightCurve(method)
        return Query._phase_fold_data(jd, mag, period_days, epoch, n_periods)

    def metadata(self):
        return {
            "target_mag": self.target_mag, "target_ra": self.target_ra,
            "target_dec": self.target_dec, "reference_count": 1,
            "observation_count": len(self.data),
        }

    def selectReferenceStars(self, **kwargs):
        return [] if self.target_name == "raw" else ["reference"]

    def applyReferenceStars(self, references):
        pass


class FakeGcvs:
    def __init__(self):
        self.stars = [
            SimpleNamespace(
                name=name, ra_deg=ra, dec_deg=0.0, period_days=0.3,
                epoch_jd=0.0, constellation_number=1,
            )
            for name, ra in [("multi", 1.0), ("raw", 2.0)]
        ]
        self.model_jds = []

    def expectedMagnitude(self, ra, dec, jd):
        self.model_jds.append(np.asarray(jd))
        return np.full(len(jd), 8.0)

    def nearestStar(self, ra, dec):
        return self.stars[0]


def test_layout_displays_unique_cycles_and_prediction(monkeypatch, tmp_path):
    monkeypatch.setattr(Plots, "_save_figure", lambda *args, **kwargs: None)
    query = FakeQuery(1, 0)
    gcvs = FakeGcvs()
    figure = Plots.plotQueryLayout(
        query, 0.3, n_periods=5, phase_bins=10,
        plot_all_raw_data=True, gcvs_catalog=gcvs, output_dir=tmp_path,
    )
    try:
        raw, differential = figure.axes[:2]
        assert raw.get_xlim() == (-2.5, 2.5)
        assert differential.get_xlim() == (-2.5, 2.5)
        points = raw.collections[0].get_offsets()
        assert len(points) == 5
        assert len(raw.lines[0].get_xdata()) == 5
        assert len(differential.lines[0].get_xdata()) == 5
        np.testing.assert_allclose(
            raw.lines[0].get_xdata(), differential.lines[0].get_xdata()
        )
        np.testing.assert_allclose(
            np.sort(raw.lines[0].get_ydata()), np.arange(5) + 8
        )
        assert gcvs.model_jds[0][-1] - gcvs.model_jds[0][0] == pytest.approx(1.5)
    finally:
        plt.close(figure)


def test_default_layout_keeps_repeated_cycles(monkeypatch, tmp_path):
    monkeypatch.setattr(Plots, "_save_figure", lambda *args, **kwargs: None)
    figure = Plots.plotQueryLayout(
        FakeQuery(1, 0), 0.3, plot_all_raw_data=True,
        plot_predicted_light_curve=False, output_dir=tmp_path,
    )
    try:
        raw, differential = figure.axes[:2]
        assert raw.get_xlim() == (-1, 1)
        assert differential.get_xlim() == (-1, 1)
        assert len(raw.collections[0].get_offsets()) == 15
        x = raw.lines[0].get_xdata()
        assert len(x) % 3 == 0
        n = len(x) // 3
        np.testing.assert_allclose(x[:n] + 1, x[n:2*n])
        np.testing.assert_allclose(x[n:2*n] + 1, x[2*n:])
    finally:
        plt.close(figure)


@pytest.mark.parametrize("function", [
    Plots.plotPhaseFoldedStar, Plots.plotDifferentialEnsemble,
])
def test_standalone_plots_show_distinct_periods(function, monkeypatch, tmp_path):
    monkeypatch.setattr(Plots, "_save_figure", lambda *args, **kwargs: None)
    figure = function(FakeQuery(1, 0), 0.3, n_periods=5, output_dir=tmp_path)
    try:
        assert figure.axes[0].get_xlim() == (-2.5, 2.5)
        assert len(figure.axes[0].lines[0].get_xdata()) == 5
    finally:
        plt.close(figure)


@pytest.mark.parametrize("fallback", ["no_references", "differential_error"])
def test_gcvs_pdf_uses_period_count_for_both_page_types(monkeypatch, tmp_path, fallback):
    gcvs = FakeGcvs()
    archive = tmp_path / "archive"
    for name in ("multi", "raw"):
        (archive / name).mkdir(parents=True)

    class FakeCatalog:
        def queryRaDec(self, ras, decs, **kwargs):
            return [[(name, ra, 0.0, 8.0, 0.0)] for name, ra in
                    (("multi", 1.0), ("raw", 2.0))]

    if fallback == "differential_error":
        monkeypatch.setattr(FakeQuery, "selectReferenceStars", lambda self, **kwargs: ["ref"])
        original_differential = FakeQuery.differentialLightCurve

        def differential(self, method="ensemble_mean"):
            if self.target_name == "raw":
                raise RuntimeError("no differential data")
            return original_differential(self, method=method)

        monkeypatch.setattr(FakeQuery, "differentialLightCurve", differential)

    monkeypatch.setattr(Plots, "Query", FakeQuery)
    original_save = Plots._save_figure
    saved = []

    def save(figure, output_dir, filename, dpi=150):
        saved.append((figure.axes[0].get_xlim(), len(figure.axes)))
        return original_save(figure, output_dir, filename, dpi=25)

    monkeypatch.setattr(Plots, "_save_figure", save)
    pdf = tmp_path / "report.pdf"
    result = Plots.plotGCVSStarsFromArchive(
        FakeCatalog(), pdf, archive_path=archive, min_observations=1,
        gcvs_catalog=gcvs, n_periods=5,
    )
    assert result == [pdf]
    assert pdf.read_bytes().startswith(b"%PDF-")
    assert saved == [((-2.5, 2.5), 5), ((-2.5, 2.5), 1)]
    assert len(gcvs.model_jds) == 2
    for jd in gcvs.model_jds:
        assert jd[-1] - jd[0] == pytest.approx(1.5)


def test_csv_pdf_forwards_period_count(monkeypatch, tmp_path):
    monkeypatch.setattr(Plots, "Query", FakeQuery)
    monkeypatch.setattr(Plots, "_default_gcvs_catalog", FakeGcvs)
    original_save = Plots._save_figure
    limits = []

    def save(figure, output_dir, filename, dpi=150):
        limits.append(figure.axes[0].get_xlim())
        return original_save(figure, output_dir, filename, dpi=25)

    monkeypatch.setattr(Plots, "_save_figure", save)
    csv_path = tmp_path / "targets.csv"
    csv_path.write_text("target_ra,target_dec,period_days\n1,0,0.3\n")
    pdf_path = tmp_path / "targets.pdf"
    assert Plots.plotQueriesFromCsv(
        csv_path, object(), pdf_path=pdf_path, n_periods=5,
    ) == [pdf_path]
    assert limits == [(-2.5, 2.5)]
    assert pdf_path.read_bytes().startswith(b"%PDF-")


def test_cli_validates_and_forwards_period_count(monkeypatch):
    with pytest.raises(SystemExit):
        Plots.main(["--n-periods", "0"])
    monkeypatch.setattr(Plots.cr, "parse", lambda path: object())
    monkeypatch.setattr(Plots, "Catalog", lambda config: object())
    captured = {}
    monkeypatch.setattr(
        Plots, "plotGCVSStarsFromArchive",
        lambda *args, **kwargs: captured.update(kwargs) or [],
    )
    Plots.main(["--gcvs-pdf-output", "report.pdf", "--n-periods", "5"])
    assert captured["n_periods"] == 5


def test_cli_forwards_period_count_to_csv_and_single(monkeypatch):
    monkeypatch.setattr(Plots.cr, "parse", lambda path: object())
    monkeypatch.setattr(Plots, "Catalog", lambda config: object())
    monkeypatch.setattr(Plots, "Query", FakeQuery)
    captured = []
    monkeypatch.setattr(
        Plots, "plotQueriesFromCsv",
        lambda *args, **kwargs: captured.append(kwargs["n_periods"]) or [],
    )
    monkeypatch.setattr(
        Plots, "plotQueryLayout",
        lambda *args, **kwargs: captured.append(kwargs["n_periods"]) or plt.figure(),
    )
    Plots.main(["--csv", "targets.csv", "--pdf-output", "report.pdf", "--n-periods", "5"])
    Plots.main(["--ra", "1", "--dec", "0", "--n-references", "1",
                "--period-days", "0.3", "--n-periods", "2"])
    assert captured == [5, 2]

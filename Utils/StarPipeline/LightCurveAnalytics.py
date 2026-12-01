"""Rank unfolded light curves by robust magnitude variability."""

import argparse
import csv
from pathlib import Path

import numpy as np


_DEFAULT_UNFOLDED_ROOT = Path("/archive/lightcurves/data/stars/unfolded")
_MAD_TO_SIGMA = 1.4826
_MIN_TIME_BINS = 10_000


def rankVariability(unfolded_root):
    """Return star variability summaries, ordered from most to least variable.

    Measurements with the same stored JD-second are averaged into one time
    bin before calculating variability. The score is 1.4826 times the median
    absolute deviation of these binned magnitudes. Non-finite values are
    excluded, and the threshold applies to the number of distinct time bins.
    """
    unfolded_root = Path(unfolded_root).expanduser()
    if not unfolded_root.is_dir():
        raise NotADirectoryError(
            f"Unfolded light-curve directory does not exist: {unfolded_root}"
        )

    rankings = []
    for light_curve_path in sorted(unfolded_root.glob("*/unfolded.npy")):
        light_curve = np.load(light_curve_path, allow_pickle=False)
        if (
            light_curve.ndim != 1
            or light_curve.dtype.names is None
            or not {"jd", "magnitude"} <= set(light_curve.dtype.names)
        ):
            raise ValueError(f"Invalid unfolded light-curve file: {light_curve_path}")

        magnitudes = light_curve["magnitude"].astype(np.float64) / 10_000.0
        julian_seconds = light_curve["jd"]
        finite = np.isfinite(magnitudes) & np.isfinite(julian_seconds)
        magnitudes = magnitudes[finite]
        julian_seconds = julian_seconds[finite]
        if not len(magnitudes):
            continue

        time_bins, inverse, counts = np.unique(
            julian_seconds,
            return_inverse=True,
            return_counts=True,
        )
        if len(time_bins) < _MIN_TIME_BINS:
            continue
        binned_magnitudes = np.bincount(
            inverse,
            weights=magnitudes,
            minlength=len(time_bins),
        ) / counts
        median = float(np.median(binned_magnitudes))
        scatter = float(
            _MAD_TO_SIGMA
            * np.median(np.abs(binned_magnitudes - median))
        )
        repeated_bins = counts > 1
        if np.any(repeated_bins):
            within_bin_residuals = magnitudes - binned_magnitudes[inverse]
            residual_sum_squares = np.bincount(
                inverse,
                weights=within_bin_residuals**2,
                minlength=len(time_bins),
            )
            degrees_of_freedom = int(np.sum(counts[repeated_bins] - 1))
            within_bin_scatter = float(
                np.sqrt(
                    np.sum(residual_sum_squares[repeated_bins])
                    / degrees_of_freedom
                )
            )
        else:
            within_bin_scatter = float("nan")
        rankings.append({
            "star": light_curve_path.parent.name,
            "observation_count": int(len(magnitudes)),
            "time_bin_count": int(len(time_bins)),
            "repeated_time_bin_count": int(np.count_nonzero(repeated_bins)),
            "median_magnitude": median,
            "variability_mag": scatter,
            "within_bin_scatter_mag": within_bin_scatter,
        })

    return sorted(
        rankings,
        key=lambda item: (-item["variability_mag"], item["star"]),
    )


def writeRankings(rankings, output_path):
    """Write ranked variability summaries as CSV."""
    output_path = Path(output_path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=(
                "rank",
                "star",
                "observation_count",
                "time_bin_count",
                "repeated_time_bin_count",
                "median_magnitude",
                "variability_mag",
                "within_bin_scatter_mag",
            ),
        )
        writer.writeheader()
        for rank, summary in enumerate(rankings, start=1):
            writer.writerow({"rank": rank, **summary})
    return output_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--unfolded-root",
        default=str(_DEFAULT_UNFOLDED_ROOT),
        help="Root containing <star>/unfolded.npy files",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="CSV output path (default: variability_rankings.csv in unfolded root)",
    )
    args = parser.parse_args(argv)
    rankings = rankVariability(args.unfolded_root)
    output_path = args.output or str(
        Path(args.unfolded_root).expanduser() / "variability_rankings.csv"
    )
    writeRankings(rankings, output_path)
    print(f"Wrote {len(rankings)} variability rankings to {output_path}")


if __name__ == "__main__":
    main()

"""Plot the catalogue stars present in a StarPipeline light-curve archive.

Each star is represented once, using the circular-mean catalogue RA, mean
catalogue declination, and median catalogue magnitude found in its raw session
filenames. Raw files are retained after compaction, so compacted archives are
covered without opening their observation arrays.
"""

import argparse
import logging
import os
from pathlib import Path

import numpy as np


_LOG = logging.getLogger(__name__)
_DEFAULT_CONSTELLATION_LINES = (
    Path(__file__).resolve().parents[2] / "share" / "constellation_lines.csv"
)


def _hemisphere_coordinates(ra, dec):
    """Map equatorial coordinates to polar angle and angular distance from a pole."""
    theta = np.deg2rad(ra)
    radius = 90.0 - np.abs(dec)
    return theta, radius


def _read_constellation_lines(filename):
    """Read line endpoints as RA degrees, Dec degrees."""
    try:
        lines = np.loadtxt(filename, delimiter=",", ndmin=2)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Unable to read constellation line data from {filename}") from exc
    if lines.ndim != 2 or lines.shape[1] != 4 or not np.all(np.isfinite(lines)):
        raise ValueError(f"Expected four finite columns in constellation line data: {filename}")
    if np.any((lines[:, (0, 2)] < 0) | (lines[:, (0, 2)] > 360)):
        raise ValueError(f"Constellation RA values must be in [0, 360] degrees: {filename}")
    if np.any((lines[:, (1, 3)] < -90) | (lines[:, (1, 3)] > 90)):
        raise ValueError(f"Constellation declinations must be in [-90, 90] degrees: {filename}")
    return lines


def _hemisphere_line_coordinates(line, north):
    """Return a line clipped to one hemisphere as polar coordinate arrays."""
    ra1, dec1, ra2, dec2 = line
    delta_ra = (ra2 - ra1 + 180.0) % 360.0 - 180.0

    dec1_in_hemisphere = dec1 >= 0 if north else dec1 <= 0
    dec2_in_hemisphere = dec2 >= 0 if north else dec2 <= 0
    if dec1_in_hemisphere and dec2_in_hemisphere:
        ras = np.array([ra1, ra1 + delta_ra]) % 360.0
        decs = np.array([dec1, dec2])
    elif dec1_in_hemisphere:
        fraction = dec1 / (dec1 - dec2)
        ras = np.array([ra1, ra1 + fraction * delta_ra]) % 360.0
        decs = np.array([dec1, 0.0])
    elif dec2_in_hemisphere:
        fraction = dec1 / (dec1 - dec2)
        crossing_ra = ra1 + fraction * delta_ra
        ras = np.array([crossing_ra, ra1 + delta_ra]) % 360.0
        decs = np.array([0.0, dec2])
    else:
        return np.empty(0), np.empty(0)

    return _hemisphere_coordinates(ras, decs)


def _brightest_star_indices(magnitudes, limit):
    """Return indices of the lowest-magnitude stars, in brightness order."""
    if limit == "all":
        return np.arange(len(magnitudes))
    return np.argsort(magnitudes, kind="stable")[:limit]


def _parse_star_count(value):
    """Parse a positive integer or the keyword ``all``."""
    if value.lower() == "all":
        return "all"
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer or 'all'") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer or 'all'")
    return parsed


def _catalog_metadata(filename):
    """Return catalogue magnitude, RA, and Dec encoded in a session filename."""
    parts = filename.stem.split("_")
    if len(parts) == 9 and (parts[0] in {"000", "001"} or parts[1] in {"000", "001"}):
        magnitude, ra, dec = parts[5:8]
    elif len(parts) == 8:
        magnitude, ra, dec = parts[4:7]
    else:
        return None

    try:
        magnitude, ra, dec = (int(value) / 1e6 for value in (magnitude, ra, dec))
    except ValueError as exc:
        raise ValueError(f"Invalid catalogue metadata in observation filename: {filename}") from exc

    if not np.all(np.isfinite([magnitude, ra, dec])) or not -90 <= dec <= 90:
        raise ValueError(f"Out-of-range catalogue metadata in observation filename: {filename}")

    return magnitude, ra % 360.0, dec


def readStarCatalog(archive_root):
    """Read unique observed stars from raw session-file names.

    Returns:
        tuple of three NumPy arrays: right ascension in degrees, declination
        in degrees, and catalogue magnitude.
    """
    archive_root = Path(archive_root).expanduser()
    if not archive_root.is_dir():
        raise NotADirectoryError(f"Light-curve archive root does not exist: {archive_root}")

    star_data = {}
    for directory, subdirectories, filenames in os.walk(archive_root):
        subdirectories[:] = sorted(name for name in subdirectories if not name.startswith("."))
        directory_path = Path(directory)
        relative_directory = directory_path.relative_to(archive_root)
        if not relative_directory.parts:
            continue
        star_name = relative_directory.parts[0]

        for filename in filenames:
            if not filename.endswith(".npy"):
                continue
            metadata = _catalog_metadata(directory_path / filename)
            if metadata is not None:
                star_data.setdefault(star_name, []).append(metadata)

    if not star_data:
        return (
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    names = sorted(star_data)
    ras = np.empty(len(names), dtype=np.float64)
    decs = np.empty(len(names), dtype=np.float64)
    magnitudes = np.empty(len(names), dtype=np.float64)
    for index, name in enumerate(names):
        records = np.asarray(star_data[name], dtype=np.float64)
        ra_radians = np.deg2rad(records[:, 1])
        mean_ra = np.rad2deg(np.arctan2(np.mean(np.sin(ra_radians)), np.mean(np.cos(ra_radians))))
        ras[index] = 0.0 if np.isclose(mean_ra % 360.0, 360.0) else mean_ra % 360.0
        decs[index] = np.mean(records[:, 2])
        magnitudes[index] = np.median(records[:, 0])

    return ras, decs, magnitudes


def plotStarCatalog(
    archive_root,
    output_path,
    dpi=200,
    constellation_lines_path=_DEFAULT_CONSTELLATION_LINES,
    star_count=100,
    dark_mode=False,
):
    """Save circular hemisphere maps of the brightest stars and constellation lines."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    if star_count != "all" and (
        isinstance(star_count, bool) or not isinstance(star_count, int) or star_count < 1
    ):
        raise ValueError("star_count must be a positive integer or 'all'")

    ras, decs, magnitudes = readStarCatalog(archive_root)
    if not len(ras):
        raise ValueError(f"No valid observation files found under {archive_root}")
    constellation_lines = _read_constellation_lines(constellation_lines_path)

    brightest = _brightest_star_indices(magnitudes, star_count)
    ras = ras[brightest]
    decs = decs[brightest]
    magnitudes = magnitudes[brightest]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(24, 13),
        subplot_kw={"projection": "polar"},
        constrained_layout=True,
    )
    foreground = "#eeeeee" if dark_mode else "#222222"
    background = "#101820" if dark_mode else "#ffffff"
    constellation_color = "#555555" if dark_mode else "#d3d3d3"
    magnitude_min = float(np.min(magnitudes))
    magnitude_max = float(np.max(magnitudes))
    color_min, color_max = magnitude_min, magnitude_max
    if color_min == color_max:
        color_min -= 0.5
        color_max += 0.5
    magnitude_norm = Normalize(color_min, color_max)
    if magnitude_max == magnitude_min:
        sizes = np.full(len(magnitudes), 8.0)
    else:
        sizes = np.interp(magnitudes, [magnitude_min, magnitude_max], [34.0, 2.0])

    fig.patch.set_facecolor(background)
    scatter_handles = []
    for axis, hemisphere_mask, north, sign, title in (
        (axes[0], decs >= 0, True, "", "Northern hemisphere"),
        (axes[1], decs < 0, False, "-", "Southern hemisphere"),
    ):
        for line in constellation_lines:
            theta, radius = _hemisphere_line_coordinates(line, north=north)
            if len(theta):
                axis.plot(
                    theta,
                    radius,
                    color=constellation_color,
                    linewidth=0.65,
                    alpha=0.8,
                    zorder=1,
                )
        theta, radius = _hemisphere_coordinates(ras[hemisphere_mask], decs[hemisphere_mask])
        hemisphere_sizes = sizes[hemisphere_mask]
        scatter = axis.scatter(
            theta,
            radius,
            s=hemisphere_sizes,
            c=magnitudes[hemisphere_mask] if dark_mode else "#173f5f",
            cmap="viridis" if dark_mode else None,
            norm=magnitude_norm if dark_mode else None,
            alpha=0.65,
            linewidths=0,
            rasterized=True,
            zorder=2,
        )
        scatter_handles.append(scatter)
        axis.set_facecolor(background)
        axis.set_theta_zero_location("N")
        axis.set_theta_direction(-1)
        axis.set_ylim(0, 90)
        axis.set_yticks([0, 30, 60, 90])
        axis.set_yticklabels(
            [f"{sign}{90 - radius}\N{DEGREE SIGN}" for radius in (0, 30, 60, 90)]
        )
        axis.set_rlabel_position(225 if not sign else 135)
        axis.tick_params(colors=foreground)
        axis.spines["polar"].set_color(foreground)
        axis.xaxis.label.set_color(foreground)
        axis.yaxis.label.set_color(foreground)
        axis.set_thetagrids(
            np.arange(0, 360, 30),
            labels=[f"{hour}h" for hour in range(0, 24, 2)],
        )
        axis.grid(color="#666666" if dark_mode else "0.75", linewidth=0.7)
        axis.set_title(
            f"{title} ({int(np.count_nonzero(hemisphere_mask)):,} stars)",
            pad=28,
            color=foreground,
        )

    legend_magnitudes = np.linspace(
        magnitude_min,
        magnitude_max,
        min(5, max(2, len(np.unique(magnitudes)))),
    )
    legend_handles = []
    for magnitude in np.unique(np.round(legend_magnitudes, 1)):
        size = 8.0 if magnitude_max == magnitude_min else float(
            np.interp(magnitude, [magnitude_min, magnitude_max], [34.0, 2.0])
        )
        legend_handles.append(
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                color="#bdbdbd" if dark_mode else "#173f5f",
                markersize=np.sqrt(size),
                label=f"{magnitude:g}",
            )
        )
    fig.legend(
        handles=legend_handles,
        title="Catalogue magnitude",
        loc="lower center",
        ncol=len(legend_handles),
        frameon=False,
        labelcolor=foreground,
    )
    fig.legends[0].get_title().set_color(foreground)
    if dark_mode:
        colorbar = fig.colorbar(
            scatter_handles[0],
            ax=axes,
            orientation="horizontal",
            pad=0.13,
            fraction=0.05,
        )
        colorbar.set_label("Catalogue magnitude (viridis)", color=foreground)
        colorbar.ax.tick_params(colors=foreground)
        colorbar.outline.set_edgecolor(foreground)

    output_path = Path(output_path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor=background)
    plt.close(fig)
    _LOG.info("Saved %d-star sky map to %s", len(ras), output_path)
    return output_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive-root",
        default="/archive/lightcurves/data/stars/star",
        help="Per-star light-curve archive root",
    )
    parser.add_argument(
        "--output",
        default="star_catalog_hemispheres.png",
        help="Output image path",
    )
    parser.add_argument(
        "--constellation-lines",
        default=str(_DEFAULT_CONSTELLATION_LINES),
        help="CSV file with RA/Dec coordinates in degrees for constellation line endpoints",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=200,
        help="Output resolution in dots per inch",
    )
    parser.add_argument(
        "--star-count",
        type=_parse_star_count,
        default=100,
        help="Number of brightest stars to plot, or 'all' (default: 100)",
    )
    parser.add_argument(
        "--dark-mode",
        action="store_true",
        help="Use a dark background and color stars by magnitude with viridis",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    plotStarCatalog(
        args.archive_root,
        args.output,
        dpi=args.dpi,
        constellation_lines_path=args.constellation_lines,
        star_count=args.star_count,
        dark_mode=args.dark_mode,
    )


if __name__ == "__main__":
    main()

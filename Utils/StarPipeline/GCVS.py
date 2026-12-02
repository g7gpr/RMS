# RPi Meteor Station
# Copyright (C) 2026 David Rollinson
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


_DEFAULT_CATALOG_PATH = (
    Path(__file__).resolve().parents[2] / "share" / "gcvs5.txt"
)
_POSITION_PATTERN = re.compile(
    r"^\s*(\d{6}(?:\.\d*)?)\s+([+-]\d{6}(?:\.\d*)?)"
)
_FLOAT_PATTERN = re.compile(
    r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?$"
)
_RISE_TIME_PATTERN = re.compile(r"^\s*([+-]?\d+(?:\.\d*)?)")


@dataclass(frozen=True)
class GCVSStar:
    """A variable-star entry with coordinates from the GCVS 5 pipe file."""

    name: str
    ra_deg: float
    dec_deg: float
    variability_type: str
    max_magnitude: Optional[float]
    min_magnitude: Optional[float]
    secondary_min_magnitude: Optional[float]
    epoch_jd: Optional[float]
    period_days: Optional[float]
    rise_eclipse_percent: Optional[float]
    constellation_number: Optional[int] = None


def _number(value):
    """Parse a plain numeric GCVS field, rejecting limits and amplitudes."""
    value = value.strip()
    if not _FLOAT_PATTERN.fullmatch(value):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _sexagesimal_position(value):
    """Convert the GCVS HHMMSS.ss +/-DDMMSS.s position to degrees."""
    match = _POSITION_PATTERN.match(value)
    if not match:
        return None
    ra_text, dec_text = match.groups()

    ra_hours = int(ra_text[:2])
    ra_minutes = int(ra_text[2:4])
    ra_seconds = float(ra_text[4:])
    if ra_hours > 24 or ra_minutes >= 60 or ra_seconds >= 60:
        return None
    if ra_hours == 24 and (ra_minutes or ra_seconds):
        return None
    ra_deg = (ra_hours + ra_minutes / 60.0 + ra_seconds / 3600.0) * 15.0

    sign = -1.0 if dec_text[0] == "-" else 1.0
    dec_degrees = int(dec_text[1:3])
    dec_minutes = int(dec_text[3:5])
    dec_seconds = float(dec_text[5:])
    if (
        dec_degrees > 90
        or dec_minutes >= 60
        or dec_seconds >= 60
        or (dec_degrees == 90 and (dec_minutes or dec_seconds))
    ):
        return None
    dec_deg = sign * (dec_degrees + dec_minutes / 60.0 + dec_seconds / 3600.0)
    return ra_deg, dec_deg


def _unit_vector(ra_deg, dec_deg):
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    return (
        math.cos(dec) * math.cos(ra),
        math.cos(dec) * math.sin(ra),
        math.sin(dec),
    )


class GCVS:
    """Read GCVS 5 data and estimate magnitudes from its published elements.

    The estimated light curve is a piecewise approximation based on the
    catalogue extrema, epoch, period, variability type, and rise/eclipse time.
    It is not a replacement for observed photometry or a fitted light curve.
    """

    def __init__(self, path=None, match_radius_deg=0.1):
        """Load a pipe-delimited GCVS 5 file.

        Arguments:
            path: [str or Path or None] GCVS file; defaults to the repository's
                ``share/gcvs5.txt``.
            match_radius_deg: [float] Maximum great-circle separation accepted
                when matching a requested position to a catalogue star.
        """
        if (
            isinstance(match_radius_deg, bool)
            or not math.isfinite(float(match_radius_deg))
            or not 0.0 < float(match_radius_deg) <= 180.0
        ):
            raise ValueError("match_radius_deg must be greater than 0 and at most 180")
        self.path = Path(path) if path is not None else _DEFAULT_CATALOG_PATH
        self.match_radius_deg = float(match_radius_deg)
        self.stars = []

        with self.path.open(encoding="utf-8-sig") as catalog_file:
            for line in catalog_file:
                fields = line.rstrip("\r\n").split("|")
                if len(fields) < 12:
                    continue
                position = _sexagesimal_position(fields[2])
                if position is None:
                    continue

                rise_match = _RISE_TIME_PATTERN.match(fields[11])
                rise_eclipse_percent = (
                    float(rise_match.group(1)) if rise_match else None
                )
                self.stars.append(
                    GCVSStar(
                        name=" ".join(fields[1].strip().rstrip("*").split()),
                        ra_deg=position[0],
                        dec_deg=position[1],
                        variability_type=fields[3].strip().upper(),
                        max_magnitude=_number(fields[4]),
                        min_magnitude=_number(fields[5]),
                        secondary_min_magnitude=_number(fields[6]),
                        epoch_jd=_number(fields[8]),
                        period_days=_number(fields[10]),
                        rise_eclipse_percent=rise_eclipse_percent,
                        constellation_number=(
                            int(fields[0].strip()[:2])
                            if fields[0].strip()[:2].isdigit()
                            else None
                        ),
                    )
                )

        if not self.stars:
            raise ValueError("No GCVS stars with valid coordinates found in {}".format(self.path))
        self._vectors = np.asarray(
            [_unit_vector(star.ra_deg, star.dec_deg) for star in self.stars],
            dtype=float,
        )

    def nearestStar(self, ra, dec):
        """Return the nearest GCVS entry to an ICRS coordinate in degrees.

        Raises:
            ValueError: If the input coordinates are invalid.
            LookupError: If no GCVS entry is within ``match_radius_deg``.
        """
        try:
            ra = float(ra)
            dec = float(dec)
        except (TypeError, ValueError) as error:
            raise ValueError("RA and Dec must be numeric degrees") from error
        if (
            not math.isfinite(ra)
            or not 0.0 <= ra <= 360.0
            or not math.isfinite(dec)
            or not -90.0 <= dec <= 90.0
        ):
            raise ValueError("RA must be in [0, 360] and Dec in [-90, 90] degrees")

        vector = np.asarray(_unit_vector(ra, dec), dtype=float)
        dot_products = self._vectors @ vector
        cross_products = np.linalg.norm(np.cross(self._vectors, vector), axis=1)
        separations = np.degrees(np.arctan2(cross_products, dot_products))
        index = int(np.argmin(separations))
        separation = float(separations[index])
        if separation > self.match_radius_deg:
            raise LookupError(
                "Nearest GCVS star {} is {:.4f} degrees away (limit {:.4f})".format(
                    self.stars[index].name,
                    separation,
                    self.match_radius_deg,
                )
            )
        return self.stars[index]

    def expectedMagnitude(self, ra, dec, jd):
        """Estimate the magnitude for a position and one or more Julian dates.

        Coordinates are matched to the nearest GCVS star by great-circle
        distance. GCVS epochs are stored as JD minus 2,400,000. For intrinsic
        variables, the rise-time field defines an asymmetric piecewise-linear
        cycle. Eclipsing systems use triangular eclipse profiles; EW and
        ellipsoidal systems use a two-minimum smooth profile.

        Arguments:
            ra: [float] Right ascension in degrees.
            dec: [float] Declination in degrees.
            jd: [float or array-like] Julian date(s) at which to estimate
                magnitude.

        Return:
            [float or np.ndarray] Estimated magnitude(s), preserving the
            scalar or array shape of ``jd``.

        Raises:
            LookupError: If no GCVS star is close enough to the coordinates.
            ValueError: If inputs are invalid or the matched entry lacks a
                usable epoch, period, or magnitude range.
        """
        star = self.nearestStar(ra, dec)
        if (
            star.epoch_jd is None
            or star.period_days is None
            or star.period_days <= 0.0
            or star.max_magnitude is None
            or star.min_magnitude is None
        ):
            raise ValueError(
                "GCVS star {} lacks a usable epoch, period, or magnitude range".format(
                    star.name
                )
            )
        try:
            dates = np.asarray(jd, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("Julian date(s) must be numeric") from error
        if not np.all(np.isfinite(dates)):
            raise ValueError("Julian date(s) must be finite")

        phase = np.mod(
            (dates - (star.epoch_jd + 2_400_000.0)) / star.period_days,
            1.0,
        )
        magnitude = self._magnitude_at_phase(star, phase)
        return float(magnitude) if dates.ndim == 0 else magnitude

    @staticmethod
    def _magnitude_at_phase(star, phase):
        """Calculate a piecewise magnitude estimate at wrapped phases."""
        variable_types = tuple(
            variable_type.strip()
            for variable_type in star.variability_type.split("/")
        )
        is_eclipsing = any(
            variable_type.startswith(("EA", "EB", "EW", "ELL"))
            for variable_type in variable_types
        )
        is_double_wave = any(
            variable_type.startswith(("EW", "ELL"))
            for variable_type in variable_types
        )
        epoch_is_minimum = is_eclipsing or any(
            variable_type.startswith(("RV", "RS"))
            for variable_type in variable_types
        )

        bright_magnitude = star.max_magnitude
        faint_magnitude = star.min_magnitude
        if is_eclipsing and is_double_wave:
            secondary_magnitude = star.secondary_min_magnitude
            if secondary_magnitude is None:
                secondary_magnitude = faint_magnitude
            profile = (1.0 + np.cos(4.0 * np.pi * phase)) / 2.0
            secondary_weight = (1.0 - np.cos(2.0 * np.pi * phase)) / 2.0
            faint_magnitude_at_phase = (
                faint_magnitude * (1.0 - secondary_weight)
                + secondary_magnitude * secondary_weight
            )
            return bright_magnitude + (
                faint_magnitude_at_phase - bright_magnitude
            ) * profile

        if is_eclipsing:
            duration = star.rise_eclipse_percent
            duration_fraction = (
                duration / 100.0
                if duration is not None and 0.0 < duration <= 100.0
                else 0.1
            )
            distance_from_primary = np.minimum(phase, 1.0 - phase)
            primary_profile = np.maximum(
                0.0,
                1.0 - distance_from_primary / (duration_fraction / 2.0),
            )
            magnitude = bright_magnitude + (
                faint_magnitude - bright_magnitude
            ) * primary_profile
            if star.secondary_min_magnitude is not None:
                distance_from_secondary = np.abs(phase - 0.5)
                secondary_profile = np.maximum(
                    0.0,
                    1.0 - distance_from_secondary / (duration_fraction / 2.0),
                )
                magnitude += (
                    star.secondary_min_magnitude - bright_magnitude
                ) * secondary_profile
            return magnitude

        rise_fraction = star.rise_eclipse_percent
        rise_fraction = (
            rise_fraction / 100.0
            if rise_fraction is not None and 0.0 < rise_fraction < 100.0
            else 0.5
        )
        if epoch_is_minimum:
            return np.interp(
                phase,
                (0.0, rise_fraction, 1.0),
                (faint_magnitude, bright_magnitude, faint_magnitude),
            )
        return np.interp(
            phase,
            (0.0, 1.0 - rise_fraction, 1.0),
            (bright_magnitude, faint_magnitude, bright_magnitude),
        )

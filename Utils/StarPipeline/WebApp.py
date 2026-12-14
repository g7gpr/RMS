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

"""Internal proof-of-concept web interface for StarPipeline queries."""

import argparse
import base64
import binascii
import csv
import gzip
import hmac
import json
import math
import os
import shutil
import tarfile
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import RMS.ConfigReader as cr
from RMS.Formats.StarCatalogQueries import Catalog
from Utils.StarPipeline.Dispatcher import LIGHT_CURVE_TEMPLATE_PATH
from Utils.StarPipeline.Plots import (plotQueryLayout, plotUnfoldedDifferential,
                                      _default_gcvs_catalog, _world_coastline_segments)
from Utils.StarPipeline.Cache import getStationCoordinates
from Utils.StarPipeline.Query import Query
from Utils.StarPipeline.WebSky import FOLDED_PERIODS, constellationLines, stationLightCurves
from Utils.StarPipeline.WebSkyCache import DEFAULT_CACHE_DIR, readCurve, readIndex


_PLOT_LOCK = threading.Lock()
_WEB_SKY_HTML = Path(__file__).with_name("WebSky.html")
_WEB_SKY_GEOMETRY = Path(__file__).with_name("WebSkyGeometry.js")
_VARIABLE_STARS_CSV = (
    Path(__file__).resolve().parents[2]
    / "share"
    / "variable_stars"
    / "VariableStars.csv"
)


def _accepts_gzip(header):
    """Return whether an Accept-Encoding header permits gzip."""
    qualities = {}
    for item in header.split(","):
        parts = item.strip().lower().split(";")
        encoding = parts[0].strip()
        if not encoding:
            continue
        quality = 1.0
        for parameter in parts[1:]:
            key, separator, value = parameter.strip().partition("=")
            if key.strip() == "q":
                try:
                    quality = float(value) if separator else 0.0
                except ValueError:
                    quality = 0.0
                if not math.isfinite(quality) or not 0 <= quality <= 1:
                    quality = 0.0
        qualities[encoding] = quality
    return qualities.get("gzip", qualities.get("*", 0.0)) > 0


def _skyCurveError(entry, archive):
    """ Return why a cached curve cannot be displayed, or None if available. """
    if entry.get("archive") != archive:
        return "Light curve has not been built for this archive yet"
    curve = entry.get("curve")
    if not isinstance(curve, dict):
        return "Light curve unavailable: {}".format(entry.get("error"))
    if curve.get("period_days") is not None and (
        curve.get("x_min") != -FOLDED_PERIODS / 2.0
        or curve.get("x_max") != FOLDED_PERIODS / 2.0
    ):
        return "Three-period light curve has not been built yet"
    star = entry.get("star")
    if (not isinstance(star, dict) or not isinstance(star.get("mag"), (int, float))
            or not math.isfinite(star["mag"])):
        return "Light-curve catalogue magnitude unavailable; rebuild the sky cache"
    return None


_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>StarPipeline Photometry Query</title>
  <style>
    body { font: 16px system-ui, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1rem; color: #202124; }
    fieldset { margin: 1rem 0; border: 1px solid #bbb; border-radius: 6px; }
    label { display: inline-block; margin: .35rem .7rem .35rem 0; }
    input, select, button { font: inherit; padding: .35rem; }
    input[type=number] { width: 10rem; }
    button { cursor: pointer; }
    .star-list { display: grid; gap: .35rem; margin: .75rem 0; }
    .star-option { border-bottom: 1px solid #eee; padding: .35rem; }
    .choice-hint { border: 1px solid #bbb; border-radius: 6px; padding: .5rem .75rem; margin: .25rem 0 1rem; }
    .status { white-space: pre-wrap; margin: 1rem 0; color: #333; }
    .error { color: #a00; }
    img { max-width: 100%; height: auto; }
    #results { margin-top: 1.5rem; }
  </style>
</head>
<body>
  <h1>StarPipeline Photometry Query</h1>
  <p><a href="/sky">Explore archived stars on the interactive sky map</a></p>
  <p>Select a star from the drop box below, or enter coordinates in decimal degrees.</p>
  <p>Catalogue matches within 0.1° are listed brightest first.</p>
  <label>Known variable star
    <select id="variable-star-select">
      <option value="">Loading variable stars…</option>
    </select>
  </label>
  <form id="coordinates-form">
    <label>RA (decimal degrees) <input name="ra" type="number" step="any" min="0" max="360" required></label>
    <label>Dec (decimal degrees) <input name="dec" type="number" step="any" min="-90" max="90" required></label>
    <button>Find target stars</button>
  </form>

  <section id="target-section" hidden>
    <h2>Target</h2>
    <label>Choose catalogue star <select id="target-select"></select></label>
  </section>

  <section id="query-section" hidden>   
    <h2>References and plot settings</h2>
    <p>Defaults are selected automatically. Uncheck or check stars to choose the ensemble.</p>
    <div id="default-references" class="star-list"></div>
    <fieldset>
      <legend>Add a custom reference by coordinates</legend>
      <label>RA (decimal degrees) <input id="reference-ra" type="number" step="any" min="0" max="360"></label>
      <label>Dec (decimal degrees) <input id="reference-dec" type="number" step="any" min="-90" max="90"></label>   
      <button id="find-reference" type="button">Find reference candidates</button>
      <label id="custom-candidates-label" hidden>Candidate
        <select id="custom-candidates"></select>
      </label>
      <button id="add-reference" type="button" hidden>Add selected reference</button>
    </fieldset>
    <div id="custom-references" class="star-list"></div>
    <label>Differential method
      <select id="differential-method">
        <option value="">Automatic (single reference or ensemble mean)</option>
        <option value="ensemble_mean">Ensemble mean</option>
        <option value="ensemble_median">Ensemble median</option>
        <option value="single_reference">Single reference</option>
        <option value="least_squares">Least squares</option>
      </select>
    </label>
    <label>Period (days; leave blank for unfolded plot) <input id="period" type="number" step="any" min="0"></label>
    <label>Phase/time bins <input id="bins" type="number" min="1" step="1" value="100" required></label>
    <label><input id="include-station-map" type="checkbox"> Include station locations map</label>
    <label><input id="include-data-archive" type="checkbox"> Include downloadable JSON data archive (.tar.bz2)</label>
    <label><input id="plot-all-raw-data" type="checkbox"> Plot used observations in the top panel</label>
    <label><input id="plot-predicted-light-curve" type="checkbox" checked> Plot predicted light curve (GCVS)</label>
    <label><input id="use-all-observations" type="checkbox"> Use all observations</label>
    <button id="run-query" type="button">Run query</button>
  </section>
  <div id="status" class="status" role="status"></div>
  <section id="results" hidden>
    <h2>Query plot</h2>
    <div id="metadata"></div>
    <img id="plot" alt="Photometry query plot">
    <p>
      <a id="data-download" hidden download>Download query data (.tar.bz2)</a>
      <a id="profile-download" hidden download>Download query time profile (.json)</a>
    </p>
  </section>

<script>
const $ = (id) => document.getElementById(id);
let targetCandidates = [];
let defaultReferences = [];
let customReferences = [];
let selectedTarget = null;
let pollTimer = null;
let variableStars = [];
let targetRequestId = 0;
let activeQueryId = null;

function invalidateActiveQuery() {
  if (pollTimer !== null) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
  activeQueryId = null;
  $('results').hidden = true;
  $('data-download').hidden = true;
  $('profile-download').hidden = true;
}

function showError(error) {
  $('status').textContent = error.message || String(error);
  $('status').className = 'status error';
}
function setStatus(message) {
  $('status').textContent = message;
  $('status').className = 'status';
}
async function postJson(path, data) {
  const response = await fetch(path, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(data)
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'Request failed');
  return result;
}
function candidateLabel(star) {
  return `${star.name} — mag ${star.mag.toFixed(2)}, ${star.separation_deg.toFixed(4)}°`;
}
function renderReferenceList(container, references, kind) {
  container.replaceChildren();
  references.forEach((star, index) => {
    const wrapper = document.createElement('label');
    wrapper.className = 'star-option';
    const checkbox = document.createElement('input');
    checkbox.type = 'checkbox';
    checkbox.checked = true;
    checkbox.dataset.kind = kind;
    checkbox.dataset.index = String(index);
    wrapper.append(checkbox, document.createTextNode(' ' + candidateLabel(star)));
    container.append(wrapper);
  });
}
function chosenReferences() {
  const selected = [];
  document.querySelectorAll('.star-option input:checked').forEach((checkbox) => {
    const list = checkbox.dataset.kind === 'default' ? defaultReferences : customReferences;
    selected.push(list[Number(checkbox.dataset.index)]);
  });
  return selected;
}

async function findTargetCandidates(ra, dec, preferNearest = false) {
  const requestId = ++targetRequestId;
  invalidateActiveQuery();
  selectedTarget = null;
  $('query-section').hidden = true;
  $('target-section').hidden = true;
  setStatus('Searching catalogue…');
  const result = await postJson('/api/candidates', {ra, dec});
  if (requestId !== targetRequestId) return;
  targetCandidates = [...result.candidates].sort((a, b) => a.mag - b.mag);
  if (!targetCandidates.length) throw new Error('No catalogue stars found within 0.1°.');
  $('target-select').replaceChildren();
  targetCandidates.forEach((star, index) => {
    const option = document.createElement('option');
    option.value = String(index);
    option.textContent = candidateLabel(star);
    $('target-select').append(option);
  });
  const defaultIndex = preferNearest
    ? targetCandidates.reduce(
        (nearestIndex, star, index, candidates) =>
          star.separation_deg < candidates[nearestIndex].separation_deg
            ? index
            : nearestIndex,
        0
      )
    : 0;
  $('target-select').value = String(defaultIndex);
  $('target-section').hidden = false;
  await loadSelectedTargetReferences(requestId);
}

async function loadSelectedTargetReferences(requestId) {
  const target = targetCandidates[Number($('target-select').value)];
  if (!target) return;
  selectedTarget = target;
  setStatus('Finding available default references…');
  const result = await postJson('/api/references', {target});
  if (requestId !== targetRequestId || selectedTarget !== target) return;
  defaultReferences = result.references;
  customReferences = [];
  renderReferenceList($('default-references'), defaultReferences, 'default');
  renderReferenceList($('custom-references'), customReferences, 'custom');
  $('query-section').hidden = false;
  setStatus(defaultReferences.length
    ? `Loaded ${defaultReferences.length} default reference star(s).`
    : 'No default references with archived observations were found. Add one by coordinates.');
}

async function loadVariableStars() {
  const response = await fetch('/api/variable-stars');
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || 'Could not load variable stars.');
  variableStars = result.stars;
  const select = $('variable-star-select');
  select.replaceChildren();
  const placeholder = document.createElement('option');
  placeholder.value = '';
  placeholder.textContent = 'Select a known variable star';
  select.append(placeholder);
  variableStars.forEach((star, index) => {
    const option = document.createElement('option');
    option.value = String(index);
    option.textContent = `${star.name} — ${star.period_days} d`;
    select.append(option);
  });
  if (result.skipped_count) {
    setStatus(`${result.skipped_count} invalid variable-star CSV entr${result.skipped_count === 1 ? 'y was' : 'ies were'} skipped.`);
  }
}

$('variable-star-select').addEventListener('change', (event) => {
  const selectedIndex = event.currentTarget.value;
  const star = selectedIndex === '' ? null : variableStars[Number(selectedIndex)];
  if (!star) return;
  $('coordinates-form').elements.namedItem('ra').value = String(star.ra);
  $('coordinates-form').elements.namedItem('dec').value = String(star.dec);
  $('period').value = String(star.period_days);
});

loadVariableStars().catch(showError);

$('coordinates-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  try {
    const data = new FormData(event.currentTarget);
    const ra = Number(data.get('ra'));
    const dec = Number(data.get('dec'));
    const selectedIndex = $('variable-star-select').value;
    const selectedStar = selectedIndex === '' ? null : variableStars[Number(selectedIndex)];
    const preferNearest = selectedStar?.ra === ra && selectedStar?.dec === dec;
    await findTargetCandidates(ra, dec, preferNearest);
  } catch (error) { showError(error); }
});

$('target-select').addEventListener('change', async () => {
  const requestId = ++targetRequestId;
  invalidateActiveQuery();
  $('query-section').hidden = true;
  try {
    await loadSelectedTargetReferences(requestId);
  } catch (error) { showError(error); }
});

$('find-reference').addEventListener('click', async () => {
  try {
    const ra = Number($('reference-ra').value);
    const dec = Number($('reference-dec').value);
    const result = await postJson('/api/candidates', {ra, dec});
    if (!result.candidates.length) throw new Error('No catalogue stars found within 0.1° of those coordinates.');
    $('custom-candidates').replaceChildren();
    result.candidates.forEach((star, index) => {
      const option = document.createElement('option');
      option.value = String(index);
      option.textContent = candidateLabel(star);
      $('custom-candidates').append(option);
    });
    window.pendingCustomCandidates = result.candidates;
    $('custom-candidates-label').hidden = false;
    $('add-reference').hidden = false;
    setStatus('Choose the catalogue star to add as a reference.');
  } catch (error) { showError(error); }
});

$('add-reference').addEventListener('click', () => {
  const candidate = window.pendingCustomCandidates[Number($('custom-candidates').value)];
  if (candidate.name === selectedTarget.name) {
    showError(new Error('The target cannot also be a reference.'));
    return;
  }
  if (customReferences.some((star) => star.name === candidate.name) ||
      defaultReferences.some((star) => star.name === candidate.name)) {
    showError(new Error('That star is already selected as a reference.'));
    return;
  }
  customReferences.push(candidate);
  renderReferenceList($('custom-references'), customReferences, 'custom');
  setStatus(`Added ${candidate.name} as a reference.`);
});

$('run-query').addEventListener('click', async () => {
  try {
    const requestId = targetRequestId;
    const target = selectedTarget;
    const rawPeriod = $('period').value.trim();
    const period = rawPeriod === '' ? null : Number(rawPeriod);
    const bins = Number($('bins').value);
    const references = chosenReferences();
    if (!target) throw new Error('Find and select a target star first.');
    if (period !== null && (!Number.isFinite(period) || period <= 0)) throw new Error('Period must be greater than zero.');
    if (!Number.isInteger(bins) || bins < 1 || bins > 2000) throw new Error('Bins must be an integer from 1 to 2000.');
    if (!references.length) throw new Error('Select at least one reference star.');
    invalidateActiveQuery();
    setStatus('Starting query…');
    const job = await postJson('/api/query', {
      target,
      references,
      method: $('differential-method').value,
      period_days: period,
      phase_bins: bins,
      include_station_map: $('include-station-map').checked,
      include_data_archive: $('include-data-archive').checked,
      plot_all_raw_data: $('plot-all-raw-data').checked,
      plot_predicted_light_curve: $('plot-predicted-light-curve').checked,
      use_all_observations: $('use-all-observations').checked
    });
    if (requestId !== targetRequestId || selectedTarget !== target) return;
    activeQueryId = job.id;
    setStatus(`Query ${job.id} is running…`);
    const poll = async () => {
      try {
        const status = await fetch(`/api/jobs/${encodeURIComponent(job.id)}`).then((r) => r.json());
        if (activeQueryId !== job.id) return;
        if (status.status === 'failed') {
          clearInterval(pollTimer);
          pollTimer = null;
          activeQueryId = null;
          showError(new Error(status.error));
        } else if (status.status === 'complete') {
          clearInterval(pollTimer);
          pollTimer = null;
          activeQueryId = null;
          $('plot').src = `/plots/${encodeURIComponent(job.id)}.png`;
          if (status.include_data_archive) {
            $('data-download').href = `/data/${encodeURIComponent(job.id)}.tar.bz2`;
            $('data-download').hidden = false;
          }
          $('profile-download').href = `/profiles/${encodeURIComponent(job.id)}.json`;
          $('profile-download').hidden = false;
          $('metadata').textContent =
            `Target: ${status.target_name} | References: ${status.reference_names.join(', ')} | ` +
            `Method: ${status.method} | ` +
            (status.period_days === null
              ? `Unfolded light curve | Time bins: ${status.phase_bins} | `
              : `Period: ${status.period_days} d | Bins: ${status.phase_bins} | `) +
            `Observations: ${status.use_all_observations ? 'all' : 'random sample, max 100,000'}`;
          $('results').hidden = false;
          setStatus(`Query complete in ${status.duration_seconds.toFixed(1)} seconds.`);
        }
      } catch (error) {
        if (activeQueryId === job.id) {
          clearInterval(pollTimer);
          pollTimer = null;
          activeQueryId = null;
          showError(error);
        }
      }
    };
    pollTimer = setInterval(poll, 1000);
    poll();
  } catch (error) { showError(error); }
});
</script>
</body>
</html>
"""


def _validate_coordinates(ra, dec):
    """Convert and validate an RA/Dec pair in degrees."""
    try:
        ra = float(ra)
        dec = float(dec)
    except (TypeError, ValueError) as error:
        raise ValueError("RA and Dec must be numeric degrees") from error
    if not math.isfinite(ra) or not 0.0 <= ra <= 360.0:
        raise ValueError("RA must be between 0 and 360 degrees")
    if not math.isfinite(dec) or not -90.0 <= dec <= 90.0:
        raise ValueError("Dec must be between -90 and 90 degrees")
    return ra, dec


def _catalog_candidates(catalog, ra, dec):
    """Return all catalogue stars within 0.1 degrees, brightest first."""
    ra, dec = _validate_coordinates(ra, dec)
    stars = catalog.queryRaDec(
        ra,
        dec,
        radius_deg=0.1,
        n_brightest=len(catalog.names),
    )[0]
    return [
        {
            "name": star[0],
            "ra": float(star[1]),
            "dec": float(star[2]),
            "mag": float(star[3]),
            "separation_deg": float(star[4]),
        }
        for star in stars
    ]


def _load_variable_stars(csv_path=_VARIABLE_STARS_CSV):
    """Load valid target coordinates and periods from the shared CSV."""
    required_columns = {"target_star", "target_ra", "target_dec", "period_days"}
    stars = []
    skipped_count = 0
    with open(csv_path, newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                "Variable-star CSV must contain target_star, target_ra, "
                "target_dec, and period_days columns"
            )

        for row in reader:
            try:
                name = (row.get("target_star") or "").strip()
                ra, dec = _validate_coordinates(
                    row.get("target_ra"),
                    row.get("target_dec"),
                )
                period_days = float(row["period_days"])
                if not name or not math.isfinite(period_days) or period_days <= 0:
                    raise ValueError("Invalid variable-star name or period")
            except (TypeError, ValueError):
                skipped_count += 1
                continue
            stars.append(
                {
                    "name": name,
                    "ra": ra,
                    "dec": dec,
                    "period_days": period_days,
                }
            )
    return stars, skipped_count


def _candidate_by_identity(catalog, candidate):
    """Validate a submitted candidate against the catalogue's 0.1-degree set."""
    if not isinstance(candidate, dict) or not isinstance(candidate.get("name"), str):
        raise ValueError("A catalogue candidate with name and coordinates is required")
    ra, dec = _validate_coordinates(candidate.get("ra"), candidate.get("dec"))
    matches = _catalog_candidates(catalog, ra, dec)
    for star in matches:
        if star["name"] == candidate["name"]:
            return star
    raise ValueError(
        "Catalogue star {!r} is not within 0.1 degrees of the submitted coordinates".format(
            candidate["name"]
        )
    )


def _reference_options(query, catalog):
    """Select and describe up to five eligible default reference stars."""
    names = query.selectReferenceStars(min_observations=1, n_references=5)
    candidates = catalog.queryRaDec(
        query.target_ra,
        query.target_dec,
        radius_deg=10.0,
        n_brightest=100,
    )[0]
    by_name = {
        star[0]: {
            "name": star[0],
            "ra": float(star[1]),
            "dec": float(star[2]),
            "mag": float(star[3]),
            "separation_deg": float(star[4]),
        }
        for star in candidates
    }
    return [by_name[name] for name in names if name in by_name]


def create_handler(catalog, archive_path, output_dir, username, password, sky_cache_dir=DEFAULT_CACHE_DIR,
                   debug_no_auth=False):
    """Create an authenticated handler bound to a catalogue and archive config.

    Arguments:
        catalog: [Catalog] Catalogue used for coordinate resolution.
        archive_path: [str or Path] Star archive root.
        output_dir: [str or Path] Directory for generated plots.
        username: [str] Required HTTP Basic username.
        password: [str] Required HTTP Basic password.

    Keyword arguments:
        sky_cache_dir: [str or Path] Directory populated by the sky worker.
        debug_no_auth: [bool] Disable authentication on a loopback-bound server only.

    Return:
        [type] A ``BaseHTTPRequestHandler`` subclass for the configured app.
    """
    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    variable_stars, skipped_variable_stars = _load_variable_stars()
    jobs = {}
    jobs_lock = threading.Lock()
    constellations = None
    constellation_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def _authorized(self):
            """Require valid HTTP Basic credentials for this request."""
            authorization = self.headers.get("Authorization", "")
            scheme, separator, credentials = authorization.partition(" ")
            if not separator or scheme.lower() != "basic":
                return False
            try:
                decoded = base64.b64decode(credentials, validate=True).decode("utf-8")
            except (binascii.Error, UnicodeDecodeError, ValueError):
                return False
            supplied_username, separator, supplied_password = decoded.partition(":")
            if not separator:
                return False
            username_matches = hmac.compare_digest(
                supplied_username.encode("utf-8"),
                username.encode("utf-8"),
            )
            password_matches = hmac.compare_digest(
                supplied_password.encode("utf-8"),
                password.encode("utf-8"),
            )
            return username_matches and password_matches

        def _require_authentication(self):
            """Send a Basic challenge when the request lacks valid credentials."""
            if debug_no_auth:
                if self.server.server_address[0] == "127.0.0.1":
                    return True
            elif self._authorized():
                return True
            self._send_json(401, {"error": "Authentication required"},
                            challenge=True)
            return False

        def _send_json_bytes(self, status_code, body, challenge=False, filename=None):
            compressed = _accepts_gzip(self.headers.get("Accept-Encoding", ""))
            if compressed:
                body = gzip.compress(body, compresslevel=5)
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Vary", "Accept-Encoding")
            if compressed:
                self.send_header("Content-Encoding", "gzip")
            if challenge:
                self.send_header("WWW-Authenticate", 'Basic realm="StarPipeline", charset="UTF-8"')
            if filename is not None:
                self.send_header("Content-Disposition", 'attachment; filename="{}"'.format(filename.replace('"', "")))
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status_code, payload, challenge=False):
            body = json.dumps(payload).encode("utf-8")
            self._send_json_bytes(status_code, body, challenge=challenge)

        def _read_json(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 65536:
                raise ValueError("Request body must be between 1 byte and 64 KiB")
            try:
                data = json.loads(self.rfile.read(length))
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                raise ValueError("Request body must be valid JSON") from error
            if not isinstance(data, dict):
                raise ValueError("JSON request body must be an object")
            return data

        def do_GET(self):
            nonlocal constellations
            if not self._require_authentication():
                return
            parsed_path = urlparse(self.path)

            if parsed_path.path == "/sky-geometry.js":
                body = _WEB_SKY_GEOMETRY.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed_path.path == "/api/sky/constellations":
                try:
                    with constellation_lock:
                        if constellations is None:
                            constellations = constellationLines()
                    self._send_json(200, constellations)
                except (OSError, ValueError) as error:
                    self._send_json(500, {"error": "Constellation data unavailable: {}".format(error)})
                return

            if parsed_path.path == "/sky":
                body = _WEB_SKY_HTML.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed_path.path == "/api/sky/stars":
                try:
                    index = readIndex(sky_cache_dir, archive_path)
                except (OSError, ValueError, KeyError) as error:
                    self._send_json(503, {"error": "Sky index unavailable; start the sky worker: {}".format(error)})
                    return
                available = []
                for star in index["stars"]:
                    try:
                        entry = readCurve(sky_cache_dir, star["name"])
                    except FileNotFoundError:
                        continue
                    except (OSError, ValueError) as error:
                        print("Sky light-curve cache unavailable for {}: {}".format(star["name"], error))
                        continue
                    if _skyCurveError(entry, index["archive"]) is None:
                        available.append(star)
                self._send_json(200, {"stars": available})
                return

            if parsed_path.path.startswith("/profiles/") and parsed_path.path.endswith(".json"):
                job_id = unquote(parsed_path.path[len("/profiles/"):-len(".json")])
                with jobs_lock:
                    job = jobs.get(job_id)
                    profile_path = job.get("profile_path") if job else None
                    is_complete = job and job["status"] == "complete"
                if not is_complete or profile_path is None:
                    self._send_json(404, {"error": "Query time profile is not available"})
                    return
                try:
                    body = Path(profile_path).read_bytes()
                except OSError:
                    self._send_json(404, {"error": "Query time profile is no longer available"})
                    return
                self._send_json_bytes(200, body, filename=Path(profile_path).name)
                return
            if parsed_path.path == "/":
                body = _HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed_path.path == "/api/variable-stars":
                self._send_json(
                    200,
                    {
                        "stars": variable_stars,
                        "skipped_count": skipped_variable_stars,
                    },
                )
                return

            if parsed_path.path.startswith("/api/jobs/"):
                job_id = unquote(parsed_path.path.rsplit("/", 1)[-1])
                with jobs_lock:
                    job = jobs.get(job_id)
                    if job is not None:
                        job = dict(job)
                if job is None:
                    self._send_json(404, {"error": "Query job not found"})
                else:
                    job.pop("plot_path", None)
                    job.pop("data_path", None)
                    job.pop("profile_path", None)
                    self._send_json(200, job)
                return

            if parsed_path.path.startswith("/plots/") and parsed_path.path.endswith(".png"):
                job_id = unquote(parsed_path.path[len("/plots/"):-len(".png")])
                with jobs_lock:
                    job = jobs.get(job_id)
                    plot_path = job.get("plot_path") if job else None
                    is_complete = job and job["status"] == "complete"
                if not is_complete or plot_path is None:
                    self._send_json(404, {"error": "Plot is not available"})
                    return
                try:
                    body = Path(plot_path).read_bytes()
                except OSError:
                    self._send_json(404, {"error": "Plot file is no longer available"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed_path.path.startswith("/data/") and parsed_path.path.endswith(".tar.bz2"):
                job_id = unquote(parsed_path.path[len("/data/"):-len(".tar.bz2")])
                with jobs_lock:
                    job = jobs.get(job_id)
                    data_path = job.get("data_path") if job else None
                    is_complete = job and job["status"] == "complete"
                if not is_complete or data_path is None:
                    self._send_json(404, {"error": "Query data is not available"})
                    return
                try:
                    data_file = open(data_path, "rb")
                except OSError:
                    self._send_json(404, {"error": "Query data archive is no longer available"})
                    return
                with data_file:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-bzip2")
                    self.send_header(
                        "Content-Disposition",
                        'attachment; filename="{}"'.format(
                            Path(data_path).name.replace('"', "")
                        ),
                    )
                    self.send_header("Content-Length", str(os.fstat(data_file.fileno()).st_size))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    shutil.copyfileobj(data_file, self.wfile)
                return

            self._send_json(404, {"error": "Not found"})

        def do_POST(self):
            if not self._require_authentication():
                return
            parsed_path = urlparse(self.path)
            try:
                data = self._read_json()
                if parsed_path.path == "/api/sky/query":
                    name = data.get("name")
                    try:
                        index = readIndex(sky_cache_dir, archive_path)
                    except (OSError, ValueError, KeyError) as error:
                        self._send_json(503, {"error": "Sky index unavailable; start the sky worker: {}".format(error)})
                        return
                    star = next((star for star in index["stars"] if star["name"] == name), None)
                    if not isinstance(name, str) or star is None:
                        raise ValueError("Star is not in the sky index")
                    try:
                        entry = readCurve(sky_cache_dir, name)
                    except FileNotFoundError:
                        self._send_json(503, {"error": "Light curve has not been built yet"})
                        return
                    except (OSError, ValueError) as error:
                        self._send_json(503, {"error": "Light-curve cache unavailable: {}".format(error)})
                        return
                    unavailable = _skyCurveError(entry, index["archive"])
                    if unavailable:
                        self._send_json(503, {"error": unavailable})
                        return
                    curve = entry["curve"]
                    cached_star = entry["star"]
                    warning = entry.get("error")
                    if cached_star != star and not warning:
                        warning = "Star metadata changed; a rebuild is pending"
                    prediction = None
                    prediction_warning = None
                    if curve.get("period_days") is not None:
                        try:
                            gcvs = _default_gcvs_catalog()
                            phase = np.linspace(curve["x_min"], curve["x_max"], 1001)
                            dates = curve["epoch_jd"] + phase * curve["period_days"]
                            magnitudes = gcvs.expectedMagnitude(cached_star["ra"], cached_star["dec"], dates)
                            if not np.all(np.isfinite(magnitudes)):
                                raise ValueError("GCVS prediction contains non-finite magnitudes")
                            prediction = {"name": gcvs.nearestStar(cached_star["ra"], cached_star["dec"]).name,
                                          "points": list(map(list, zip(phase.tolist(), magnitudes.tolist())))}
                        except (OSError, LookupError, ValueError) as error:
                            prediction_warning = str(error)
                    self._send_json(200, {"curve": curve, "star": cached_star, "warning": warning,
                                          "built_at": entry.get("built_at"), "prediction": prediction,
                                          "prediction_warning": prediction_warning})
                    return

                if parsed_path.path == "/api/sky/stations":
                    names = data.get("stations")
                    if (not isinstance(names, list) or len(names) > 1000
                            or not all(isinstance(name, str) and name for name in names)):
                        raise ValueError("stations must be a list of up to 1000 station names")
                    coordinates = getStationCoordinates(names)
                    self._send_json(200, {"coordinates": coordinates,
                                          "missing": [name for name in names if name not in coordinates],
                                          "coastlines": _world_coastline_segments()})
                    return

                if parsed_path.path == "/api/sky/station-curves":
                    name, names, bin_index = data.get("name"), data.get("stations"), data.get("bin_index")
                    if (not isinstance(name, str) or not isinstance(names, list) or not names
                            or len(names) > 1000
                            or not all(isinstance(item, str) and item for item in names)
                            or len(set(names)) != len(names)
                            or isinstance(bin_index, bool) or not isinstance(bin_index, int)):
                        raise ValueError("A star, bin index and non-empty list of unique station names are required")
                    try:
                        index = readIndex(sky_cache_dir, archive_path)
                    except (OSError, ValueError, KeyError) as error:
                        self._send_json(503, {"error": "Sky index unavailable; start the sky worker: {}".format(error)})
                        return
                    star = next((item for item in index["stars"] if item["name"] == name), None)
                    if star is None:
                        raise ValueError("Star is not in the sky index")
                    try:
                        entry = readCurve(sky_cache_dir, name)
                    except (OSError, ValueError) as error:
                        self._send_json(503, {"error": "Light-curve cache unavailable: {}".format(error)})
                        return
                    if entry.get("archive") != index["archive"] or entry.get("curve") is None:
                        self._send_json(503, {"error": "Light curve is not available for this archive"})
                        return
                    curve = entry["curve"]
                    bin_data = next((item for item in curve["bins"] if item["index"] == bin_index), None)
                    if bin_data is None or not set(names).issubset({item["station"] for item in bin_data["stations"]}):
                        raise ValueError("Stations must belong to the selected light-curve bin")
                    cached_star = entry.get("star")
                    if (not isinstance(cached_star, dict)
                            or not isinstance(cached_star.get("mag"), (int, float))
                            or not math.isfinite(cached_star["mag"])):
                        self._send_json(503, {"error": "Light-curve catalogue magnitude unavailable; rebuild the sky cache"})
                        return
                    query = Query(cached_star["ra"], cached_star["dec"], catalog=catalog,
                                  archive_path=archive_path, target_name=name)
                    curves = stationLightCurves(query, curve["references"], names)
                    self._send_json(200, {"stations": curves, "catalog_magnitude": cached_star["mag"],
                                          "references": curve["references"]})
                    return

                if parsed_path.path == "/api/candidates":
                    candidates = _catalog_candidates(
                        catalog,
                        data.get("ra"),
                        data.get("dec"),
                    )
                    self._send_json(200, {"candidates": candidates})
                    return

                if parsed_path.path == "/api/references":
                    target = _candidate_by_identity(catalog, data.get("target"))
                    query = Query(
                        target["ra"],
                        target["dec"],
                        catalog=catalog,
                        archive_path=archive_path,
                        target_name=target["name"],
                    )
                    self._send_json(
                        200,
                        {"references": _reference_options(query, catalog)},
                    )
                    return

                if parsed_path.path == "/api/query":
                    target = _candidate_by_identity(catalog, data.get("target"))
                    raw_period_days = data.get("period_days")
                    period_days = (
                        None
                        if raw_period_days is None or raw_period_days == ""
                        else float(raw_period_days)
                    )
                    raw_phase_bins = data.get("phase_bins")
                    phase_bins = int(raw_phase_bins)
                    references = data.get("references")
                    requested_method = data.get("method", "")
                    include_station_map = data.get("include_station_map", False)
                    include_data_archive = data.get("include_data_archive", False)
                    plot_all_raw_data = data.get("plot_all_raw_data", False)
                    plot_predicted_light_curve = data.get(
                        "plot_predicted_light_curve",
                        True,
                    )
                    use_all_observations = data.get("use_all_observations", False)
                    if period_days is not None and (
                        not math.isfinite(period_days) or period_days <= 0
                    ):
                        raise ValueError("Period must be a positive finite number")
                    if not isinstance(include_station_map, bool):
                        raise ValueError("include_station_map must be a boolean")
                    if not isinstance(include_data_archive, bool):
                        raise ValueError("include_data_archive must be a boolean")
                    if not isinstance(plot_all_raw_data, bool):
                        raise ValueError("plot_all_raw_data must be a boolean")
                    if not isinstance(plot_predicted_light_curve, bool):
                        raise ValueError(
                            "plot_predicted_light_curve must be a boolean"
                        )
                    if not isinstance(use_all_observations, bool):
                        raise ValueError("use_all_observations must be a boolean")
                    if (
                        isinstance(raw_phase_bins, bool)
                        or phase_bins != float(raw_phase_bins)
                        or phase_bins < 1
                        or phase_bins > 2000
                    ):
                        raise ValueError("Phase bins must be from 1 to 2000")
                    if not isinstance(references, list) or not references:
                        raise ValueError("At least one reference star must be selected")
                    if not isinstance(requested_method, str):
                        raise ValueError("Differential method must be a string")

                    selected_references = []
                    for submitted_reference in references:
                        reference = _candidate_by_identity(catalog, submitted_reference)
                        if reference["name"] == target["name"]:
                            raise ValueError("The target cannot also be a reference")
                        if reference["name"] not in {
                            item["name"] for item in selected_references
                        }:
                            selected_references.append(reference)

                    query = Query(
                        target["ra"],
                        target["dec"],
                        catalog=catalog,
                        archive_path=archive_path,
                        target_name=target["name"],
                    )
                    query.applyReferenceStars(
                        [reference["name"] for reference in selected_references]
                    )
                    if requested_method:
                        if requested_method not in Query._DIFFERENTIAL_METHODS:
                            raise ValueError(
                                "Unsupported differential method {!r}".format(
                                    requested_method
                                )
                            )
                        method = requested_method
                    else:
                        method = (
                            "single_reference"
                            if len(selected_references) == 1
                            else "ensemble_mean"
                        )
                    if method == "single_reference" and len(selected_references) != 1:
                        raise ValueError(
                            "single_reference requires exactly one reference star"
                        )
                    if method == "least_squares" and len(selected_references) < 2:
                        raise ValueError(
                            "least_squares requires at least two reference stars"
                        )
                    job_id = uuid.uuid4().hex
                    plot_path = output_dir / "{}.png".format(job_id)
                    data_path = (
                        output_dir / "{}.tar.bz2".format(job_id)
                        if include_data_archive
                        else None
                    )
                    profile_path = output_dir / "{}_time_profile.json".format(job_id)
                    job = {
                        "id": job_id,
                        "status": "queued",
                        "target_name": query.target_name,
                        "reference_names": query.reference_names,
                        "period_days": period_days,
                        "phase_bins": phase_bins,
                        "method": method,
                        "include_station_map": include_station_map,
                        "include_data_archive": include_data_archive,
                        "plot_all_raw_data": plot_all_raw_data,
                        "plot_predicted_light_curve": plot_predicted_light_curve,
                        "use_all_observations": use_all_observations,
                        "plot_path": str(plot_path),
                        "data_path": str(data_path) if data_path is not None else None,
                        "profile_path": str(profile_path),
                        "error": None,
                    }
                    with jobs_lock:
                        jobs[job_id] = job
                    worker = threading.Thread(
                        target=_run_query,
                        args=(
                            job_id,
                            query,
                            period_days,
                            phase_bins,
                            method,
                            include_station_map,
                            include_data_archive,
                            plot_all_raw_data,
                            use_all_observations,
                            plot_path,
                            data_path,
                            profile_path,
                            jobs,
                            jobs_lock,
                            plot_predicted_light_curve,
                        ),
                        daemon=True,
                    )
                    worker.start()
                    self._send_json(202, {"id": job_id, "status": "queued"})
                    return

                self._send_json(404, {"error": "Not found"})
            except (TypeError, ValueError) as error:
                self._send_json(400, {"error": str(error)})
            except Exception as error:
                print("StarPipeline web request failed: {}".format(error))
                self._send_json(500, {"error": "Internal query service error"})

        def log_message(self, format_string, *args):
            print("{} - {}".format(self.address_string(), format_string % args))

    return Handler


def _run_query(
    job_id,
    query,
    period_days,
    phase_bins,
    method,
    include_station_map,
    include_data_archive,
    plot_all_raw_data,
    use_all_observations,
    plot_path,
    data_path,
    profile_path,
    jobs,
    jobs_lock,
    plot_predicted_light_curve=True,
):
    """Generate the plot for one background job and update its status."""
    with jobs_lock:
        jobs[job_id]["status"] = "running"
    started_at = time.perf_counter()
    stage_timings = {}
    figure = None
    try:
        sampling_started = time.perf_counter()
        query.setObservationLimit(
            None if use_all_observations else 100_000,
        )
        stage_timings["observation_sampling_seconds"] = (
            time.perf_counter() - sampling_started
        )
        plot_started = time.perf_counter()
        with _PLOT_LOCK:
            if period_days is None:
                figure = plotUnfoldedDifferential(
                    query,
                    method=method,
                    time_bins=phase_bins,
                    output_dir=plot_path.parent,
                    output_filename=plot_path.name,
                )
            else:
                figure = plotQueryLayout(
                    query,
                    period_days=period_days,
                    method=method,
                    phase_bins=phase_bins,
                    include_station_map=include_station_map,
                    plot_all_raw_data=plot_all_raw_data,
                    plot_predicted_light_curve=plot_predicted_light_curve,
                    output_dir=plot_path.parent,
                    output_filename=plot_path.name,
                )
            plt.close(figure)
        stage_timings["plot_generation_seconds"] = time.perf_counter() - plot_started
        if include_data_archive:
            archive_started = time.perf_counter()
            _write_query_archive(query, data_path)
            stage_timings["data_archive_seconds"] = time.perf_counter() - archive_started
        stage_timings["worker_seconds"] = time.perf_counter() - started_at
        _write_query_profile(
            query,
            profile_path,
            {
                "job_id": job_id,
                "target_name": query.target_name,
                "reference_names": query.reference_names,
                "method": method,
                "period_days": period_days,
                "phase_bins": phase_bins,
                "include_data_archive": include_data_archive,
                "plot_all_raw_data": plot_all_raw_data,
                "plot_predicted_light_curve": plot_predicted_light_curve,
                "use_all_observations": use_all_observations,
                "max_observations": None if use_all_observations else 100_000,
                "timings": stage_timings,
            },
        )
        with jobs_lock:
            jobs[job_id]["status"] = "complete"
            jobs[job_id]["duration_seconds"] = time.perf_counter() - started_at
    except Exception as error:
        with _PLOT_LOCK:
            if figure is not None:
                plt.close(figure)
        with jobs_lock:
            jobs[job_id]["status"] = "failed"
            jobs[job_id]["error"] = str(error)
            jobs[job_id]["duration_seconds"] = time.perf_counter() - started_at


def _write_query_profile(query, profile_path, job_metadata):
    """Atomically save query operation profiles and web-job stage timings."""
    profile_path = Path(profile_path)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=profile_path.parent,
            prefix=".query_profile.",
            suffix=".tmp",
            delete=False,
        ) as profile_file:
            temporary_path = Path(profile_file.name)
            json.dump(
                {
                    "format_version": 1,
                    "job": job_metadata,
                    "query_profile": query.timeProfile(),
                },
                profile_file,
                indent=2,
                allow_nan=False,
            )
            profile_file.write("\n")
            profile_file.flush()
            os.fsync(profile_file.fileno())
        os.replace(temporary_path, profile_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _write_query_archive(query, archive_path):
    """Write all loader observations to a JD/star-keyed tar.bz2 archive.

    The JSON structure is ``{jd: {star: [observation, ...]}}``. The inner
    list preserves separate station measurements when more than one station
    reports the same star at the same Julian date.
    """
    archive_path = Path(archive_path)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_json = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=str(archive_path.parent),
            prefix="star_pipeline_data_",
            suffix=".json",
            delete=False,
        ) as json_file:
            temporary_json = Path(json_file.name)
            json_file.write("{")
            first_jd = True
            observation_fields = (
                "obs_mag",
                "cat_mag",
                "pixel_scale",
                "level",
                "amplitude",
                "fwhm",
                "background",
                "snr",
                "saturated_count",
                "star_count",
                "xi",
                "eta",
                "ra_cat",
                "dec_cat",
                "ra_obs",
                "dec_obs",
            )
            frame_dict = query._build_frame_dict()
            for jd in sorted(frame_dict):
                stations = frame_dict[jd]
                stars = {}
                for station, frame in stations.items():
                    for star_name, values in frame.items():
                        observation = {
                            "station": station,
                            "jd": jd,
                        }
                        observation.update(
                            (
                                field,
                                values[field]
                                if not isinstance(values[field], float)
                                or math.isfinite(values[field])
                                else None,
                            )
                            for field in observation_fields
                        )
                        stars.setdefault(star_name, []).append(observation)
                if not first_jd:
                    json_file.write(",")
                json.dump(str(jd), json_file)
                json_file.write(":")
                json.dump(stars, json_file, indent=4, allow_nan=False)
                first_jd = False
            json_file.write("}")

        with tarfile.open(str(archive_path), mode="w:bz2") as archive:
            archive.add(str(temporary_json), arcname="observations.json")
    except Exception:
        try:
            archive_path.unlink()
        except FileNotFoundError:
            pass
        raise
    finally:
        if temporary_json is not None:
            try:
                temporary_json.unlink()
            except FileNotFoundError:
                pass


def main(argv=None):
    """Start the internal StarPipeline web application.

    Arguments:
        argv: [list or None] Optional command-line arguments.

    Return:
        None

    Raises:
        OSError: If the configured output directory cannot be created or the
            server cannot bind to the requested address.
    """
    parser = argparse.ArgumentParser(
        description="Run the internal StarPipeline photometry web app."
    )
    parser.add_argument(
        "-c",
        "--config",
        nargs=1,
        metavar="CONFIG_PATH",
        help="Path to a config file; defaults to .config in the current directory.",
    )
    parser.add_argument(
        "--archive-path",
        default=LIGHT_CURVE_TEMPLATE_PATH,
        help="Root directory containing star/station observation archives.",
    )
    parser.add_argument(
        "--output-dir",
        default="/archive/lightcurves/plots/webapp",
        help="Directory for generated query plots.",
    )
    parser.add_argument(
        "--sky-cache-dir", default=DEFAULT_CACHE_DIR,
        help="Directory containing prebuilt sky curves from BuildWebSky.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address (defaults to localhost for internal use).",
    )
    parser.add_argument("--port", type=int, default=8080, help="HTTP port.")
    parser.add_argument("--debug-no-auth", action="store_true",
                        help="Disable authentication for local debugging (127.0.0.1 only).")
    args = parser.parse_args(argv)

    username = os.environ.get("STARPIPELINE_WEB_USERNAME")
    password = os.environ.get("STARPIPELINE_WEB_PASSWORD")
    if args.debug_no_auth and args.host != "127.0.0.1":
        parser.error("--debug-no-auth requires --host 127.0.0.1")
    if not args.debug_no_auth and (not username or not password):
        parser.error(
            "Set STARPIPELINE_WEB_USERNAME and STARPIPELINE_WEB_PASSWORD "
            "environment variables before starting the server."
        )
    if not args.debug_no_auth and ":" in username:
        parser.error("STARPIPELINE_WEB_USERNAME must not contain ':'")

    config_path = args.config[0] if args.config else os.path.join(os.getcwd(), ".config")
    config = cr.parse(os.path.expanduser(config_path))
    catalog = Catalog(config)
    archive_path = os.path.expanduser(args.archive_path)
    output_dir = os.path.expanduser(args.output_dir)

    server = ThreadingHTTPServer(
        (args.host, args.port),
        create_handler(catalog, archive_path, output_dir, username or "", password or "", args.sky_cache_dir,
                       debug_no_auth=args.debug_no_auth),
    )
    if args.debug_no_auth:
        print("WARNING: Authentication disabled for local debugging.")
    print("StarPipeline web app listening on http://{}:{}".format(*server.server_address))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Shutting down StarPipeline web app")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

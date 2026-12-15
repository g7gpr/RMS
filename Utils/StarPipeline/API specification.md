# StarPipeline Photometry Query API

## Status and scope

This document describes the query and plotting interfaces currently
implemented in `Query.py` and `Plots.py`. It replaces the earlier prototype
notes where those notes described planned behavior that is not present in the
code.

The query interface is coordinate-first: callers provide target coordinates,
and the catalogue supplies the internal star name and catalogue properties.
The current implementation reads the StarPipeline `.npy` archive directly;
storage independence is a design goal, not a property of the current code.

## Constructing a query

```python
import RMS.ConfigReader as cr

from RMS.Formats.StarCatalogQueries import Catalog
from Utils.StarPipeline.Query import Query

catalog = Catalog(cr.parse(".config"))
query = Query(
    ra=119.56549,
    dec=-49.2409,
    catalog=catalog,
    earliest_jd=2460300.0,
    latest_jd=2460400.0,
)
```

`ra` and `dec` are the requested right ascension and declination in degrees.
The query asks the catalogue for one candidate at each of 0.1, 1, and 10
degrees, stopping at the first radius that returns a result. The catalogue
returns candidates ordered by magnitude, so the first returned candidate is
used; the implementation does not search for the geometrically nearest object.
The resolved catalogue properties are exposed as `target_name`, `target_ra`,
`target_dec`, and `target_mag`. `ra` and `dec` retain the requested
coordinates.

`catalog` may be supplied directly. Otherwise, `Query` builds one from
`config`, or parses `.config` in the current working directory if neither is
provided. `archive_path` optionally overrides the root directory of the
star/station observation archive. `target_name` can optionally identify an
exact catalogue result at the supplied position; it is intended for workflows
where the user has selected a candidate from a catalogue search. Without it,
the query uses the catalogue's first result at the first successful search
radius.

`earliest_jd` and `latest_jd` are inclusive Julian-date limits. They may also
be changed with `setDateRange(earliest_jd=..., latest_jd=...)`; an omitted
bound is retained, not cleared. The method invalidates cached frame data and
returns the query object.

## SSH-backed queries

`QueryServer` and `QueryClient` provide the query API over an SSH transport
using Paramiko. The server resolves targets and reads its local archive;
returned NumPy arrays retain their dtype. Client authentication is restricted
to public keys listed in the server's `authorized_keys` file. The service
accepts only query-protocol messages: it does not provide a shell, command
execution, PTY, or SFTP access. The server machine must have this repository or
the package installed, its dependencies, and access to the archive.

The existing `Query` constructor can also select the remote implementation by
providing both `host` and `port`. In that form it returns a `QueryRemote`
instance; also provide the SSH username and client private-key path. A supplied
`catalog` remains local and is useful to callers such as CSV plotting that
resolve reference coordinates themselves. `config` and `archive_path` cannot
be supplied remotely because those paths are controlled by the server.

Generate a client key on the client machine, then install its `.pub` contents
in a dedicated authorized-keys file on the server. The service accepts plain
OpenSSH public-key lines; it skips authorized-key option-prefixed entries:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/starpipeline_query
```

Generate a server host key once and protect the private-key file with
filesystem permissions:

```bash
ssh-keygen -t ed25519 -f /etc/starpipeline/ssh_host_ed25519_key -N ''
```

Start the service on the server. It can listen on any available TCP port; open
that port only to intended clients using the host firewall or network policy.
The host private key is the server identity, while `authorized_keys` contains
the allowed client public keys:

```bash
~/vRMS/bin/python -m Utils.StarPipeline.QueryServer \
    --host 0.0.0.0 \
    --port 2222 \
    --host-key /etc/starpipeline/ssh_host_ed25519_key \
    --authorized-keys /etc/starpipeline/query_clients.authorized_keys \
    --config /home/observer/RMS/.config \
    --archive-path /archive/lightcurves/data/stars/star
```

Configure the server's host key in the client's trusted `known_hosts` file
using a fingerprint verified through a trusted channel. The client rejects
unknown host keys by default. It requires the private key explicitly and does
not fall back to passwords or the SSH agent:

```python
from Utils.StarPipeline.QueryClient import QueryClient

with QueryClient(
    ra=119.56549,
    dec=-49.2409,
    earliest_jd=2460300.0,
    latest_jd=2460400.0,
    host="star-pipeline.example.org",
    port=2222,
    username="query-client",
    key_filename="~/.ssh/starpipeline_query",
    known_hosts="~/.ssh/known_hosts",
) as query:
    observations = query.rawLightCurve()
    metadata = query.metadata()
```

The server controls its own config and archive paths; clients cannot choose
arbitrary server-side paths. Query methods are synchronous, and array results
are compressed in transit. Call `close()` or use a context manager to close
the connection. Static observation-file and metadata helpers run locally.

## Observations

### Raw light curve

```python
observations = query.rawLightCurve()
```

Returns a NumPy structured array sorted by Julian date. Its fields are:

| Field | Meaning |
|---|---|
| `station` | Station identifier |
| `jd` | Observation Julian date |
| `obs_mag` | Measured magnitude |
| `cat_mag` | Catalogue magnitude |
| `pixel_scale` | Pixel scale |
| `level`, `amplitude`, `fwhm`, `background`, `snr` | Measurement and image-quality values |
| `saturated_count`, `star_count` | Saturation and detected-star counts |
| `xi`, `eta` | Gnomonic offsets in arcseconds |
| `ra_cat`, `dec_cat` | Catalogue coordinates in degrees |
| `ra_obs`, `dec_obs` | Reconstructed observed coordinates in degrees |

An empty structured array is returned if there are no observations. The
structured field dtypes are defined by `Query.OBSERVATION_DTYPE`.

### Reference-star selection

Automatic selection searches the catalogue around the resolved target and
keeps stars that have archive observations and satisfy the magnitude
difference and observation-count limits:

```python
references = query.selectReferenceStars(
    max_mag_difference=1.0,
    min_observations=100,
    radius_deg=10.0,
    n_brightest=100,
    n_references=5,
)
```

`radius_deg` is the catalogue search radius. `n_brightest` limits the
catalogue candidates considered. `n_references` is an optional maximum; if
fewer eligible candidates exist, all are retained. When the maximum requires
reducing the candidate set, the implementation selects catalogue magnitudes
as evenly spaced as possible across the eligible magnitude range.

The method returns catalogue names and installs them as the query's selected
references. References can also be set explicitly:

```python
query.applyReferenceStars(["catalogue star name"])
```

This method accepts catalogue names, not coordinates, and validates that each
item is a string. It does not confirm that a name has archive data. The CSV
plotting interface described below accepts reference coordinates and resolves
them through the catalogue.

For faster exploratory queries, `setObservationLimit(100_000)` selects a
random subset of at most the requested number of target and reference
observations. Sampling keeps complete Julian-date/station frames together so
the target and reference measurements remain aligned. Pass `None` to use all
observations.

`referenceLightCurves()` returns date-filtered observation arrays for selected
references. `usedReferenceLightCurves()` returns only those reference
observations that coincide with the target at the same station and Julian
date.

### Differential light curves

```python
jd, differential, reference_mean, reference_scatter, reference_count = (
    query.differentialLightCurve(method="ensemble_mean")
)
```

Photometric residual is `obs_mag - cat_mag`. Differential magnitude is the
target residual minus the selected reference residual or ensemble statistic.
Supported methods are:

| Method | Calculation and return |
|---|---|
| `single_reference` | Target residual minus one reference residual. Requires exactly one selected reference; returns `(jd, differential)`. |
| `ensemble_mean` | Target residual minus the mean selected-reference residual. Returns `(jd, differential, reference_mean, reference_scatter, reference_count)`. |
| `ensemble_median` | Target residual minus the median selected-reference residual. Returns the same five arrays as `ensemble_mean`; `reference_mean` remains the arithmetic mean for diagnostics. |
| `least_squares` | Per frame, linearly maps the observed magnitudes of at least two selected reference stars to their catalogue magnitudes, then returns the mapped target magnitude minus its catalogue magnitude as `(jd, differential)`. Frames without two distinct reference observed magnitudes are omitted. |

Ensemble results include a frame when at least one selected reference is
present, provided references have been selected. With no selected references,
`ensemble_mean` requires at least three reference residuals, and therefore
produces no data from the query's target-only frame set. Results are ordered by
Julian date. Empty results are returned as empty arrays.

### Query timing profile

After reference selection or a light-curve query, `query.timeProfile()` returns
a dictionary describing the most recent operation. Existing query result
signatures are unchanged. Timings include archive reads (with per-star
breakdown), frame assembly, and the total differential-query duration; counts
include loaded observations, raw files, compacted chunks, and assembled frames.
Timing stages may be nested, so their durations should not be added together.

```python
jd, differential, *_ = query.differentialLightCurve(method="ensemble_mean")
profile = query.timeProfile()
print(profile["timings"])
print(profile["archive_read_by_star"])
```

## Metadata

```python
summary = query.metadata()
```

The result is a flat dictionary with this shape:

```python
{
    "target_name": "...",
    "target_ra": 0.0,             # resolved catalogue coordinates
    "target_dec": 0.0,
    "target_mag": 0.0,
    "observation_count": 0,       # target frames represented in grouped data
    "reference_count": 0,          # distinct stars co-observed with target
    "reference_stars": [],
    "query": {
        "ra": 0.0,                 # requested coordinates
        "dec": 0.0,
        "earliest_jd": None,
        "latest_jd": None,
    },
    "earliest_jd": None,           # observed bounds after date filtering
    "latest_jd": None,
}
```

Metadata requires target observations and raises `RuntimeError` if none are
available. Reference counts and names describe stars co-observed with the
target in the currently selected frame data; they are not per-reference
coverage statistics.

## Phase folding

```python
phase, magnitude, epoch = query.phaseFold(period_days=1.454485)
phase, differential, epoch = query.phaseFoldDifferential(
    period_days=1.454485,
    method="ensemble_mean",
)
```

Both methods return `(phase, values, epoch)`. If `epoch` is omitted, the
earliest observation in the selected light curve is used. Phases are wrapped
to the central cycle around zero and the values are repeated over three
adjacent cycles for plotting. The plotting functions normally display phase
from -1 to +1. Periods must be positive; an empty light curve raises an error.
Set `n_periods` to a positive integer greater than one to fold over that many
consecutive stellar periods instead. For example, `period_days=0.3` and
`n_periods=5` fold observations modulo 1.5 days, returning each observation
once with phase in `[-2.5, 2.5)` in units of the original 0.3-day period.
The same epoch must be supplied to compare independently folded light curves.
Remote queries using this option require an updated QueryServer.

## Plotting

Plotting functions are in `Utils.StarPipeline.Plots`, not methods on `Query`.
For example:

```python
from Utils.StarPipeline.Plots import plotQueryLayout

figure = plotQueryLayout(
    query,
    period_days=1.454485,
    method="ensemble_mean",
    output_dir="./plots",
    include_station_map=True,
)
```

`plotQueryLayout` saves a five-panel image by default: raw phase-folded observations,
differential phase-folded observations, a comparison of the target and
selected reference-star catalogue magnitudes, selected catalogue geometry
centred on the target (degrees), and the target's observed Xi/Eta positions
(arcseconds). In the magnitude comparison, star names are on the horizontal
axis, ordered by decreasing magnitude, and magnitudes decrease upwards. The
ensemble-mean differential curve is centred on its data mean rather than on
zero. The raw phase panel also overlays an estimated GCVS magnitude curve when
the target matches a GCVS entry with usable period, epoch, and magnitude
extrema. The estimate uses a piecewise approximation based on the GCVS
rise/eclipse duration and variability type; it is not a fitted light curve,
and differences in photometric band can affect the comparison. Set
`include_station_map=True` to add a full-width world map of
contributing stations at the bottom. It returns the Matplotlib figure and
leaves it open; callers that do not need it should close it. Plotting is
headless by default.
The phase plotting functions accept `n_periods`; when greater than one, both
phase panels span `-n_periods/2` to `+n_periods/2` and bin each interval
independently, retaining the configured number of bins per stellar period.

`Utils.StarPipeline.GCVS.GCVS` reads the pipe-delimited `share/gcvs5.txt`
catalog. `expectedMagnitude(ra, dec, jd)` matches the nearest entry by
great-circle separation (0.1 degrees by default) and returns an estimated
magnitude for a Julian date or array of dates. Entries with missing or
flagged magnitude extrema, epoch, or period cannot produce an estimate.

`plotStationLocations(station_names, axis=None, ...)` plots station longitude
and latitude on a low-resolution Natural Earth coastal outline. It returns the
containing Matplotlib figure. Pass an existing axis to draw the map as a panel
without saving a separate image; otherwise it saves `station_locations.png`
under `output_dir`. Station coordinates are cached under `/archive/cache/gmn`
for six hours; station names missing from the coordinate data are skipped.

`plotQueriesFromCsv(csv_path, catalog, ..., pdf_path=...)` generates one layout
per CSV row and, when `pdf_path` is specified, writes the layouts to a single
multi-page PDF as flattened raster pages. All row PNGs are staged in one
temporary directory for the whole CSV batch, then removed after the PDF is
written. If a CSV row has a non-empty `target_star` field, its value is used
for the plot title even when it does not match a catalogue name.
The CSV requires `target_ra`, `target_dec`, and `period_days`. Reference
coordinates are optional: if no reference coordinates are supplied, five
reference stars with archive observations are selected automatically using
the normal catalogue and magnitude filters. Otherwise, each supplied
coordinate is resolved to a catalogue object. Additional reference pairs may
use numeric suffixes, for example `reference_ra_2` and `reference_dec_2`. One
selected reference defaults to `single_reference`; multiple references
default to `ensemble_mean`. An optional `method` column or function argument
can override the method. The function returns the PDF path when a PDF is
generated; `show=True` is required to display figures. In CSV mode,
`output_dir` is retained for API compatibility but is not used.

`plotGCVSStarsFromArchive(catalog, pdf_path, ...)` creates a flattened PDF
with one page for each GCVS star that matches a catalogue target in the
photometry archive, has a usable positive period, and meets the requested
observation threshold. Entries without a usable period are skipped. Pages are
grouped by constellation, with nested PDF outline bookmarks for each
constellation and its stars. Periodic stars get folded plots, with a
raw-observation fallback if differential plotting is unavailable. The CLI
option `--gcvs-pdf-output PATH` enables this mode. By default, each page needs
at least 1,000 observations in
`/archive/lightcurves/data/stars/star`; override the threshold with
`--gcvs-min-observations COUNT`, the archive root with `--archive-path PATH`,
and the coordinate match radius with `--gcvs-match-radius-deg DEGREES`.
Use `--n-periods COUNT` with GCVS PDF, CSV PDF, or single-query plots to
display distinct periods instead of repeating one. The default is 1, which
preserves the existing plots, including raw-only GCVS fallback pages.
For example:

```bash
~/vRMS/bin/python Utils/StarPipeline/Plots.py \
    --config .config --gcvs-pdf-output ./gcvs.pdf --n-periods 5
```

To query the archive through `QueryServer`, supply `host`, `port`, `username`,
and `key_filename` keyword arguments (and optionally `known_hosts` and
`passphrase`). The client-side catalogue still resolves reference coordinates;
target and archive queries run on the server. Remote connections are closed
after each row.

The WebApp also provides a known-variable-star dropdown backed by
`share/variable_stars/VariableStars.csv`. Selecting a star searches the
catalogue at its listed coordinates, selects the nearest catalogue candidate
by default, and fills in its listed period. Manually entered coordinates
continue to default to the brightest candidate. Invalid CSV rows are omitted
from the dropdown; manual coordinate entry remains available. The query
settings include a checked-by-default option to show the estimated GCVS
light curve on folded plots; uncheck it to omit the prediction.

The `Plots.py` command-line interface supports single-query and CSV modes.
Single-query mode takes `--ra`, `--dec`, and `--n-references`; CSV mode uses
`--csv` and requires `--pdf-output PATH` for the combined multi-page PDF.
Use `--include-station-map` in either mode to add a map of contributing
stations to each plot (including each page of a CSV PDF). Both modes save plots
without displaying them unless `--show` is supplied. For example:

```bash
~/vRMS/bin/python Utils/StarPipeline/Plots.py \
    --config .config \
    --csv targets.csv \
    --output-dir ./plots \
    --pdf-output ./plots/targets.pdf \
    --include-station-map
```

CSV queries can use the remote archive by adding the connection options. The
client key should be unencrypted for CLI use, and the server host key must
already be trusted in `known_hosts`:

```bash
~/vRMS/bin/python Utils/StarPipeline/Plots.py \
    --config .config \
    --csv targets.csv \
    --pdf-output ./plots/targets.pdf \
    --remote-host 192.168.217.110 \
    --remote-port 2222 \
    --remote-username query-client \
    --remote-key ~/.ssh/starpipeline_query \
    --remote-known-hosts ~/.ssh/known_hosts
```

## Internal web proof of concept

`WebApp.py` provides a small standard-library HTTP server for interactive
queries. Start it from the repository environment:

```bash
export STARPIPELINE_WEB_USERNAME='your-username'
read -rsp 'Web password: ' STARPIPELINE_WEB_PASSWORD; echo
export STARPIPELINE_WEB_PASSWORD

# In a separate terminal, start the continuous precomputation worker:
~/vRMS/bin/python -m Utils.StarPipeline.BuildWebSky \
    --config .config \
    --archive-path /archive/lightcurves/data/stars/star

# Start the web server:
~/vRMS/bin/python Utils/StarPipeline/WebApp.py \
    --config .config \
    --archive-path /archive/lightcurves/data/stars/star \
    --output-dir /archive/lightcurves/plots/webapp
```

The worker and server must use the same archive and cache. The default cache is
`/archive/lightcurves/plots/webapp/sky-cache`; configure both with worker
`--cache-dir` and server `--sky-cache-dir` if needed. The worker scans
continuously, waiting `--interval` seconds (default 300) after each complete
pass; `--once` runs one pass. The initial build of a large archive can take a
long time. It publishes the star index first and each curve as it completes.
The worker builds curves for every indexed archive star; stars without a known
period receive unfolded curves. All indexed stars remain eligible as
comparison stars.
The worker skips any star whose curve file already exists, even if the file is
stale, invalid, or records a previous build error. Remove that file to allow a
new build. Use `--star "star name" --once` to build only that exact indexed
star if its curve file is missing, including stars without a known period.
The full index remains available for reference selection. The same worker lock
applies, so stop another worker using the cache before running this mode.
Each pass checks the target and the ordered reference candidates examined up to
and including the fifth usable reference (or all candidates if fewer than five
are usable). Changes to their files, the relevant candidate order, or period
metadata trigger a rebuild. Candidates beyond the fifth usable reference cannot
affect the selection unless an earlier candidate or the order changes.
Existing cache entries are rebuilt once to record this dependency information.
Changes that occur during a pass are picked up in a later
pass. The worker retains the previous curve if rebuilding fails, reports the
failure on the web page, and retries on subsequent passes. Stars without a
prebuilt curve, including those with no suitable reference observations, show
an explicit unavailable message. A lock prevents multiple workers from
writing the same cache. Source files are not changed. Restart the worker if
the underlying star catalogue itself changes.

By default, the server binds to `127.0.0.1:8080`. The browser workflow searches
the catalogue within 0.1 degrees of entered coordinates, displays all
returned stars ordered by magnitude, and lets the user choose the exact
target. The user can retain the five automatically selected references,
adjust their selection, or search for a custom reference by coordinates.
Period and bin count can be supplied before a plot job is started. If the
period is left blank, the web app plots the unfolded differential light curve
against Julian date, averaging observations into equal-width time bins;
otherwise it generates the phase-folded query layout using phase bins.

The sky explorer (`/sky`) displays indexed stars with available prebuilt light
curves in a perspective view from inside the celestial sphere. It checks the
curve cache when the map is loaded, so newly built curves appear on reload
without restarting the web server. Returning from a light curve reuses the map
data and viewing position; reload the page to see newly built curves. A previously built curve remains visible if
its rebuild fails and the worker retained it.
Drag continuously around the sky and use the mouse wheel or a two-finger pinch
to zoom; the maximum diagonal field of view is 90 degrees. Constellation figures and J2000
boundaries are drawn from the catalogues in `share/`. Choosing a star in the
map controls search centers it at a 5-degree diagonal field of view. Press
Ctrl-F on the sky map to open and focus the star search. Stars are
labelled by catalogue name when the diagonal field of view is below 8 degrees; clicking
the star on the map opens its light curve in the same tab. Periods come from the nearest
catalogue match within 0.1 degrees of GCVS and `VariableStars.csv` positions;
CSV matches take precedence. Period-source labels are shown on the plot.
The explorer selects up to five nearby archived reference stars within one
catalogue magnitude and 10 degrees that share at least one observed frame with
the target, and uses the ensemble mean differential method. The worker reuses
the selected observation arrays and matches them by station and Julian date
without building the general-purpose frame dictionary. It folds known-period
stars over three distinct periods, displaying phase -1.5 to +1.5 with 100 bins
per period. Observations separated by three periods share a bin, but adjacent
periods are not repeated copies. For a star without a period it uses 1,000
equal-width Julian-date bins across
the full time range otherwise. Bin and station error bars are sample standard
errors of their means; they are unavailable for a single observation. A line
connects the means of successive populated light-curve bins, including across
empty bins. Click a
bin to see the individual station means, counts and error bars. Missing
references or coincident measurements are reported rather than silently
substituting raw photometry. Sky curves are served directly from the worker's
prebuilt cache; the separate, configurable query form still computes on demand.
The bin view fetches a live station map using the same GMN station coordinates
and Natural Earth coastline sources as the PDF plots; markers are unlabelled and
stations without known coordinates are listed. Select one or more stations in
the table and choose **Plot selected stations** to retrieve their individual
unfolded light curves from the archive. The selected curves use the cached
reference stars and the same station-and-JD matching as the prebuilt curve.
They share 1,000 equal-width Julian-date bins across their combined matched
observation range; the points are bin means, not individual observations.
Stations without matching observations are reported. All three charts show the catalogue magnitude as a dashed
red line. For folded curves, a purple GCVS estimate is displayed when a
matching entry has usable elements, evaluated at the curve epoch plus each
displayed phase times its folding period. This is an approximate prediction;
if the adopted folding period differs from GCVS, different cycles folded
together may not share the plotted estimate.
The main light-curve plot shows differential magnitudes relative to the
catalogue value, with zero centred on the y-axis and at most nine evenly spaced
labels using convenient magnitude intervals. Its header retains the catalogue
magnitude. The station plots display
catalogue-referenced apparent magnitudes: the cached target catalogue magnitude
is added to each differential mean. Error bars are unchanged. The JSON curve
values remain differential.
Web JSON responses use gzip when the client advertises support via
`Accept-Encoding`; browsers decompress them automatically. Other clients can
continue to request uncompressed JSON.

Plot generation runs in a background thread; the page polls for completion and
displays the resulting image. Completed queries also provide a download link
for a `.tar.bz2` archive containing `observations.json`. The JSON structure is
`{jd: {star: [observation, ...]}}`; each observation includes every field
produced by the binary loader (`station`, `jd`, observed/catalogue magnitude,
pixel scale, photometry, and catalogue/observed astrometry). The list permits
multiple stations to report a star at the same JD. Job state is in memory and
is lost when the server stops. This is a proof of concept, not a
production-hardened service. The server requires HTTP Basic authentication
using the two environment variables shown above. The browser prompts for
credentials. Basic authentication does not encrypt credentials or traffic;
use it only over a trusted VPN, or put the app behind HTTPS. Do not bind
publicly without additional operational protections.

For local debugging only, `WebApp.py --debug-no-auth` bypasses authentication
and does not require the credential environment variables. This switch requires
binding to `127.0.0.1` and allows any local process to access the application;
do not expose it through a network proxy or tunnel.

## Current limitations

- The query reader is tied to the current star/station `.npy` layout and
  filename encoding.
- Explicit references on `Query` are specified by catalogue name. Coordinate
  inputs are supported by the CSV plotting workflow, which resolves them to
  catalogue names, and the web workflow resolves user-selected coordinates to
  exact catalogue candidates.
- `metadata()` does not return separate per-reference observation ranges.
- There is no `query.plot()` method; plotting is provided by `Plots.py`.

Storage details and the exact binary encoding are documented in
[`Storage.md`](Storage.md).

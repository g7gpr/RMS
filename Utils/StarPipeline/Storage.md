# StarPipeline Photometry Archive Storage

## Status and scope

This document describes the format written by `LightCurves.process` and read
by `Query.loadObservationFile`. It documents the current implementation rather
than a proposed future format.

The persistent per-star observations are NumPy `.npy` arrays. The query reader
depends on both their directory layout and filename metadata; changing either
requires a compatible reader update. Temporary extracted GMN archives and
minimal `.tar.bz2` cache files are upstream processing inputs, not the
per-observation light-curve store described here.

## Directory layout

The worker writes one file per star, station, and observation session:

```text
<archive_root>/
    <catalogue_star_name>/
        <station_id>/
            <station>_<schema>_<session_and_metadata>.npy
```

The current worker passes `/archive/lightcurves/data/stars/star` as
`<archive_root>`. Each filename starts with the station ID followed by its
three-digit schema version:

```text
/archive/lightcurves/data/stars/star/
    V Puppis/
        NZ003A/
            NZ003A_000_20261102_143210_123456_4530000_119565490_-49240900_1234.npy
```

The `star` directory is the root path component; star names are subdirectories
under it. The station directory is taken from the observation configuration.
The query reader recursively finds `.npy` files under a star directory, or
under specified station subdirectories.

## Filename metadata

The current filename stem has nine underscore-separated fields:

```text
<station>_<schema>_<YYYYMMDD>_<HHMMSS>_<microseconds>_
<catalog_mag_x1e6>_<catalog_ra_x1e6>_<catalog_dec_x1e6>_
<pixel_scale_x1000>
```

The `.npy` suffix follows the final field. For example:

```text
NZ003A_000_20261102_143210_123456_4530000_119565490_-49240900_1234.npy
```

decodes as:

| Component | Decoded value |
|---|---|
| Station | `NZ003A` |
| Schema | `000` (`int16`) or `001` (`int32`) |
| Session start | `2026-11-02 14:32:10.123456` |
| Catalogue magnitude | `4.53` |
| Catalogue RA | `119.56549` degrees |
| Catalogue Dec | `-49.2409` degrees |
| Pixel scale | `1.234` in the platepar's `F_scale` units |

Magnitude and coordinates are converted to integer millionths when the worker
builds the filename. Pixel scale is rounded to integer thousandths. The query
reader uses the timestamp and these encoded values to reconstruct fields not
repeated in each record.

The reader also accepts legacy eight-field filenames as schema `000`, and
temporary schema-first names (`000_<station>_...` or `001_<station>_...`) for
compatibility. The one-time migration utility rewrites legacy and schema-first
names to the current station-first format.

## NumPy array format

Each file contains a two-dimensional array with 11 columns. Schema `000` uses
dtype `int16`; schema `001` uses dtype `int32`.
Each row is one observation. The writer builds rows in this order:

| Column | Stored quantity | Encoding / reconstruction |
|---:|---|---|
| 0 | Offset from session start | `int((observation_jd - session_jd) * 10000)`; add `offset / 10000` days to the session JD |
| 1 | Magnitude residual | Rounded `100 * (observed_mag - catalogue_mag)`; add `residual / 100` to catalogue magnitude |
| 2 | Level | Measurement value, stored as an integer |
| 3 | Amplitude | Measurement value, stored as an integer |
| 4 | FWHM | `100 * FWHM`; divide by 100 |
| 5 | Background | Measurement value, stored as an integer |
| 6 | SNR | `100 * SNR`; divide by 100 |
| 7 | Saturated-pixel count | Measurement value, stored as an integer |
| 8 | Detected-star count | Number of stars detected in the frame |
| 9 | Xi offset | Gnomonic offset in arcseconds |
| 10 | Eta offset | Gnomonic offset in arcseconds |

The JD offset has a nominal step of `0.0001` day (8.64 seconds); because the
writer converts with `int`, it truncates rather than rounds. Residual magnitude
has a nominal step of `0.01` magnitude and is rounded before storage. FWHM and
SNR have nominal steps of `0.01` in their respective units. Xi and Eta are
converted to integers when the record array is built, so their sub-arcsecond
fraction is not preserved.

The writer stores records as `int16` when every value fits its signed range;
otherwise it stores the whole file as `int32`. The schema in the filename must
match the array dtype. Raw files are written to a temporary file in the
station directory and atomically renamed into place, so readers and the
compactor do not encounter a partially written `.npy` file.

## Unfolded, ensemble-calibrated light curves

`Utils.StarPipeline.UnfoldedLightCurves` creates one `unfolded.npy` file per
star, grouped under an output root separate from the observation archive. It
groups source files by station and session. For each target star, it uses only
same-frame stars within 10 degrees of its catalogue position as references,
matching the default spatial radius in `Query.selectReferenceStars`. In each
frame the target is calibrated against the mean `(observed magnitude -
catalogue magnitude)` of those references. Frames without another usable
nearby star are skipped. The calibrated magnitude is the target's observed
magnitude minus that reference mean. Source-file coordinates are read from
filename metadata so distant observations need not be loaded.

Each output is a one-dimensional structured NumPy array with two signed
integer fields:

| Field | Encoding |
|---|---|
| `jd` | Julian date multiplied by 86,400 and rounded to the nearest second |
| `magnitude` | Calibrated magnitude multiplied by 10,000 and rounded to the nearest `0.0001` mag |

Divide the fields by their respective scales to recover Julian date and
magnitude. Separate observations are retained even if their encoded
`(jd, magnitude)` values are identical. Each run first indexes source paths by
station and session, then processes one star's sessions and atomically writes
that star's complete output before moving to the next star. It does not stage
all stars' calibrated data before writing. Outputs are rebuilt from the
authoritative source files, so periodic runs include newly arrived observations
without duplicating previous runs. A per-star lock serializes concurrent output
writes. The command accepts `--archive-root` and `--output-dir`; by default the
output directory is a sibling named `unfolded`.

`Utils.StarPipeline.LightCurveAnalytics` groups observations by their stored
JD-second and averages magnitudes within each time bin before ranking stars
by robust scatter, calculated as `1.4826 × MAD` (median absolute deviation) of
the binned magnitudes. Stars with fewer than 10,000 finite time bins are
excluded. The CSV includes rank, star name, finite observation count, time-bin
count, repeated-bin count, median binned magnitude, variability scatter, and
pooled within-bin measurement scatter in magnitudes. The latter is a sample
standard deviation pooled across bins that contain repeated observations; it
is blank when no bin has multiple measurements.
The default report is `variability_rankings.csv` in the unfolded root; the
input root and report path can be set with `--unfolded-root` and `--output`.
This is an initial variability ranking, not a periodicity test; long-term
trends can also contribute to the scatter score.

## Incremental compacted archive

Raw per-session files remain authoritative and are never removed by
compaction. The compactor adds immutable NumPy chunks, partitioned
by star and session-start year. Each chunk can contain observations from
multiple stations:

```text
<star>/.compacted/<year>/
    manifest.json
    chunk_<unique-id>.npy
    chunk_<unique-id>.json
```

Each `.npy` chunk contains a two-dimensional array of 11-column `int16` rows,
using the same encoding as schema `000` session files. A matching JSON sidecar
lists each source path, its starting row and row count, the number of discarded
observations, and its decoded filename metadata (station, schema, session
start JD, catalogue magnitude and coordinates, and pixel scale). Session
metadata is stored once per session rather than once per observation. Source
rows from schema `001` are retained only when all their values fit in `int16`;
other rows are discarded individually and reported in the log and sidecar.
For each discarded row, the log prints the source file, zero-based row index,
all 11 named encoded values, and marks each value outside the signed `int16`
range. Use the encoding table above to interpret the stored values.
The authoritative raw files are unchanged, and uncompacted raw files retain
their normal behaviour until they are compacted.

The version 3 manifest lists every source file included in its chunks across
all stations, together with the chunk and sidecar filenames. Older compacted
formats are not supported; rebuild the compacted archive from raw session
files before querying it with this version.

The compaction worker scans all stations for each star. The first run for a
star/year compacts all of its source files immediately, even when fewer than
the configured threshold are present. Later runs add a chunk when at least
`--min-new-files` uncompacted sessions have accumulated across all stations
for that star/year (default: 10). Files below the threshold remain available
to queries as raw files and are picked up by a later run. A lock serializes
compaction for an individual star/year. Chunks and sidecars are written first; then the
manifest is atomically replaced. An interrupted run therefore leaves the
previous manifest and all raw source files intact. Unreferenced chunk files
from an interrupted publication are harmless and are not read.

The query reader loads each chunk array once and reconstructs its sessions
from their sidecar metadata, then reads only raw
files whose relative source paths are not listed as compacted. It never removes
or modifies source sessions. Query results continue to use the same structured
observation dtype regardless of whether a row came from a compacted chunk or a
raw session file.

Run a dry-run first, then execute the compactor:

```bash
~/vRMS/bin/python -m Utils.StarPipeline.CompactLightCurves --dry-run
~/vRMS/bin/python -m Utils.StarPipeline.CompactLightCurves
```

Use `--archive-root PATH` to select a different archive and
`--min-new-files COUNT` to change the incremental batch threshold. Use
`--star "Caph"` to compact only that exact star directory (quote names with
spaces); omit it to process all stars. The option also works with `--dry-run`
and `--force`. For example:

```bash
~/vRMS/bin/python -m Utils.StarPipeline.CompactLightCurves --star "Caph"
```

Use
`--force` (or `-f`) to rebuild each star/year that has raw sessions, ignoring
the threshold and any existing manifest, including an older format. Combine
it with `--dry-run` to preview the number of source files. Rebuilds atomically
replace the manifest and retain superseded chunks and sidecars so concurrent
queries using the previous manifest can finish; these files consume disk space
but are not read by new queries. Star/years without raw sessions are untouched.
The command is suitable for periodic scheduling; repeated runs without
`--force` are idempotent when there are no new source sessions.

## Reconstructed query observations

`Query.loadObservationFile` parses the filename, loads the 11-column array,
and converts it to a structured array with these fields:

| Field | Source or conversion | Query dtype |
|---|---|---|
| `station` | Filename station field | Unicode, length 6 |
| `jd` | Session timestamp converted to JD plus column 0 / 10000 | `float64` |
| `obs_mag` | Filename catalogue magnitude plus column 1 / 100 | `float32` |
| `cat_mag` | Filename catalogue magnitude / 1e6 | `float32` |
| `pixel_scale` | Filename scale / 1000 | `float32` |
| `level` | Column 2 | `int32` |
| `amplitude` | Column 3 | `int32` |
| `fwhm` | Column 4 / 100 | `float32` |
| `background` | Column 5 | `int32` |
| `snr` | Column 6 / 100 | `float32` |
| `saturated_count` | Column 7 | `int32` |
| `star_count` | Column 8 | `int16` |
| `xi`, `eta` | Columns 9 and 10, in arcseconds | `float32` |
| `ra_cat`, `dec_cat` | Filename coordinates / 1e6, in degrees | `float32` |
| `ra_obs`, `dec_obs` | Reconstructed by inverse gnomonic projection from catalogue coordinates and Xi/Eta | `float32` |

A one-dimensional 11-value array is accepted and reshaped to one row. Other
array shapes raise `ValueError`.

## Grouping observations for analysis

The query layer builds an in-memory frame mapping with the structure:

```python
frame_dict[jd][station][star_name] = observation_data
```

The innermost observation data contains catalogue and observed magnitudes,
residual, measurement/quality values, Xi/Eta, and catalogue/observed
coordinates. References are loaded only for stations where the target has
observations. The mapping is a transient cache on the `Query` object; it is
not written to JSON or a separate archive.

## Authoritative and derived data

The worker-generated star/station/session `.npy` files and the metadata encoded
in their filenames are the persistent source used by the current query reader.
Structured observation arrays, frame mappings, reference selections,
differential light curves, phase folds, and plots are derived at runtime.
Plots are saved as image files when requested. This implementation does not
write persistent query JSON or per-query `.tar.bz2` bundles.

The separate `Cache.py` workflow downloads full GMN session archives and
creates minimal `.tar.bz2` inputs for processing. Those cache archives are
consumed by the worker; they are not the star-centric `.npy` observation
format.

## Implementation constraints

- The current filename has nine fields, with station ID first and schema
  second, and the array has 11 columns. The reader also supports legacy
  unversioned and temporary schema-first filenames.
- Star and station directory names are part of the lookup path.
- The station field in the query structured dtype is limited to six Unicode
  characters.
- The writer's integer encoding may lose precision. It checks the signed
  16-bit range and stores the whole file as signed `int32` when any value
  exceeds it; format changes should preserve the schema/dtype match.

For query behavior and return values, see
[`API specification.md`](API%20specification.md).

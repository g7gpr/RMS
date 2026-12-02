"""Put schema versions after the station ID in archived light-curve filenames.

Run without ``--apply`` to inspect the proposed migration first. Legacy files
are assumed to use schema ``000``; ``--detect-dtype`` loads each file to choose
schema ``000`` (int16) or ``001`` (int32).
"""

import argparse
import os
from pathlib import Path

import numpy as np
from tqdm import tqdm


DEFAULT_ROOT = "/archive/lightcurves/data/stars"
SUPPORTED_DTYPES = {
    np.dtype(np.int16): "000",
    np.dtype(np.int32): "001",
}


def _schema_for_file(path):
    """Return the schema version matching an observation file's array dtype."""
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.ndim == 1:
        valid_shape = data.shape[0] == 11
    else:
        valid_shape = data.ndim == 2 and data.shape[1] == 11
    if not valid_shape:
        raise ValueError(f"expected an 11-column observation array, got shape {data.shape}")

    try:
        return SUPPORTED_DTYPES[data.dtype]
    except KeyError as exc:
        raise ValueError(f"unsupported observation dtype {data.dtype}") from exc


def _target_path(path, schema=None):
    """Build a station-first, schema-second destination for a legacy or versioned name."""
    parts = path.stem.split("_")
    if len(parts) == 9:
        if parts[1] in {"000", "001"}:
            station = parts[0]
            existing_schema = parts[1]
            metadata = parts[2:]
        elif parts[0] in {"000", "001"}:
            existing_schema = parts[0]
            station = parts[1]
            metadata = parts[2:]
        else:
            raise ValueError("unsupported schema version in filename")
        if schema is None:
            schema = existing_schema
    elif len(parts) != 8:
        raise ValueError(f"unexpected filename format ({len(parts)} fields)")
    else:
        station = parts[0]
        metadata = parts[1:]
        if schema is None:
            schema = "000"

    return path.with_name(f"{station}_{schema}_{'_'.join(metadata)}{path.suffix}")


def plan_migration(root, detect_dtype=False):
    """Inspect files under root and return rename operations and any problems."""
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"Light-curve root is not a directory: {root}")

    operations = []
    errors = []
    destinations = set()

    for path in tqdm(list(root.rglob("*.npy")), desc="Scanning light-curve files", unit="file"):
        if path.is_symlink():
            errors.append(f"{path}: refusing to migrate a symbolic link")
            continue

        try:
            schema = _schema_for_file(path) if detect_dtype else None
            target = _target_path(path, schema)
        except (OSError, ValueError, EOFError) as exc:
            errors.append(f"{path}: {exc}")
            continue

        if target == path:
            continue
        if target in destinations:
            errors.append(f"{path}: multiple files would map to {target}")
            continue
        destinations.add(target)

        if target.exists():
            errors.append(f"{path}: destination already exists: {target}")
            continue

        operations.append((path, target))

    return operations, errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default=DEFAULT_ROOT,
        help=f"Root directory to migrate (default: {DEFAULT_ROOT}).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Perform the renames; without this option, only report the plan.",
    )
    parser.add_argument(
        "--detect-dtype",
        action="store_true",
        help="Load each file and select schema 000 for int16 or 001 for int32 (default: assume 000).",
    )
    args = parser.parse_args(argv)

    operations, errors = plan_migration(args.root, detect_dtype=args.detect_dtype)
    action = "Renaming" if args.apply else "Would rename"
    print(f"{action} {len(operations)} file(s) under {args.root}")

    for source, target in operations[:20]:
        print(f"  {source} -> {target}")
    if len(operations) > 20:
        print(f"  ... and {len(operations) - 20} more")

    if errors:
        print(f"Found {len(errors)} problem(s); no files were renamed.")
        for error in errors[:50]:
            print(f"ERROR: {error}")
        if len(errors) > 50:
            print(f"... and {len(errors) - 50} more problem(s)")
        return 1

    if not args.apply:
        print("Dry run only. Re-run with --apply to perform this migration.")
        return 0

    renamed = 0
    for source, target in operations:
        if target.exists():
            print(f"ERROR: destination appeared during migration; stopping: {target}")
            return 1
        try:
            os.rename(source, target)
        except OSError as exc:
            print(f"ERROR: could not rename {source} to {target}: {exc}")
            return 1
        renamed += 1

    print(f"Renamed {renamed} file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

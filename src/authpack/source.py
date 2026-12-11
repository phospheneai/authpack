"""Finding the input: a raw class folder, or Parquet files."""

import csv
import os
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from authpack import media
from authpack.errors import AuthpackError


@dataclass
class RawFile:
    path: str  # relative to the input folder, with forward slashes
    label: int
    label_name: str
    subfolder: str  # folders below the class folder
    ext: str
    size: int
    mtime_ns: int


@dataclass
class RawFolder:
    root: Path
    files: list = field(default_factory=list)  # RawFile, sorted by path
    skipped: dict = field(default_factory=dict)  # path -> why it was left out
    empty: list = field(default_factory=list)  # paths of empty media files
    modality: str = ""
    csv_rows: dict = field(default_factory=dict)  # path -> metadata
    warnings: list = field(default_factory=list)


def parse_classes(classes) -> tuple:
    """Class names in label order, from "a,b,c" or a list. There is no default."""
    if not classes:
        raise AuthpackError(
            "class names are needed, in label order: --classes cat,dog,bird "
            '(in Python, classes="cat,dog,bird")'
        )
    if isinstance(classes, str):
        classes = classes.split(",")
    names = tuple(c.strip().lower() for c in classes if c.strip())
    if not names or len(set(names)) != len(names):
        raise AuthpackError(f"class names must be non-empty and different: {classes!r}")
    return names


def _walk(root: Path):
    """Every file below root. Hidden files and folders are ignored; symlinks are followed."""
    for directory, dirs, files in os.walk(root, followlinks=True):
        parents = {os.path.realpath(directory)}
        parents |= {os.path.realpath(p) for p in Path(directory).parents if p.is_relative_to(root)}
        dirs[:] = sorted(
            d
            for d in dirs
            if not d.startswith(".") and os.path.realpath(os.path.join(directory, d)) not in parents
        )
        for name in sorted(files):
            if not name.startswith("."):
                yield Path(directory, name)


def _normalized(path: str) -> str:
    return unicodedata.normalize("NFC", path)


def read_csv(path: Path) -> dict:
    """Metadata by relative path. Empty cells are left out."""
    if not path.is_file():
        raise AuthpackError(f"CSV not found: {path}")
    rows = {}
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if "path" not in (reader.fieldnames or []):
                raise AuthpackError(f"{path} needs a 'path' column, relative to the input folder")
            for row in reader:
                key = (row.pop("path") or "").strip().replace("\\", "/")
                key = _normalized(os.path.normpath(key).replace(os.sep, "/"))
                if key == ".":
                    continue
                if key in rows:
                    raise AuthpackError(f"{path} lists {key!r} more than once")
                rows[key] = {k: v for k, v in row.items() if k and v not in (None, "")}
    except UnicodeDecodeError as err:
        raise AuthpackError(f"{path} is not UTF-8. Save it as 'CSV UTF-8' and try again.") from err
    except csv.Error as err:
        raise AuthpackError(f"cannot read {path}: {err}") from err
    return rows


def scan_folder(root, classes, modality=None, csv_path=None) -> RawFolder:
    """List the media files under root. The first folder below root is the class."""
    root = Path(root)
    if not root.is_dir():
        raise AuthpackError(f"input folder not found: {root}")
    if modality and modality not in media.MODALITIES:
        raise AuthpackError(f"modality must be one of {', '.join(media.MODALITIES)}: {modality!r}")
    result = RawFolder(root=root)
    unknown, found = set(), {}
    for path in _walk(root):
        relative = path.relative_to(root).as_posix()
        parts = relative.split("/")
        ext = media.extension(relative)
        if ext not in media.EXTENSION_MODALITY:
            result.skipped[relative] = "unsupported file type"
            continue
        if len(parts) == 1:
            result.skipped[relative] = "not inside a class folder"
            continue
        name = parts[0].lower()
        if name not in classes:
            unknown.add(parts[0])
            continue
        try:
            stat = path.stat()
        except OSError as err:
            result.skipped[relative] = f"cannot be read: {err}"
            continue
        if stat.st_size == 0:
            result.empty.append(relative)
            continue
        kind = media.detect_modality(relative, path)
        found.setdefault(kind, relative)
        result.files.append(
            RawFile(
                path=relative,
                label=classes.index(name),
                label_name=name,
                subfolder="/".join(parts[1:-1]),
                ext=ext,
                size=stat.st_size,
                mtime_ns=stat.st_mtime_ns,
            )
        )
    if unknown:
        raise AuthpackError(
            f"unknown class folder(s): {', '.join(sorted(unknown))}. "
            f"Expected {', '.join(classes)} (set the class names with --classes)."
        )
    if modality and set(found) - {modality}:
        other = min(set(found) - {modality})
        raise AuthpackError(f"expected only {modality}, but found {other}: {found[other]}")
    if len(found) > 1:
        examples = ", ".join(f"{kind} ({path})" for kind, path in sorted(found.items()))
        raise AuthpackError(f"one conversion takes one type, but this input mixes: {examples}")
    if not result.files:
        raise AuthpackError(f"no media files in the class folders of {root}")
    result.modality = next(iter(found))
    result.files.sort(key=lambda f: f.path)

    if csv_path:
        rows = read_csv(Path(csv_path))
        known = {f.path: f for f in result.files}
        names = {_normalized(path): path for path in known}
        unmatched = [key for key in rows if key not in names]
        result.csv_rows = {names[key]: row for key, row in rows.items() if key in names}
        if unmatched:
            result.warnings.append(
                f"{len(unmatched)} CSV row(s) match no file, for example {unmatched[0]!r}"
            )
        missing = sum(1 for f in result.files if f.path not in result.csv_rows)
        if missing:
            result.warnings.append(f"{missing} file(s) have no CSV row")
        disagree = [
            key
            for key, row in result.csv_rows.items()
            if key in known and str(row.get("label", "")).lower() not in ("", known[key].label_name)
        ]
        if disagree:
            result.warnings.append(
                f"{len(disagree)} CSV label(s) differ from the folder, which wins, "
                f"for example {disagree[0]!r}"
            )
    return result

"""Report what a conversion would find, without writing anything."""

import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from authpack import media, source
from authpack.convert import DEFAULT_CLASSES
from authpack.worker import differs


@dataclass
class ScanReport:
    modality: str
    counts: dict  # class name -> readable files
    bad: dict = field(default_factory=dict)  # path -> error
    skipped: dict = field(default_factory=dict)  # path -> reason
    warnings: list = field(default_factory=list)


def scan(input, *, csv=None, classes=None, modality: str | None = None) -> ScanReport:
    """List class counts and problem files in a raw class folder."""
    names = source.parse_classes(classes or DEFAULT_CLASSES)
    folder = source.scan_folder(Path(input), names, modality, csv)

    def check(file):
        try:
            return file, media.probe(folder.root / file.path, folder.modality), None
        except Exception as err:
            return file, None, f"{type(err).__name__}: {err}"

    counts = Counter({name: 0 for name in names})
    bad = {path: "empty file" for path in folder.empty}
    conflicts = []
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for file, info, error in pool.map(check, folder.files):
            if error:
                bad[file.path] = error
                continue
            counts[file.label_name] += 1
            row = folder.csv_rows.get(file.path, {})
            conflicts += [
                f"{file.path}: CSV {key}={row[key]}, file says {value}"
                for key, value in info.items()
                if key in row and differs(row[key], value)
            ]
    warnings = list(folder.warnings)
    if conflicts:
        warnings.append(
            f"{len(conflicts)} CSV value(s) differ from the file, which wins, e.g. {conflicts[0]}"
        )
    return ScanReport(folder.modality, dict(counts), bad, folder.skipped, warnings)

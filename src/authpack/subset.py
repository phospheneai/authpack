"""Copy chosen rows of a finished dataset, unchanged, into a new shuffled dataset."""

import bisect
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from authpack import metadata, writers
from authpack.convert import FORMATS, _Input, execute, parse_size
from authpack.errors import AuthpackError
from authpack.merge import load_dataset
from authpack.verify import VerifyReport, verify

SHOWN = 5


@dataclass
class SubsetResult:
    output: Path
    samples: int
    modality: str
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    already_complete: bool = False
    report: VerifyReport | None = None


def _wanted(rows) -> tuple:
    """(positions, ids) from a rows file or a list. A whole number is a position, else an id."""
    if isinstance(rows, (str, Path)):
        path = Path(rows)
        if not path.is_file():
            raise AuthpackError(f"rows file not found: {path}")
        values = path.read_text(encoding="utf-8-sig").splitlines()
    else:
        values = list(rows)
    positions, ids = set(), set()
    for value in values:
        if isinstance(value, bool):
            raise AuthpackError(f"not a row: {value!r}")
        if isinstance(value, int):
            positions.add(value)
            continue
        text = str(value).split("#")[0].strip().split(",")[0].strip()
        if not text or text in ("mds_index", "id"):  # blank, or a header line
            continue
        if text.isdigit():
            positions.add(int(text))
        else:
            ids.add(text)
    return positions, ids


def _locations(path: Path, fmt: str) -> dict:
    """Shard name -> where its rows start: (first position, row group starts or None)."""
    if fmt == "mds":
        index = json.loads((path / "index.json").read_text(encoding="utf-8"))
        found, start = {}, 0
        for shard in index["shards"]:
            found[shard["raw_data"]["basename"]] = (start, None)
            start += shard["samples"]
        return found
    import pyarrow.parquet as pq

    found, start = {}, 0
    for file in sorted(path.glob("part-*.parquet")):
        info = pq.read_metadata(file)
        groups, first = [], 0
        for group in range(info.num_row_groups):
            groups.append(first)
            first += info.row_group(group).num_rows
        found[file.name] = (start, groups)
        start += first
    return found


def subset(
    dataset,
    output,
    *,
    rows,
    to: str = "mds",
    shard_size=None,
    stratify: bool = False,
    resume: bool = False,
    workers: int | None = None,
    reserve_memory=None,
    progress=None,
) -> SubsetResult:
    """Copy the chosen rows of a finished dataset into a new, shuffled dataset, then verify it.

    rows is a file with one position (mds_index) or id per line, or a list of them. The rows
    are copied unchanged; the new dataset gets its own metadata file, whose source column
    still names each row's original source.
    """
    path, out = Path(dataset), Path(output)
    if not path.is_dir():
        raise AuthpackError(f"dataset not found: {path}")
    inside, outside = out.resolve(), path.resolve()
    if inside == outside or outside in inside.parents or inside in outside.parents:
        raise AuthpackError("the dataset and the output must not contain each other")
    if to not in FORMATS:
        raise AuthpackError(f"output format must be mds or parquet: {to!r}")
    if workers is not None and workers < 1:
        raise AuthpackError("workers must be at least 1")
    if reserve_memory is not None:
        reserve_memory = parse_size(reserve_memory, minimum=0)
    found = load_dataset(path)
    info, fmt = found.info, found.info["format"]
    pair = info.get("layout") == writers.PAIR
    columns = ["mds_index", "shard", "source", "id", "label", "label_name", "bytes"]
    if pair:
        columns += ["pair_source", "pair_bytes"]
    try:
        table = metadata.read(path, columns)
    except Exception as err:
        raise AuthpackError(f"cannot read {path / metadata.FILE}: {err}") from err
    if table is None:
        raise AuthpackError(
            f"{path} has no {metadata.FILE} (made by an older authpack); run "
            f"'authpack describe {path}' first"
        )
    listed = [
        dict(zip(columns, values, strict=True))
        for values in zip(*(table[c].to_pylist() for c in columns), strict=True)
        if values[0] is not None
    ]
    by_position = {row["mds_index"]: row for row in listed}
    by_id = {}
    for row in listed:
        by_id.setdefault(row["id"], []).append(row["mds_index"])

    positions, ids = _wanted(rows)
    unknown = sorted(map(str, (p for p in positions if p not in by_position)))
    unknown += sorted(i for i in ids if i not in by_id)
    if unknown:
        raise AuthpackError(
            f"{len(unknown)} row(s) are not in {path}, e.g. {', '.join(unknown[:SHOWN])}"
        )
    chosen = set(positions)
    for ident in ids:
        chosen.update(by_id[ident])
    if not chosen:
        raise AuthpackError("no rows chosen: the rows list is empty")

    try:
        where = _locations(path, fmt)
    except (OSError, ValueError, KeyError) as err:
        raise AuthpackError(f"{path} is damaged: {err}") from err
    items = {}
    for position in sorted(chosen):
        row = by_position[position]
        start, groups = where[row["shard"]]
        key = f"{position:012d}"
        item = {
            "path": key,
            "position": position,
            "shard": row["shard"],
            "size": (row["bytes"] or 0) + (row.get("pair_bytes") or 0),
            "label": row["label"],
            "label_name": row["label_name"],
            "subfolder": "",
            "source": row["source"],
            "pair_source": row.get("pair_source"),
        }
        if groups is None:
            item["shard_row"] = position - start
        else:
            offset = position - start
            group = bisect.bisect_right(groups, offset) - 1
            item["row_group"], item["group_row"] = group, offset - groups[group]
        items[key] = item

    stamps = {
        file.relative_to(path).as_posix(): [file.stat().st_size, file.stat().st_mtime_ns]
        for file in [metadata.find(path), *(file for file, _ in found.files)]
    }
    data = _Input(
        kind="dataset",
        root=path.resolve(),
        modality=info["modality"],
        classes=tuple(info["classes"]),
        items=items,
        stamps=stamps,
        metadata=hashlib.sha256(json.dumps(sorted(chosen)).encode()).hexdigest(),
        expected=len(items),
        layout=info.get("layout", writers.SINGLE),
        pair_classes=tuple(info.get("pair_classes", ())),
        task={"source_format": fmt},
    )
    result = execute(
        data,
        out,
        to=to,
        shard_size=shard_size,
        stratify=stratify,
        pair=False,
        resume=resume,
        workers=workers,
        reserve_memory=reserve_memory,
        max_errors=0,  # the rows were valid once; any failure means damage
        progress=progress,
        settings={"stratify": True} if stratify else {},
    )
    report = verify(out)
    if not report.ok:
        raise AuthpackError(
            f"the subset in {out} failed verification: {'; '.join(report.problems[:SHOWN])}"
        )
    return SubsetResult(
        out,
        result.samples,
        result.modality,
        result.errors,
        result.warnings,
        result.already_complete,
        report,
    )

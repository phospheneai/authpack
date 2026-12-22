"""Check a finished MDS or Parquet dataset."""

import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from authpack import metadata, source, writers
from authpack.errors import AuthpackError

SHOWN = 5  # examples given in a summary problem


@dataclass
class VerifyReport:
    samples: int
    counts: dict  # class name -> samples
    problems: list = field(default_factory=list)
    checked_against_source: int = 0  # rows whose label was compared with the source
    # source rows that convert left out (broken, empty or unsupported files...) and listed in
    # the metadata file with the reason. Expected, so not a problem; see _errors.jsonl.
    left_out: int = 0

    @property
    def ok(self) -> bool:
        return not self.problems


def _mds_samples(out: Path, problems: list):
    from streaming.base.format import reader_from_json

    try:
        shards = json.loads((out / "index.json").read_text())["shards"]
        names = [shard["raw_data"]["basename"] for shard in shards]
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise AuthpackError(f"{out / 'index.json'} is damaged: {err}") from err
    position = 0
    for name, shard in zip(names, shards, strict=True):
        try:
            path = writers.raw_shard_path(out, shard)
            if path.stat().st_size != shard["raw_data"]["bytes"]:
                raise ValueError("wrong file size")
            reader = reader_from_json(str(out), None, shard)
            reader.validate(allow_unsafe_types=False)
            for i in range(shard["samples"]):
                yield f"{name}:{i}", position + i, reader.get_item(i)
        except Exception as err:
            problems.append(f"{name}: {type(err).__name__}: {err}")
        position += shard.get("samples", 0)


def _parquet_samples(files: list, problems: list):
    import pyarrow.parquet as pq

    position = 0
    for file in files:
        try:
            rows = pq.read_metadata(file).num_rows
        except Exception as err:
            problems.append(f"{file.name}: {type(err).__name__}: {err}")
            continue
        try:
            number = 0
            with pq.ParquetFile(file) as parquet:
                for group in range(parquet.num_row_groups):
                    for row in parquet.read_row_group(group).to_pylist():
                        for key in ("meta", "pair_meta"):
                            if key in row:
                                row[key] = json.loads(row[key])
                        yield f"{file.name}:{number}", position + number, row
                        number += 1
        except Exception as err:
            problems.append(f"{file.name}: {type(err).__name__}: {err}")
        position += rows


def _expected_rows(out: Path, problems: list) -> tuple:
    """(position -> (id, sha256, label), sources of the rows left out) from the metadata file.

    (None, None) when there is no metadata file.
    """
    columns = ["mds_index", "id", "sha256", "label", "source"]
    try:
        table = metadata.read(out, columns)
    except Exception as err:
        problems.append(f"{metadata.FILE}: {type(err).__name__}: {err}")
        return {}, []
    if table is None:
        return None, None
    rows, left_out = {}, []
    values = zip(*(table[c].to_pylist() for c in columns), strict=True)
    for index, ident, sha, label, source_name in values:
        if index is None:
            left_out.append(source_name)
            continue
        if index in rows:
            problems.append(f"{metadata.FILE}: position {index} is listed twice")
        rows[index] = (ident, sha, label)
    return rows, left_out


def _check_row(where: str, row: dict, side: str, classes, names: dict, problems: list) -> None:
    name, label = row[side + "label_name"], row[side + "label"]
    if hashlib.sha256(row[side + "data"]).hexdigest() != row[side + "sha256"]:
        problems.append(f"{where}: {side}data does not match its sha256")
    if classes:
        if name not in classes or classes.index(name) != label:
            problems.append(f"{where}: {side}label {label}={name} does not match {classes}")
    elif names.setdefault(label, name) != name:
        problems.append(f"{where}: label {label} means both {names[label]} and {name}")
    if not isinstance(row[side + "meta"], dict):
        problems.append(f"{where}: {side}meta is not a JSON object")


def verify(
    output, *, source_file=None, key: str = "path", label_column: str = "label"
) -> VerifyReport:
    """Check hashes, labels, metadata, ids and the sample count of a dataset.

    When the dataset has a metadata file, every listed position is compared with the row the
    data actually holds. With source_file (a CSV, or a Parquet file, folder or hf:// location),
    each row's label is also compared with the source row that has the same key: "path" matches
    the source column of the metadata, any other name a column of the same name.
    """
    out = Path(output)
    state, complete = out / ".authpack", None
    if state.exists():
        if not (state / "complete.json").exists():
            raise AuthpackError(f"{out} is an unfinished conversion")
        complete = json.loads((state / "complete.json").read_text())
        writers.check_format(complete, out)
    problems = []
    files = sorted(out.glob("*.parquet")) if out.is_dir() else [out]
    if state.exists():
        files = [f for f in files if not f.name.startswith(("_", "."))]
    if (out / "index.json").exists():
        samples = _mds_samples(out, problems)
    elif files and all(f.is_file() and f.suffix.lower() == ".parquet" for f in files):
        samples = _parquet_samples(files, problems)
    else:
        raise AuthpackError(f"no MDS or Parquet dataset at {out}")

    expected, left_out = _expected_rows(out, problems) if out.is_dir() else (None, None)
    if source_file is not None and expected is None:
        raise AuthpackError(f"checking against a source needs {metadata.FILE} in {out}")
    pair = (complete or {}).get("layout") == writers.PAIR
    sides = ("", "pair_") if pair else ("",)
    classes = complete["classes"] if complete else None
    seen, names, counts, total = {}, {}, Counter(), 0
    for where, position, row in samples:
        total += 1
        needed = {"id", "sha256", "data", "label", "label_name", "meta"}
        if pair:
            needed |= {f"pair_{c}" for c in needed}
        missing = needed - set(row)
        if missing or any(not isinstance(row.get(side + "data"), bytes) for side in sides):
            problems.append(f"{where}: missing {', '.join(sorted(missing)) or 'data'}")
            continue
        for side in sides:
            counts[row[side + "label_name"]] += 1
            _check_row(where, row, side, classes, names, problems)
        if expected is not None:
            listed = expected.pop(position, None)
            actual = (row["id"], row["sha256"], int(row["label"]))
            if listed is None:
                problems.append(f"{where}: position {position} is not in {metadata.FILE}")
            elif listed != actual:
                problems.append(
                    f"{where}: {metadata.FILE} says {listed} at {position}, data has {actual}"
                )
        # an id comes from the path and contents, so a merged dataset can hold it twice
        if seen.setdefault(row["id"], row["sha256"]) != row["sha256"]:
            problems.append(f"{where}: id {row['id']} is used by two different files")
    if expected:
        extra = sorted(expected)
        problems.append(
            f"{metadata.FILE} lists {len(extra)} position(s) the data doesn't have, e.g. {extra[0]}"
        )
    if complete and total != complete["samples"]:
        problems.append(f"expected {complete['samples']} samples, read {total}")
    if complete and left_out is not None:
        # what convert reported as bad must be what the metadata lists as left out
        listed = set(left_out)
        unlisted = [e["path"] for e in complete.get("errors", []) if e["path"] not in listed]
        if unlisted:
            problems.append(
                f"{len(unlisted)} bad file(s) reported by convert are not listed as left out in "
                f"{metadata.FILE}, e.g. {', '.join(unlisted[:SHOWN])}"
            )
    checked = 0
    if source_file is not None:
        checked = _check_source(out, source_file, key, label_column, pair, problems)
    return VerifyReport(total, dict(counts), problems, checked, len(left_out or []))


def _source_labels(location, key: str, label_column: str) -> dict:
    """Key -> set of label values, from a CSV or Parquet source."""
    text = str(location)
    if not source.is_remote(text) and text.lower().endswith((".csv", ".tsv")):
        path = Path(text)
        if not path.is_file():
            raise AuthpackError(f"source not found: {path}")
        labels = {}
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f, delimiter="\t" if text.lower().endswith(".tsv") else ",")
            for column in (key, label_column):
                if column not in (reader.fieldnames or []):
                    raise AuthpackError(f"{path} has no column {column!r}")
            for row in reader:
                name = (row[key] or "").strip()
                if key == "path":
                    name = source.normalized_path(name)
                labels.setdefault(name, set()).add(row[label_column])
        return labels
    folder, files = source.parquet_files(location)
    if not files:
        raise AuthpackError(f"source not found: {location}")
    labels = {}
    for name, _ in files:
        with source.open_parquet(folder, name) as parquet:
            for column in (key, label_column):
                if column not in parquet.schema_arrow.names:
                    raise AuthpackError(f"{name} has no column {column!r}")
            for batch in parquet.iter_batches(columns=[key, label_column]):
                pairs = zip(*(batch.column(i).to_pylist() for i in (0, 1)), strict=True)
                for ident, label in pairs:
                    labels.setdefault(str(ident), set()).add(label)
    return labels


def _same_label(given, label, name) -> bool:
    if given is None:
        return False
    if isinstance(given, str) and given.strip().lower() == name:
        return True
    try:
        return int(given) == label and str(int(given)) == str(given).strip()
    except (TypeError, ValueError):
        return False


def _check_source(
    out: Path, location, key: str, label_column: str, pair: bool, problems: list
) -> int:
    table = metadata.read(out)
    sides = ("", "pair_") if pair else ("",)
    wanted = {}
    for side in sides:
        column = side + ("source" if key == "path" else key)
        if side + f"meta_{key}" in table.column_names:
            column = side + f"meta_{key}"  # the source's own column, renamed beside authpack's
        if column not in table.column_names:
            raise AuthpackError(
                f"{metadata.FILE} has no column {column!r} to match the source by; "
                "choose --source-key from its columns"
            )
        wanted[side] = column
    labels = _source_labels(location, key, label_column)
    used, checked, wrong, absent, left_out = set(), 0, [], [], set()
    for side, column in wanted.items():
        rows = zip(
            table[column].to_pylist(),
            table[side + "label"].to_pylist(),
            table[side + "label_name"].to_pylist(),
            strict=True,
        )
        for (ident, label, name), index in zip(rows, table["mds_index"].to_pylist(), strict=True):
            if ident is not None and index is None:
                left_out.add(str(ident))  # not in the data, so its label isn't compared
                continue
            if ident is None or label is None:
                continue
            ident = str(ident)
            if ident not in labels:
                absent.append(ident)
                continue
            used.add(ident)
            checked += 1
            if not all(_same_label(given, label, name) for given in labels[ident]):
                given = ", ".join(sorted(map(str, labels[ident])))
                wrong.append(f"{ident}: {label}={name} in the dataset, {given} in the source")
    problems.extend(f"label differs: {line}" for line in wrong)
    if absent:
        examples = ", ".join(absent[:SHOWN])
        problems.append(
            f"{len(absent)} row(s) have no source row with the same {key}, e.g. {examples}"
        )
    # rows left out at conversion are counted in VerifyReport.left_out, not reported here
    unused = [ident for ident in labels if ident not in used and ident not in left_out]
    if unused:
        examples = ", ".join(unused[:SHOWN])
        problems.append(f"{len(unused)} source row(s) are not in the dataset, e.g. {examples}")
    return checked

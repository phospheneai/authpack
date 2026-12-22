"""The code that runs in a worker process: convert one part."""

import datetime
import decimal
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

from authpack import media, metadata, source, writers


def sample_id(relative: str, sha256: str) -> str:
    return hashlib.sha256(f"{relative}\0{sha256}".encode()).hexdigest()[:32]


def differs(given: str, actual) -> bool:
    try:
        return abs(float(given) - float(actual)) > 0.01
    except (TypeError, ValueError):
        return given.lower() != str(actual).lower()


def _raw_file(root: Path, item: dict, modality: str, conflicts: list, full: bool = True) -> dict:
    """One file of a raw folder as sample columns. Raises if it can't be read."""
    relative = item["path"]
    data = (root / relative).read_bytes()
    info = media.probe(data, modality, full=full)
    extra = item["meta"]
    for key, value in info.items():
        if key in extra and differs(extra[key], value):
            conflicts.append(f"{relative}: CSV {key}={extra[key]}, file says {value}")
    sha256 = hashlib.sha256(data).hexdigest()
    return {
        "id": sample_id(relative, sha256),
        "sha256": sha256,
        "data": data,
        "ext": item["ext"],
        "modality": modality,
        "label": item["label"],
        "label_name": item["label_name"],
        "meta": {**extra, **info, "subfolder": item["subfolder"]},
    }


def _raw_samples(task: dict, mark, errors: list, conflicts: list):
    root = Path(task["root"])
    for item in task["items"]:
        relative = item["path"]
        pair = item.get("pair")
        if relative in task["skip"]:
            errors.append({"path": relative, "error": "crashed the worker process"})
            continue
        mark(relative)
        try:
            full = task.get("check", "full") == "full"
            sample = _raw_file(root, item, task["modality"], conflicts, full)
            if pair:
                try:
                    second = _raw_file(root, pair, task["modality"], conflicts, full)
                except MemoryError:
                    raise
                except Exception as err:
                    raise ValueError(f"{pair['path']}: {type(err).__name__}: {err}") from err
                sample.update({f"pair_{key}": value for key, value in second.items()})
                del sample["pair_modality"]
        except MemoryError:
            raise
        except Exception as err:
            errors.append({"path": relative, "error": f"{type(err).__name__}: {err}"})
            continue
        yield relative, (pair or {}).get("path"), sample


def _plain(value):
    """A Parquet value as something JSON can hold; None for binary data."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if isinstance(value, (bytes, bytearray)):
        return None
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, datetime.timedelta):
        return value.total_seconds()
    if isinstance(value, decimal.Decimal):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return str(value)


def file_bytes(value) -> tuple:
    """(bytes, file name or None) from a data cell: bytes, or a {bytes, path} struct."""
    name = None
    if isinstance(value, dict):
        name, value = value.get("path"), value.get("bytes")
    if not isinstance(value, (bytes, bytearray)) or not value:
        raise ValueError("no data in this row")
    return bytes(value), name


def file_type(data: bytes, name) -> tuple:
    """(extension, modality) from the file name if it has a known one, else from the bytes."""
    ext = media.extension(name) if name else ""
    if ext in media.EXTENSION_MODALITY:
        return ext, media.detect_modality(name, data)
    return media.sniff(data)


def label_of(value, classes) -> tuple:
    """(label, label name) from a class name or a label number."""
    if isinstance(value, str) and value.strip().lower() in classes:
        name = value.strip().lower()
        return classes.index(name), name
    if isinstance(value, bool) or value is None:
        raise ValueError(f"label {value!r} is not one of {', '.join(classes)}")
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = None
    if number is None or number != value and str(number) != str(value).strip():
        raise ValueError(f"label {value!r} is not one of {', '.join(classes)}")
    if not 0 <= number < len(classes):
        raise ValueError(f"label {number} is outside 0..{len(classes) - 1}")
    return number, classes[number]


def _file_columns(data: bytes, name, task: dict) -> dict:
    """The sample columns for one file of a Parquet row, except the label."""
    ext, kind = file_type(data, name)
    if kind != task["modality"]:
        raise ValueError(f"expected {task['modality']}, found {kind}")
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "data": data,
        "ext": ext,
        "info": media.probe(data, kind, full=task.get("check", "full") == "full"),
    }


def _mapped(row: dict, task: dict, where: str) -> dict:
    """A row of a Parquet file with its own column names, as a sample."""
    columns, classes = task["columns"], tuple(task["classes"])
    first = _file_columns(*file_bytes(row[columns["data"]]), task)
    pairs = columns.get("pair_classes")
    if pairs:
        label_name = pairs[0]
        label = classes.index(label_name)
    else:
        label, label_name = label_of(row[columns["label"]], classes)
    used = {columns["data"], columns["label"], columns.get("pair_data")}
    extra = {key: _plain(value) for key, value in row.items() if key not in used}
    extra = {key: value for key, value in extra.items() if value is not None}
    identity = str(row[columns["id"]]) if columns.get("id") else where
    sample = {
        "id": sample_id(identity, first["sha256"]),
        "sha256": first["sha256"],
        "data": first["data"],
        "ext": first["ext"],
        "modality": task["modality"],
        "label": label,
        "label_name": label_name,
        "meta": {**extra, **first["info"]},
    }
    if pairs:
        try:
            second = _file_columns(*file_bytes(row[columns["pair_data"]]), task)
        except ValueError as err:
            raise ValueError(f"{columns['pair_data']}: {err}") from err
        sample.update(
            pair_id=sample_id(identity + "\0pair", second["sha256"]),
            pair_sha256=second["sha256"],
            pair_data=second["data"],
            pair_ext=second["ext"],
            pair_label=classes.index(pairs[1]),
            pair_label_name=pairs[1],
            pair_meta=second["info"],
        )
    return sample


def _read_group(task: dict, item: dict):
    """One row group as an Arrow table, retried a few times when the file is remote."""
    attempts = 3 if source.is_remote(task["root"]) else 1
    for attempt in range(1, attempts + 1):
        try:
            with source.open_parquet(task["root"], item["file"]) as parquet:
                return parquet.read_row_group(item["row_group"])
        except MemoryError:
            raise
        except Exception:
            if attempt == attempts:
                raise
            time.sleep(2**attempt)


def _row_meta(row: dict, task: dict) -> dict:
    """The plain columns of a row that could not be converted, to keep in the metadata."""
    columns = task.get("columns") or {}
    if not columns:
        return {}
    skip = {columns["data"], columns.get("pair_data")}
    found = {key: _plain(value) for key, value in row.items() if key not in skip}
    return {"meta": {key: value for key, value in found.items() if value is not None}}


def _row_label(table, number: int, task: dict) -> int:
    """The label of one row, for ordering a part by class; -1 if it has none."""
    column = (task.get("columns") or {}).get("label", "label")
    try:
        return label_of(table.column(column)[number].as_py(), tuple(task["classes"]))[0]
    except (ValueError, KeyError, TypeError):
        return -1


def _arrange(order: list, tables: list, task: dict) -> list:
    """Shuffle the rows of a part; with stratify, spread each class evenly through it."""
    rng = random.Random(f"authpack:{task['index']}")
    if not task.get("stratify") or task.get("layout") == writers.PAIR:
        rng.shuffle(order)
        return order
    classes = {}
    for row in order:
        classes.setdefault(_row_label(tables[row[0]], row[1], task), []).append(row)
    ranked = []
    for label in sorted(classes):
        rows = classes[label]
        rng.shuffle(rows)
        ranked += [((i + 0.5) / len(rows), label, row) for i, row in enumerate(rows)]
    ranked.sort(key=lambda r: (r[0], r[1]))
    return [row for _, _, row in ranked]


def _parquet_samples(task: dict, mark, errors: list, known: dict):
    """The rows of every row group of the part, mixed together, as samples."""
    tables, keys, order = [], [], []
    for item in task["items"]:
        key = item["path"]
        rows = [f"{item['file']}:{item['first_row'] + n}" for n in range(item["rows"])]
        if key in task["skip"]:
            errors.extend({"path": r, "error": "crashed the worker process"} for r in rows)
            continue
        mark(key)
        try:
            table = _read_group(task, item)
        except MemoryError:
            raise
        except Exception as err:
            errors.extend({"path": r, "error": f"{type(err).__name__}: {err}"} for r in rows)
            continue
        order += [(len(tables), n, rows[n]) for n in range(table.num_rows)]
        tables.append(table)
        keys.append(key)
    current = None
    for number, row_number, where in _arrange(order, tables, task):
        if keys[number] != current:
            current = keys[number]
            mark(current)  # a crash on this row skips its row group on the next try
        row = tables[number].slice(row_number, 1).to_pylist()[0]
        try:
            sample = _mapped(row, task, where) if task.get("columns") else _checked(row, task)
        except MemoryError:
            raise
        except Exception as err:
            plain = isinstance(err, (TypeError, ValueError, KeyError))
            message = str(err) if plain else f"{type(err).__name__}: {err}"
            errors.append({"path": where, "error": message})
            known[where] = _row_meta(row, task)
            continue
        yield where, where if "pair_data" in sample else None, sample


def _checked(row: dict, task: dict) -> dict:
    """A row written by authpack as a sample. Raises TypeError or ValueError if it isn't valid.

    Columns added to the file after authpack wrote it are kept in meta; meta's own values win.
    """
    layout = task.get("layout", writers.SINGLE)
    sides = ("", "pair_") if layout == writers.PAIR else ("",)
    for side in sides:
        for column in ("id", "sha256", "ext"):
            if not isinstance(row[side + column], str):
                raise TypeError(f"{side + column} is not text")
        data = row[side + "data"]
        if data is None or hashlib.sha256(data).hexdigest() != row[side + "sha256"]:
            raise ValueError(f"{side}data does not match its sha256")
        name = str(row[side + "label_name"]).lower()
        if name not in task["classes"] or task["classes"].index(name) != row[side + "label"]:
            raise ValueError(f"label {row[side + 'label']}={name} not in classes")
        row[side + "label_name"] = name
        row[side + "label"] = int(row[side + "label"])
        meta = row[side + "meta"]
        meta = json.loads(meta or "{}") if isinstance(meta, str) else meta
        if not isinstance(meta, dict):
            raise TypeError(f"{side}meta is not a JSON object")
        row[side + "meta"] = meta
    if not isinstance(row["modality"], str):
        raise TypeError("modality is not text")
    own = writers.columns(layout)
    added = {key: _plain(value) for key, value in row.items() if key not in own}
    added = {key: value for key, value in added.items() if value is not None}
    sample = {column: row[column] for column in own}
    if added:
        sample["meta"] = {**added, **sample["meta"]}
    return sample


def _dataset_samples(task: dict, mark, errors: list):
    """Rows of a finished dataset, copied unchanged (for subset), in the part's order."""
    from streaming.base.format import reader_from_json

    root = Path(task["root"])
    items = [item for item in task["items"] if item["path"] not in task["skip"]]
    for item in task["items"]:
        if item["path"] in task["skip"]:
            errors.append({"path": item["path"], "error": "crashed the worker process"})
    rows = {}
    if task["source_format"] == "mds":
        index = json.loads((root / "index.json").read_text(encoding="utf-8"))
        shards = {shard["raw_data"]["basename"]: shard for shard in index["shards"]}
        readers = {}

        def fetch(item):
            shard = item["shard"]
            if shard not in readers:
                readers[shard] = reader_from_json(str(root), None, shards[shard])
            return dict(readers[shard].get_item(item["shard_row"]))

    else:
        # Parquet reads whole row groups: read each one once, in file order, then write the
        # part in its shuffled order. A part is about one shard, so it fits in memory.
        wanted = {}
        for item in items:
            wanted.setdefault((item["shard"], item["row_group"]), []).append(item)
        for (file, group), members in sorted(wanted.items()):
            mark(members[0]["path"])
            try:
                with source.open_parquet(root, file) as parquet:
                    table = parquet.read_row_group(group)
                for item in members:
                    rows[item["path"]] = table.slice(item["group_row"], 1).to_pylist()[0]
            except MemoryError:
                raise
            except Exception as err:
                for item in members:
                    rows[item["path"]] = err

        def fetch(item):
            row = rows.pop(item["path"])
            if isinstance(row, Exception):
                raise row
            return row

    for item in items:
        mark(item["path"])
        try:
            sample = _checked(fetch(item), task)
        except MemoryError:
            raise
        except Exception as err:
            errors.append({"path": item["path"], "error": f"{type(err).__name__}: {err}"})
            continue
        yield item["source"], item.get("pair_source"), sample


def convert_part(task: dict) -> None:
    """Write one part under a temporary name, rename it, then record that it is done."""
    out = Path(task["out"])
    state = out / ".authpack"
    name = writers.part_name(task["index"], task["to"])
    final, temporary = out / name, out / (name + ".tmp")
    record = state / "done" / f"{task['index']}.json"
    record.unlink(missing_ok=True)
    writers.remove(temporary)
    writers.remove(final)  # left by a run that stopped before recording it as done
    (state / "meta").mkdir(exist_ok=True)

    marker = state / "current" / f"{task['index']}.txt"

    def mark(relative: str) -> None:
        marker.write_text(relative, encoding="utf-8")

    errors, conflicts, samples, records, known = [], [], [], [], {}
    if task["kind"] == "raw":
        rows = _raw_samples(task, mark, errors, conflicts)
    elif task["kind"] == "dataset":
        rows = _dataset_samples(task, mark, errors)
    else:
        rows = _parquet_samples(task, mark, errors, known)

    writer = None
    layout = task.get("layout", writers.SINGLE)
    for where, pair_where, sample in rows:
        if writer is None:  # a part whose files are all bad writes nothing
            writer = writers.PART_WRITERS[task["to"]](
                temporary, task["shard_size"], tuple(task["classes"]), layout
            )
        writer.write(sample)
        samples.append([sample["id"], sample["sha256"]])
        records.append(metadata.sample_record(where, sample, pair_where))
    if writer is not None:
        writer.close()
        os.replace(temporary, final)

    items = {item["path"]: item for item in task["items"]}
    for error in errors:
        item = items.get(error["path"], {})
        fields = {k: item[k] for k in ("label", "label_name", "meta") if k in item}
        fields.update(known.get(error["path"], {}))
        if item.get("pair"):
            pair = item["pair"]
            fields.update(
                pair_source=pair["path"],
                pair_label=pair["label"],
                pair_label_name=pair["label_name"],
                pair_meta=pair["meta"],
            )
        if "source" in item:  # a subset row: name its original source
            fields["pair_source"] = item.get("pair_source")
            records.append(metadata.error_record(item["source"], error["error"], **fields))
        else:
            records.append(metadata.error_record(error["path"], error["error"], **fields))
    metadata.write_part(state / "meta" / f"{task['index']}.parquet", records)

    writers.write_json(
        record,
        {
            "part": name if writer is not None else None,
            "samples": samples,
            "errors": errors,
            "conflicts": conflicts,
        },
    )
    marker.unlink(missing_ok=True)

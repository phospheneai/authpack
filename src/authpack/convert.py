"""Conversion: plan the parts, run them, and finish the dataset."""

import contextlib
import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from authpack import media, metadata, runner, source, writers
from authpack.errors import AuthpackError

FORMATS = ("mds", "parquet")
SHARD_SIZES = {media.IMAGE: 100 << 20, media.AUDIO: 100 << 20, media.VIDEO: 256 << 20}
SEED = 42
WINDOW = 4  # a part of Parquet input holds about this many shards, from several row groups
CHECKS = ("full", "header")


@dataclass
class ConvertResult:
    output: Path
    samples: int
    modality: str
    errors: list = field(default_factory=list)  # {"path": ..., "error": ...}
    warnings: list = field(default_factory=list)
    already_complete: bool = False
    classes: tuple = ()  # in label order


@dataclass
class _Input:
    kind: str  # "raw" or "parquet"
    root: Path
    modality: str
    classes: tuple
    items: dict  # key -> item, including "size" and "path"
    stamps: dict  # input file -> [size, mtime_ns]
    metadata: str = ""  # hash of the CSV metadata
    empty: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    expected: int = 0  # samples we expect, before bad files
    extra: list = field(default_factory=list)  # metadata records for rows no worker sees
    layout: str = writers.SINGLE
    pair_classes: tuple = ()  # with --pair-row: the class of data, then of pair_data
    columns: dict | None = None  # Parquet input with its own column names
    task: dict = field(default_factory=dict)  # more fields for every task


def parse_size(value, minimum: int = 1) -> int:
    """'100mb', '1.5gb' or a number of bytes."""
    if isinstance(value, int):
        number = value
    else:
        match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kmgt]?)i?b?\s*", str(value).lower())
        if not match:
            raise AuthpackError(f"not a size: {value!r} (try 100mb or 1gb)")
        number = int(float(match[1]) * 1024 ** " kmgt".index(match[2] or " "))
    if number < minimum:
        raise AuthpackError(f"size must be positive: {value!r}")
    return number


def _is_parquet_input(location) -> bool:
    if source.is_remote(location):
        return True
    path = Path(location)
    if path.is_file():
        return path.suffix.lower() == ".parquet"
    if not source.parquet_files(path)[1]:
        return False
    # class folders mean a raw folder that happens to hold a Parquet file
    return not any(p.is_dir() and not p.name.startswith(".") for p in path.iterdir())


def _class_of(path: str, classes: tuple) -> dict:
    name = path.split("/")[0].lower()
    return {"label": classes.index(name), "label_name": name} if name in classes else {}


def _read_raw(path: Path, classes, modality, csv, pair_row=None) -> _Input:
    classes = source.parse_classes(classes)
    folder = source.scan_folder(path, classes, modality, csv)
    items = {
        f.path: {
            "path": f.path,
            "size": f.size,
            "label": f.label,
            "label_name": f.label_name,
            "subfolder": f.subfolder,
            "ext": f.ext,
            "meta": folder.csv_rows.get(f.path, {}),
        }
        for f in folder.files
    }
    warnings = list(folder.warnings)
    unsupported = len(folder.skipped)
    if unsupported:
        warnings.append(f"{unsupported} file(s) skipped; run 'authpack scan' to list them")
    extra = [
        metadata.error_record(p, "empty file", **_class_of(p, classes)) for p in folder.empty
    ]
    extra += [
        metadata.error_record(p, why, **_class_of(p, classes)) for p, why in folder.skipped.items()
    ]
    extra += [
        metadata.error_record(p, "no such file", meta=row) for p, row in folder.csv_unmatched.items()
    ]
    rows = json.dumps(folder.csv_rows, sort_keys=True)
    data = _Input(
        kind="raw",
        root=folder.root.resolve(),
        modality=folder.modality,
        classes=classes,
        items=items,
        stamps={f.path: [f.size, f.mtime_ns] for f in folder.files},
        metadata=hashlib.sha256(rows.encode()).hexdigest(),
        empty=folder.empty,
        warnings=warnings,
        expected=len(items),
        extra=extra,
    )
    if pair_row:
        _make_pair_rows(data, pair_row)
    return data


def _make_pair_rows(data: _Input, pair_row) -> None:
    """Join each file of the first class with its same-named file of the second into one item."""
    names = source.parse_classes(pair_row)
    if len(names) != 2 or set(names) != set(data.classes):
        raise AuthpackError(
            f"--pair-row names the class of each column, e.g. {data.classes[0]},"
            f"{data.classes[-1]}: the same two classes as --classes ({', '.join(data.classes)})"
        )
    first, second = names
    rows, unpaired = {}, []
    for group in _groups(data.items, sorted(data.items), True):
        found = {name: [k for k in group if data.items[k]["label_name"] == name] for name in (first, second)}
        if len(found[first]) == 1 and len(found[second]) == 1:
            a, b = data.items[found[first][0]], data.items[found[second][0]]
            rows[a["path"]] = {**a, "size": a["size"] + b["size"], "pair": b}
            continue
        if not found[first] or not found[second]:
            missing = second if found[first] else first
            reason = f"no file with the same name in {missing}"
        else:
            reason = "more than one file with this name in a class"
        for key in group:
            item = data.items[key]
            unpaired.append(
                metadata.error_record(
                    key, reason, label=item["label"], label_name=item["label_name"], meta=item["meta"]
                )
            )
    if not rows:
        raise AuthpackError(f"no pairs found: no file in {first} has a same-named file in {second}")
    if unpaired:
        data.warnings.append(
            f"{len(unpaired)} file(s) have no single partner and are left out, e.g. "
            f"{unpaired[0]['source']}; see the metadata file"
        )
    data.items, data.expected = rows, len(rows)
    data.extra += unpaired
    data.layout, data.pair_classes = writers.PAIR, (first, second)


def _first_file(folder, files: list, column: str) -> tuple:
    """(extension, modality) of the first file in a data column."""
    from authpack.worker import file_bytes, file_type

    for name, _ in files:
        with source.open_parquet(folder, name) as parquet:
            for batch in parquet.iter_batches(batch_size=16, columns=[column]):
                for value in batch.column(0).to_pylist():
                    try:
                        return file_type(*file_bytes(value))
                    except ValueError:
                        continue
    raise AuthpackError(f"no readable file in the column {column!r}; pass --modality")


def _holds_binary(kind) -> bool:
    import pyarrow as pa

    if pa.types.is_binary(kind) or pa.types.is_large_binary(kind):
        return True
    if pa.types.is_struct(kind):
        return any(_holds_binary(kind.field(i).type) for i in range(kind.num_fields))
    if pa.types.is_list(kind) or pa.types.is_large_list(kind):
        return _holds_binary(kind.value_type)
    return False


def _label_mix(data: _Input, column: str) -> None:
    """Give each row group the label most of its rows have, for --stratify."""
    from collections import Counter

    from authpack.worker import label_of

    by_file = {}
    for item in data.items.values():
        by_file.setdefault(item["file"], []).append(item)
    for name, items in by_file.items():
        with source.open_parquet(data.root, name) as parquet:
            for item in items:
                values = parquet.read_row_group(item["row_group"], columns=[column])
                counts = Counter()
                for value in values.column(0).to_pylist():
                    with contextlib.suppress(ValueError):  # a bad label: the worker reports it
                        counts[label_of(value, data.classes)[0]] += 1
                item["label"] = counts.most_common(1)[0][0] if counts else -1
                item["subfolder"] = ""


def _read_parquet(location, classes, modality, columns=None, stratify=False) -> _Input:
    folder, files = source.parquet_files(location)
    if not source.is_remote(location):
        state = Path(location) / ".authpack"
        if state.exists() and not (state / "complete.json").exists():
            raise AuthpackError(f"{location} is an unfinished conversion; finish it first")
    if not files:
        raise AuthpackError(f"no Parquet files in {location}")
    given = source.parse_classes(classes) if classes else None
    items, stamps, found, stored, layouts, expected = {}, {}, set(), set(), set(), 0
    dropped, added = set(), set()
    for name, stamp in files:
        try:
            with source.open_parquet(folder, name) as parquet:
                schema = parquet.schema_arrow
                if columns:
                    wanted = [columns[k] for k in ("data", "label", "id", "pair_data") if columns.get(k)]
                    missing = [c for c in wanted if c not in schema.names]
                    if missing:
                        raise AuthpackError(
                            f"{name} has no column {missing[0]!r}; its columns are "
                            f"{', '.join(schema.names)}"
                        )
                    dropped.update(
                        field.name
                        for field in schema
                        if field.name not in wanted and _holds_binary(field.type)
                    )
                else:
                    layout = writers.PAIR if "pair_data" in schema.names else writers.SINGLE
                    missing = set(writers.columns(layout)) - set(schema.names)
                    if missing:
                        raise AuthpackError(
                            f"{name} lacks the column(s) {', '.join(sorted(missing))}. For "
                            "Parquet with other column names, pass --data-column"
                        )
                    layouts.add(layout)
                    added.update(n for n in schema.names if n not in writers.columns(layout))
                    for batch in parquet.iter_batches(columns=["modality"]):
                        found.update(batch.column(0).to_pylist())
                    value = (schema.metadata or {}).get(b"authpack.classes")
                    if value is not None:
                        names = json.loads(value)
                        if not isinstance(names, list) or any(
                            not isinstance(n, str) or not n.strip() for n in names
                        ):
                            raise ValueError(
                                "authpack.classes must be a list of non-empty class names"
                            )
                        stored.add(source.parse_classes(names))
                first = 0
                for group in range(parquet.num_row_groups):
                    info = parquet.metadata.row_group(group)
                    key = f"{name}#{group}"
                    items[key] = {
                        "path": key,
                        "file": name,
                        "row_group": group,
                        "first_row": first,
                        "rows": info.num_rows,
                        "size": info.total_byte_size,
                    }
                    first += info.num_rows
                expected += first
        except AuthpackError:
            raise
        except Exception as err:
            raise AuthpackError(f"cannot read {name}: {type(err).__name__}: {err}") from err
        stamps[name] = stamp
    if not expected:
        raise AuthpackError(f"no rows in the Parquet input {location}")
    root = folder if source.is_remote(folder) else Path(folder).resolve()
    notes = []
    if dropped:
        notes.append(
            f"column(s) {', '.join(sorted(dropped))} hold binary data and are not kept; "
            "only --data-column (and --pair-data-column) are"
        )
    if added:
        notes.append(
            f"column(s) {', '.join(sorted(added))} are not authpack's own; they are kept in meta "
            "(where meta already has the same key, meta's value wins)"
        )
    if columns:
        if not given:
            raise AuthpackError("pass --classes, in label order, to read the label column")
        kind = modality or _first_file(folder, files, columns["data"])[1]
        data = _Input(
            kind="parquet",
            root=root,
            modality=kind,
            classes=given,
            items=items,
            stamps=stamps,
            expected=expected,
            columns=columns,
            warnings=notes,
        )
        if columns.get("pair_data"):
            data.layout, data.pair_classes = writers.PAIR, tuple(columns["pair_classes"])
        elif stratify:
            _label_mix(data, columns["label"])
        return data
    unsupported = found.difference(media.MODALITIES)
    if unsupported:
        kinds = ", ".join(sorted(map(repr, unsupported)))
        raise AuthpackError(f"{location} has unsupported Parquet modalities: {kinds}")
    if len(found) != 1:
        kinds = ", ".join(sorted(map(str, found)))
        raise AuthpackError(f"one conversion takes one type, but this input has {kinds}")
    if len(layouts) != 1:
        raise AuthpackError("some of these Parquet files hold pair rows and some don't")
    kind = found.pop()
    if modality and kind != modality:
        raise AuthpackError(f"expected only {modality}, but the Parquet input holds {kind}")
    if len(stored) > 1 or (given and stored and given not in stored):
        raise AuthpackError(f"class names differ: {sorted(stored)} in the files, {given} given")
    chosen = stored.pop() if stored else given
    if not chosen:
        raise AuthpackError("these Parquet files don't record their class names; pass --classes")
    data = _Input(
        kind="parquet",
        root=root,
        modality=kind,
        classes=chosen,
        items=items,
        stamps=stamps,
        expected=expected,
        layout=layouts.pop(),
        warnings=notes,
    )
    if stratify and data.layout == writers.SINGLE:
        _label_mix(data, "label")
    return data


def _groups(items: dict, keys: list, pair: bool) -> list:
    """Lists of keys that must share a part: one per item, or one per pair across classes."""
    if not pair:
        return [[key] for key in keys]
    found = {}
    for key in keys:  # keys are already in a fixed order, so the groups are too
        item = items[key]
        found.setdefault((item["subfolder"], PurePosixPath(key).stem), []).append(key)
    return list(found.values())


def _interleave(items: dict, groups: list) -> list:
    """Order groups so each class is spread evenly, in proportion to its share."""
    strata = {}
    for group in groups:
        signature = tuple(sorted(items[key]["label"] for key in group))
        strata.setdefault(signature, []).append(group)
    ranked = []
    for signature in sorted(strata):
        members = strata[signature]
        random.Random(f"{SEED}:{signature}").shuffle(members)
        ranked += [((i + 0.5) / len(members), signature, g) for i, g in enumerate(members)]
    ranked.sort(key=lambda r: (r[0], r[1]))
    return [group for _, _, group in ranked]


def _plan_parts(items: dict, shard_size: int, stratify: bool = False, pair: bool = False) -> list:
    """Shuffle with a fixed seed, then fill one part per shard.

    With stratify, every part gets about the same class mix as the whole dataset. With pair,
    files with the same name in different class folders (cat/1.png, dog/1.jpg) are kept
    together, so every part holds the same number of each class.
    """
    keys = sorted(items)
    groups = _groups(items, keys, pair)
    if stratify or pair:
        groups = _interleave(items, groups)
    else:
        random.Random(SEED).shuffle(keys)
        groups = [[key] for key in keys]
    parts, current, total = [], [], 0
    for group in groups:
        size = sum(items[key]["size"] + writers.SAMPLE_OVERHEAD for key in group)
        if current and total + size > shard_size:
            parts.append(current)
            current, total = [], 0
        current.extend(group)
        total += size
    if current:
        parts.append(current)
    return parts


def _plan_windows(items: dict, shard_size: int, stratify: bool) -> list:
    """Parts of Parquet input: several row groups each, so a part mixes rows from different parts
    of the input. With stratify, row groups are dealt so each part's class mix is near the
    dataset's; the worker then interleaves the classes inside the part."""
    keys = sorted(items)
    random.Random(SEED).shuffle(keys)
    if stratify:
        keys = [group[0] for group in _interleave(items, [[key] for key in keys])]
    limit = WINDOW * shard_size
    parts, current, total = [], [], 0
    for key in keys:
        size = items[key]["size"]
        if current and total + size > limit:
            parts.append(current)
            current, total = [], 0
        current.append(key)
        total += size
    if current:
        parts.append(current)
    return parts


def _pair_warnings(data) -> list:
    groups = _groups(data.items, sorted(data.items), True)
    classes = len(data.classes)
    odd = [g for g in groups if len({data.items[k]["label"] for k in g}) < classes]
    if not odd:
        return []
    message = (
        f"{len(odd)} file(s) have no partner in every class folder, e.g. {odd[0][0]}; "
        "they are kept, so those parts are not perfectly balanced"
    )
    return [message]


def _changes(old: dict, new: dict) -> str:
    found = [
        f"{key} was {old['settings'].get(key)}, now {value}"
        for key, value in new["settings"].items()
        if old["settings"].get(key) != value
    ]
    before, after = old["files"], new["files"]
    for label, count in (
        ("added", len(after.keys() - before.keys())),
        ("removed", len(before.keys() - after.keys())),
        ("modified", sum(1 for k in after.keys() & before.keys() if after[k] != before[k])),
    ):
        if count:
            found.append(f"{count} input file(s) {label}")
    if old["metadata"] != new["metadata"]:
        found.append("the CSV metadata changed")
    return "; ".join(found)


def _check_output(out: Path) -> None:
    if out.exists() and not out.is_dir():
        raise AuthpackError(f"output is a file: {out}")
    ours = (out / ".authpack" / "plan.json").exists()
    if out.is_dir() and not ours and any(not p.name.startswith(".") for p in out.iterdir()):
        raise AuthpackError(f"{out} holds files that authpack did not write; choose another")


@contextlib.contextmanager
def _lock(state: Path):
    """Stop two conversions from writing into one folder (not enforced on Windows)."""
    with open(state / "lock", "w") as f:
        try:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:
            pass
        except OSError as err:
            raise AuthpackError("another conversion is writing to this output") from err
        yield


def _read_done(state: Path, index: int):
    path = state / "done" / f"{index}.json"
    return json.loads(path.read_text()) if path.exists() else None


def _part_matches_record(part: Path, fmt: str, samples: int) -> bool:
    try:
        if fmt == "parquet":
            import pyarrow.parquet as pq

            return pq.read_metadata(part).num_rows == samples
        shards = json.loads((part / "index.json").read_text(encoding="utf-8"))["shards"]
        return sum(shard["samples"] for shard in shards) == samples and all(
            writers.raw_shard_path(part, shard).stat().st_size == shard["raw_data"]["bytes"]
            for shard in shards
        )
    except (OSError, ValueError, TypeError, KeyError):
        return False


def convert(
    input,
    output,
    *,
    to: str = "mds",
    csv=None,
    classes=None,
    modality: str | None = None,
    shard_size=None,
    resume: bool = False,
    workers: int | None = None,
    reserve_memory=None,
    max_errors: int = 100,
    stratify: bool = False,
    pair: bool = False,
    pair_row=None,
    data_column: str | None = None,
    label_column: str | None = None,
    id_column: str | None = None,
    pair_data_column: str | None = None,
    check: str = "full",
    progress=None,
) -> ConvertResult:
    """Convert a raw class folder to MDS or Parquet, or Parquet to MDS.

    stratify gives every shard about the dataset's class mix. pair keeps files with the same
    name in different class folders (cat/1.png, dog/1.jpg) in the same shard, so shards
    hold equal numbers of each class. pair_row="cat,dog" goes further: each pair becomes one
    row, the cat file in data and the dog file in pair_data. These need a raw folder.

    Parquet input may be a file, a folder or hf://datasets/<owner>/<name>[/folder]. Parquet
    with its own column names needs data_column (bytes, or a {bytes, path} struct) and
    classes; label_column (default "label") holds class names or label numbers, id_column
    names a column that identifies each row, and every other column is kept as metadata.
    Each row's id is a hash of the id_column value (or "<file>:<row>") and the file's bytes;
    the value itself is kept unchanged in meta.
    With pair_data_column and pair_row="cat,dog", each row holds two files: data_column is the
    cat file and pair_data_column the dog file. stratify works on Parquet input too.

    check="full" decodes every image completely, catching cut-off files; "header" reads only
    the header, which is much faster.

    Besides the data, every dataset gets a metadata file: one row per source row with its
    position (mds_index). progress, if given, is called as progress(parts_done, parts_total).
    Worker processes are started with "spawn", so a script calling this needs an
    `if __name__ == "__main__":` guard.
    """
    remote = source.is_remote(input)
    path, out = (input if remote else Path(input)), Path(output)
    if to not in FORMATS:
        raise AuthpackError(f"output format must be mds or parquet: {to!r}")
    if not remote:
        if not path.exists():
            raise AuthpackError(f"input not found: {path}")
        inside, outside = out.resolve(), path.resolve()
        if inside == outside or outside in inside.parents or inside in outside.parents:
            raise AuthpackError("input and output must not contain each other")
    if workers is not None and workers < 1:
        raise AuthpackError("workers must be at least 1")
    if max_errors < 0:
        raise AuthpackError("max errors cannot be negative")
    if reserve_memory is not None:
        reserve_memory = parse_size(reserve_memory, minimum=0)
    if (label_column or id_column or pair_data_column) and not data_column:
        raise AuthpackError("--label-column, --id-column and --pair-data-column go with --data-column")
    if check not in CHECKS:
        raise AuthpackError(f"check must be full or header: {check!r}")
    _check_output(out)

    if _is_parquet_input(path):
        if to != "mds" and not data_column:
            raise AuthpackError("Parquet written by authpack can only be converted to mds")
        if csv:
            raise AuthpackError("--csv only applies to a raw folder")
        if pair:
            raise AuthpackError(
                "--pair is for raw folders; for Parquet whose rows hold both files, use "
                "--pair-data-column with --pair-row"
            )
        columns = None
        if data_column:
            columns = {"data": data_column, "label": label_column or "label", "id": id_column}
            if pair_data_column or pair_row:
                columns.update(_pair_columns(classes, pair_row, pair_data_column, label_column))
        elif pair_row:
            raise AuthpackError("--pair-row with Parquet input needs --data-column and --pair-data-column")
        data = _read_parquet(path, classes, modality, columns, stratify)
    elif data_column:
        raise AuthpackError("--data-column is for Parquet input")
    else:
        data = _read_raw(path, classes, modality, csv, pair_row)
    settings = {}
    if stratify:
        settings["stratify"] = True
    if pair:
        settings["pair"] = True
    if data.layout == writers.PAIR and data.pair_classes:
        settings["pair_row"] = list(data.pair_classes)
    if data.columns:
        settings["columns"] = data.columns
    if check != "full":
        settings["check"] = check
    data.task["check"] = check
    if stratify:
        data.task["stratify"] = True
    if pair and not pair_row:
        data.warnings.extend(_pair_warnings(data))
    return execute(
        data,
        out,
        to=to,
        shard_size=shard_size,
        stratify=stratify,
        pair=pair,
        resume=resume,
        workers=workers,
        reserve_memory=reserve_memory,
        max_errors=max_errors,
        progress=progress,
        settings=settings,
    )


def _pair_columns(classes, pair_row, pair_data_column, label_column) -> dict:
    if not (pair_row and pair_data_column):
        raise AuthpackError("--pair-data-column and --pair-row go together")
    if label_column:
        raise AuthpackError("with --pair-row each column's class is fixed, so --label-column isn't used")
    given = source.parse_classes(classes)
    names = source.parse_classes(pair_row)
    if len(names) != 2 or set(names) != set(given):
        raise AuthpackError(
            f"--pair-row names the class of each column, e.g. {given[0]},{given[-1]}: the same "
            f"two classes as --classes ({', '.join(given)})"
        )
    return {"label": None, "pair_data": pair_data_column, "pair_classes": list(names)}


def execute(
    data: _Input,
    out: Path,
    *,
    to: str,
    shard_size,
    stratify: bool,
    pair: bool,
    resume: bool,
    workers,
    reserve_memory,
    max_errors: int,
    progress,
    settings: dict,
) -> ConvertResult:
    """Plan the parts of an input that has been read (or reuse the saved plan), then run them."""
    shard = parse_size(shard_size) if shard_size is not None else SHARD_SIZES[data.modality]
    if len(data.empty) > max_errors:
        raise AuthpackError(f"{len(data.empty)} empty files, more than max errors ({max_errors})")

    plan = {
        "settings": {
            "to": to,
            "classes": list(data.classes),
            "modality": data.modality,
            "shard_size": shard,
            "input": data.kind,
            **settings,
        },
        "files": data.stamps,
        "metadata": data.metadata,
        "empty": data.empty,
    }
    state = out / ".authpack"
    state.mkdir(parents=True, exist_ok=True)
    with _lock(state):
        _check_output(out)
        plan_file = state / "plan.json"
        if plan_file.exists():
            saved = json.loads(plan_file.read_text())
            difference = _changes(saved, plan)
            if difference or saved["empty"] != plan["empty"]:
                raise AuthpackError(
                    f"the input or settings changed since {out} was written "
                    f"({difference or 'empty files differ'}). Use a new output folder."
                )
            complete = state / "complete.json"
            if complete.exists():
                done = json.loads(complete.read_text())
                return ConvertResult(
                    out,
                    done["samples"],
                    data.modality,
                    done["errors"],
                    data.warnings,
                    True,
                    data.classes,
                )
            if not resume:
                raise AuthpackError(
                    f"{out} holds an interrupted conversion. Add --resume to continue it, "
                    "or use a new output folder."
                )
            parts = saved["parts"]
        else:
            if data.kind == "parquet":
                parts = _plan_windows(data.items, shard, stratify)
            else:
                parts = _plan_parts(data.items, shard, stratify, pair)
            writers.write_json(plan_file, {**plan, "parts": parts})
        return _run(data, out, to, shard, parts, workers, reserve_memory, max_errors, progress)


def _run(data, out, to, shard, parts, workers, reserve_memory, max_errors, progress):
    state = out / ".authpack"
    (state / "done").mkdir(exist_ok=True)
    (state / "current").mkdir(exist_ok=True)
    (state / "meta").mkdir(exist_ok=True)

    def meta_file(index: int) -> Path:
        return state / "meta" / f"{index}.parquet"

    finished = {}
    for index in range(len(parts)):
        done = _read_done(state, index)
        if not done or done["errors"] or not done["part"] or not meta_file(index).exists():
            continue
        if _part_matches_record(out / done["part"], to, len(done["samples"])):
            finished[index] = done
    empty = [{"path": p, "error": "empty file"} for p in data.empty]
    bad = len(empty) + sum(len(d["errors"]) for d in finished.values())

    def log_errors() -> list:
        errors = empty + [e for i in sorted(finished) for e in finished[i]["errors"]]
        log = out / "_errors.jsonl"
        if errors:
            log.write_text("".join(json.dumps(e) + "\n" for e in errors), encoding="utf-8")
        else:
            writers.remove(log)
        return errors

    def check_limit() -> None:
        if bad > max_errors:
            log_errors()
            raise AuthpackError(
                f"stopped: {bad} bad files, more than max errors ({max_errors}). "
                f"See {out / '_errors.jsonl'}, then run with --resume and a higher --max-errors."
            )

    def on_done(task: dict) -> None:
        nonlocal bad
        finished[task["index"]] = _read_done(state, task["index"])
        bad += len(finished[task["index"]]["errors"])
        check_limit()
        if progress:
            progress(len(finished), len(parts))

    check_limit()
    tasks = [
        {
            "index": i,
            "kind": data.kind,
            "root": str(data.root),
            "out": str(out.resolve()),
            "to": to,
            "classes": list(data.classes),
            "modality": data.modality,
            "shard_size": shard,
            "layout": data.layout,
            "columns": data.columns,
            "items": [data.items[key] for key in keys],
            "skip": [],
            **data.task,
        }
        for i, keys in enumerate(parts)
        if i not in finished
    ]
    if tasks:
        from authpack.worker import convert_part

        largest = max(item["size"] for item in data.items.values())
        if data.kind == "parquet":  # a worker holds all the row groups of its part
            largest = max(sum(data.items[key]["size"] for key in keys) for keys in parts)
        count = runner.resolve_workers(
            workers,
            reserve_memory,
            shard,
            largest,
            len(tasks),
            to,
        )
        try:
            runner.run_parts(convert_part, tasks, count, state, on_done)
        except OSError as err:
            raise AuthpackError(
                f"stopped while writing: {err}. Fix the problem, then run with --resume."
            ) from err

    names = [finished[i]["part"] for i in sorted(finished) if finished[i]["part"]]
    samples = sum(len(d["samples"]) for d in finished.values())
    errors = log_errors()
    if not samples:
        raise AuthpackError(f"no file could be converted. See {out / '_errors.jsonl'}")
    if to == "mds":
        written = writers.merge_mds_index(out, names)
    else:
        import pyarrow.parquet as pq

        written = sum(pq.read_metadata(out / name).num_rows for name in names)
    skipped_rows = len(errors) - len(empty)
    if written != samples or samples + skipped_rows != data.expected:
        raise AuthpackError(
            f"count mismatch: expected {data.expected}, wrote {written}, skipped {skipped_rows}"
        )
    try:
        described, notes = metadata.build(
            out,
            to,
            [(finished[i]["part"], meta_file(i)) for i in sorted(finished)],
            data.extra,
        )
    except (OSError, ValueError) as err:
        raise AuthpackError(f"cannot write {metadata.FILE}: {err}") from err
    if described != samples:
        raise AuthpackError(f"{metadata.FILE} lists {described} rows, the data has {samples}")

    warnings = list(data.warnings) + notes
    conflicts = [c for d in finished.values() for c in d["conflicts"]]
    if conflicts:
        warnings.append(
            f"{len(conflicts)} CSV value(s) differ from the file, which wins, e.g. {conflicts[0]}"
        )
    complete = {
        "samples": samples,
        "classes": list(data.classes),
        "modality": data.modality,
        "format": to,
        "format_version": writers.FORMAT_VERSION,
        "errors": errors,
    }
    if data.layout == writers.PAIR:
        complete["layout"] = writers.PAIR
        if data.pair_classes:
            complete["pair_classes"] = list(data.pair_classes)
    writers.write_json(state / "complete.json", complete)
    return ConvertResult(out, samples, data.modality, errors, warnings, classes=data.classes)

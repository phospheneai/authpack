"""Conversion: plan the parts, run them, and finish the dataset."""

import contextlib
import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from authpack import media, runner, source, writers
from authpack.errors import AuthpackError

FORMATS = ("mds", "parquet")
SHARD_SIZES = {media.IMAGE: 100 << 20, media.AUDIO: 100 << 20, media.VIDEO: 256 << 20}
SEED = 42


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


def _parquet_files(path: Path) -> list:
    if path.is_file():
        return [path] if path.suffix.lower() == ".parquet" else []
    if path.is_dir():
        return sorted(
            p for p in path.glob("*.parquet") if p.is_file() and not p.name.startswith(".")
        )
    return []


def _is_parquet_input(path: Path) -> bool:
    if path.is_file():
        return path.suffix.lower() == ".parquet"
    if not _parquet_files(path):
        return False
    # class folders mean a raw folder that happens to hold a Parquet file
    return not any(p.is_dir() and not p.name.startswith(".") for p in path.iterdir())


def _read_raw(path: Path, classes, modality, csv) -> _Input:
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
    rows = json.dumps(folder.csv_rows, sort_keys=True)
    return _Input(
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
    )


def _read_parquet(path: Path, classes, modality) -> _Input:
    import pyarrow.parquet as pq

    folder = path if path.is_dir() else path.parent
    state = path / ".authpack"
    if state.exists() and not (state / "complete.json").exists():
        raise AuthpackError(f"{path} is an unfinished conversion; finish it first")
    given = source.parse_classes(classes) if classes else None
    items, stamps, found, stored, expected = {}, {}, set(), set(), 0
    for file in _parquet_files(path):
        try:
            with pq.ParquetFile(file) as parquet:
                schema = parquet.schema_arrow
                missing = set(writers.MDS_COLUMNS) - set(schema.names)
                if missing:
                    raise AuthpackError(f"{file} lacks the column(s) {', '.join(sorted(missing))}")
                for batch in parquet.iter_batches(columns=["modality"]):
                    found.update(batch.column(0).to_pylist())
                value = (schema.metadata or {}).get(b"authpack.classes")
                if value is not None:
                    names = json.loads(value)
                    if not isinstance(names, list) or any(
                        not isinstance(name, str) or not name.strip() for name in names
                    ):
                        raise ValueError("authpack.classes must be a list of non-empty class names")
                    stored.add(source.parse_classes(names))
                for group in range(parquet.num_row_groups):
                    info = parquet.metadata.row_group(group)
                    key = f"{file.name}#{group}"
                    items[key] = {
                        "path": key,
                        "file": file.name,
                        "row_group": group,
                        "size": info.total_byte_size,
                    }
                    expected += info.num_rows
        except AuthpackError:
            raise
        except Exception as err:
            raise AuthpackError(f"cannot read {file}: {err}") from err
        stat = file.stat()
        stamps[file.name] = [stat.st_size, stat.st_mtime_ns]
    if not expected:
        raise AuthpackError(f"no rows in the Parquet input {path}")
    unsupported = found.difference(media.MODALITIES)
    if unsupported:
        kinds = ", ".join(sorted(map(repr, unsupported)))
        raise AuthpackError(f"{path} has unsupported Parquet modalities: {kinds}")
    if len(found) != 1:
        kinds = ", ".join(sorted(map(str, found)))
        raise AuthpackError(f"one conversion takes one type, but this input has {kinds}")
    kind = found.pop()
    if modality and kind != modality:
        raise AuthpackError(f"expected only {modality}, but the Parquet input holds {kind}")
    if len(stored) > 1 or (given and stored and given not in stored):
        raise AuthpackError(f"class names differ: {sorted(stored)} in the files, {given} given")
    chosen = stored.pop() if stored else given
    if not chosen:
        raise AuthpackError("these Parquet files don't record their class names; pass --classes")
    return _Input(
        kind="parquet",
        root=folder.resolve(),
        modality=kind,
        classes=chosen,
        items=items,
        stamps=stamps,
        expected=expected,
    )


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
    progress=None,
) -> ConvertResult:
    """Convert a raw class folder to MDS or Parquet, or Parquet to MDS.

    stratify gives every shard about the dataset's class mix. pair keeps files with the same
    name in different class folders (cat/1.png, dog/1.jpg) in the same shard, so shards
    hold equal numbers of each class. Both need a raw folder.

    progress, if given, is called as progress(parts_done, parts_total). Worker processes are
    started with "spawn", so a script calling this needs an `if __name__ == "__main__":` guard.
    """
    path, out = Path(input), Path(output)
    if to not in FORMATS:
        raise AuthpackError(f"output format must be mds or parquet: {to!r}")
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
    _check_output(out)

    if _is_parquet_input(path):
        if to != "mds":
            raise AuthpackError("Parquet input can only be converted to mds")
        if csv:
            raise AuthpackError("--csv only applies to a raw folder")
        if stratify or pair:
            raise AuthpackError("--stratify and --pair only apply to a raw folder")
        data = _read_parquet(path, classes, modality)
    else:
        data = _read_raw(path, classes, modality, csv)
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
            **({"stratify": True} if stratify else {}),
            **({"pair": True} if pair else {}),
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
            parts = _plan_parts(data.items, shard, stratify, pair)
            writers.write_json(plan_file, {**plan, "parts": parts})
        if pair:
            data.warnings.extend(_pair_warnings(data))
        return _run(data, out, to, shard, parts, workers, reserve_memory, max_errors, progress)


def _run(data, out, to, shard, parts, workers, reserve_memory, max_errors, progress):
    state = out / ".authpack"
    (state / "done").mkdir(exist_ok=True)
    (state / "current").mkdir(exist_ok=True)

    finished = {}
    for index in range(len(parts)):
        done = _read_done(state, index)
        if not done or done["errors"] or not done["part"]:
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
            "items": [data.items[key] for key in keys],
            "skip": [],
        }
        for i, keys in enumerate(parts)
        if i not in finished
    ]
    if tasks:
        from authpack.worker import convert_part

        largest = max(item["size"] for item in data.items.values())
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
    if written != samples or (data.kind == "raw" and samples + skipped_rows != data.expected):
        raise AuthpackError(f"count mismatch: expected {data.expected}, wrote {written}")

    warnings = list(data.warnings)
    conflicts = [c for d in finished.values() for c in d["conflicts"]]
    if conflicts:
        warnings.append(
            f"{len(conflicts)} CSV value(s) differ from the file, which wins, e.g. {conflicts[0]}"
        )
    writers.write_json(
        state / "complete.json",
        {
            "samples": samples,
            "classes": list(data.classes),
            "modality": data.modality,
            "format": to,
            "errors": errors,
        },
    )
    return ConvertResult(out, samples, data.modality, errors, warnings, classes=data.classes)

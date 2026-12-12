"""The code that runs in a worker process: convert one part."""

import hashlib
import json
import os
from pathlib import Path

from authpack import media, writers


def sample_id(relative: str, sha256: str) -> str:
    return hashlib.sha256(f"{relative}\0{sha256}".encode()).hexdigest()[:32]


def differs(given: str, actual) -> bool:
    try:
        return abs(float(given) - float(actual)) > 0.01
    except (TypeError, ValueError):
        return given.lower() != str(actual).lower()


def _raw_samples(task: dict, mark, errors: list, conflicts: list):
    root = Path(task["root"])
    for item in task["items"]:
        relative = item["path"]
        if relative in task["skip"]:
            errors.append({"path": relative, "error": "crashed the worker process"})
            continue
        mark(relative)
        try:
            data = (root / relative).read_bytes()
            info = media.probe(data, task["modality"])
        except MemoryError:
            raise
        except Exception as err:
            errors.append({"path": relative, "error": f"{type(err).__name__}: {err}"})
            continue
        extra = item["meta"]
        for key, value in info.items():
            if key in extra and differs(extra[key], value):
                conflicts.append(f"{relative}: CSV {key}={extra[key]}, file says {value}")
        sha256 = hashlib.sha256(data).hexdigest()
        yield relative, {
            "id": sample_id(relative, sha256),
            "sha256": sha256,
            "data": data,
            "ext": item["ext"],
            "modality": task["modality"],
            "label": item["label"],
            "label_name": item["label_name"],
            "meta": {**extra, **info, "subfolder": item["subfolder"]},
        }


def _parquet_samples(task: dict, mark, errors: list):
    import pyarrow.parquet as pq

    for item in task["items"]:
        path = Path(task["root"]) / item["file"]
        group = item["row_group"]
        key = item["path"]
        if key in task["skip"]:
            errors.append({"path": key, "error": "crashed the worker process"})
            continue
        mark(key)
        try:
            with pq.ParquetFile(path) as parquet:
                rows = parquet.read_row_group(group).to_pylist()
        except MemoryError:
            raise
        except Exception as err:
            errors.append({"path": key, "error": f"{type(err).__name__}: {err}"})
            continue
        for number, row in enumerate(rows):
            where = f"{key}:{number}"
            try:
                sample = _checked(row, task)
            except (TypeError, ValueError) as err:
                errors.append({"path": where, "error": str(err)})
                continue
            yield where, sample


def _checked(row: dict, task: dict) -> dict:
    """A Parquet row as a sample. Raises TypeError or ValueError if it isn't valid."""
    for column in ("id", "sha256", "ext", "modality"):
        if not isinstance(row[column], str):
            raise TypeError(f"{column} is not text")
    if row["data"] is None or hashlib.sha256(row["data"]).hexdigest() != row["sha256"]:
        raise ValueError("data does not match its sha256")
    name = str(row["label_name"]).lower()
    if name not in task["classes"] or task["classes"].index(name) != row["label"]:
        raise ValueError(f"label {row['label']}={name} not in classes")
    meta = json.loads(row["meta"] or "{}")
    if not isinstance(meta, dict):
        raise TypeError("meta is not a JSON object")
    return {**{c: row[c] for c in writers.MDS_COLUMNS}, "label_name": name, "meta": meta}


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

    marker = state / "current" / f"{task['index']}.txt"

    def mark(relative: str) -> None:
        marker.write_text(relative, encoding="utf-8")

    errors, conflicts, samples = [], [], []
    if task["kind"] == "raw":
        source = _raw_samples(task, mark, errors, conflicts)
    else:
        source = _parquet_samples(task, mark, errors)

    writer = None
    for _, sample in source:
        if writer is None:  # a part whose files are all bad writes nothing
            writer = writers.PART_WRITERS[task["to"]](
                temporary, task["shard_size"], tuple(task["classes"])
            )
        writer.write(sample)
        samples.append([sample["id"], sample["sha256"]])
    if writer is not None:
        writer.close()
        os.replace(temporary, final)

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

"""Check a finished MDS or Parquet dataset."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from authpack import writers
from authpack.errors import AuthpackError


@dataclass
class VerifyReport:
    samples: int
    counts: dict  # class name -> samples
    problems: list = field(default_factory=list)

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
    for name, shard in zip(names, shards, strict=True):
        try:
            path = writers.raw_shard_path(out, shard)
            if path.stat().st_size != shard["raw_data"]["bytes"]:
                raise ValueError("wrong file size")
            reader = reader_from_json(str(out), None, shard)
            reader.validate(allow_unsafe_types=False)
            for i in range(shard["samples"]):
                yield f"{name}:{i}", reader.get_item(i)
        except Exception as err:
            problems.append(f"{name}: {type(err).__name__}: {err}")


def _parquet_samples(files: list, problems: list):
    import pyarrow.parquet as pq

    for file in files:
        try:
            number = 0
            with pq.ParquetFile(file) as parquet:
                for group in range(parquet.num_row_groups):
                    for row in parquet.read_row_group(group).to_pylist():
                        row["meta"] = json.loads(row["meta"])
                        yield f"{file.name}:{number}", row
                        number += 1
        except Exception as err:
            problems.append(f"{file.name}: {type(err).__name__}: {err}")


def verify(output) -> VerifyReport:
    """Check hashes, labels, metadata, ids and the sample count of a dataset."""
    out = Path(output)
    state, complete = out / ".authpack", None
    if state.exists():
        if not (state / "complete.json").exists():
            raise AuthpackError(f"{out} is an unfinished conversion")
        complete = json.loads((state / "complete.json").read_text())
    problems = []
    files = sorted(out.glob("*.parquet")) if out.is_dir() else [out]
    if (out / "index.json").exists():
        samples = _mds_samples(out, problems)
    elif files and all(f.is_file() and f.suffix.lower() == ".parquet" for f in files):
        samples = _parquet_samples(files, problems)
    else:
        raise AuthpackError(f"no MDS or Parquet dataset at {out}")

    classes = complete["classes"] if complete else None
    seen, names, counts, total = {}, {}, Counter(), 0
    for where, row in samples:
        total += 1
        missing = {"id", "sha256", "data", "label", "label_name", "meta"} - set(row)
        if missing or not isinstance(row.get("data"), bytes):
            problems.append(f"{where}: missing {', '.join(sorted(missing)) or 'data'}")
            continue
        name, label = row["label_name"], row["label"]
        counts[name] += 1
        if hashlib.sha256(row["data"]).hexdigest() != row["sha256"]:
            problems.append(f"{where}: data does not match its sha256")
        if classes:
            if name not in classes or classes.index(name) != label:
                problems.append(f"{where}: label {label}={name} does not match {classes}")
        elif names.setdefault(label, name) != name:
            problems.append(f"{where}: label {label} means both {names[label]} and {name}")
        if not isinstance(row["meta"], dict):
            problems.append(f"{where}: meta is not a JSON object")
        # an id comes from the path and contents, so a merged dataset can hold it twice
        if seen.setdefault(row["id"], row["sha256"]) != row["sha256"]:
            problems.append(f"{where}: id {row['id']} is used by two different files")
    if complete and total != complete["samples"]:
        problems.append(f"expected {complete['samples']} samples, read {total}")
    return VerifyReport(total, dict(counts), problems)

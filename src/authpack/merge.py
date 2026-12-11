"""Combine finished datasets into one, without converting anything again."""

import json
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from authpack import writers
from authpack.errors import AuthpackError


@dataclass
class MergeResult:
    output: Path
    samples: int
    modality: str
    format: str
    duplicates: int = 0  # extra copies of a file that is already in the merged dataset
    warnings: list = field(default_factory=list)


@dataclass
class _Dataset:
    path: Path
    info: dict  # complete.json
    samples: list  # [id, sha256] per sample
    files: list  # (file, the index entry for an MDS shard, else None)


def load_dataset(path: Path) -> _Dataset:
    """A finished authpack dataset. Raises if it is unfinished or damaged."""
    state = path / ".authpack"
    if not state.is_dir():
        raise AuthpackError(
            f"{path} is not an authpack dataset (when copying one, include its .authpack folder)"
        )
    if not (state / "complete.json").exists():
        raise AuthpackError(f"{path} is an unfinished conversion")
    try:
        info = json.loads((state / "complete.json").read_text())
        samples = [
            sample
            for done in sorted((state / "done").glob("*.json"))
            for sample in json.loads(done.read_text())["samples"]
        ]
        if info["format"] == "mds":
            shards = json.loads((path / "index.json").read_text())["shards"]
            files = [(path / shard["raw_data"]["basename"], shard) for shard in shards]
        else:
            files = [(file, None) for file in sorted(path.glob("*.parquet"))]
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise AuthpackError(f"{path} is damaged: {err}") from err
    if len(samples) != info["samples"]:
        raise AuthpackError(f"{path} is damaged: its records don't add up; run authpack verify")
    missing = [file for file, _ in files if not file.is_file()]
    if missing:
        raise AuthpackError(f"{path} is damaged: {missing[0].name} is missing")
    return _Dataset(path, info, samples, files)


def _check_compatible(datasets: list) -> None:
    first = datasets[0]
    for other in datasets[1:]:
        for key, name in (("format", "format"), ("modality", "type"), ("classes", "class names")):
            if other.info[key] != first.info[key]:
                raise AuthpackError(
                    f"cannot merge, the {name} differs: {first.path} has {first.info[key]}, "
                    f"{other.path} has {other.info[key]}"
                )


def _check_paths(inputs: list, out: Path) -> None:
    resolved = [path.resolve() for path in inputs]
    if len(set(resolved)) != len(resolved):
        raise AuthpackError("the same dataset is listed twice")
    target = out.resolve()
    for path in resolved:
        if target == path or path in target.parents or target in path.parents:
            raise AuthpackError("the output and an input must not contain each other")
    if out.exists() and (not out.is_dir() or any(p.name != ".DS_Store" for p in out.iterdir())):
        raise AuthpackError(f"{out} already exists and isn't empty; choose a new folder")


def _copy_files(datasets: list, temporary: Path, fmt: str) -> list:
    """Copy every data file under a new part name. Returns the MDS index entries."""
    shards, number = [], 0
    for dataset in datasets:
        for file, shard in dataset.files:
            name = writers.part_name(number, fmt)
            number += 1
            if fmt == "parquet":
                shutil.copyfile(file, temporary / name)
                continue
            (temporary / name).mkdir()
            shutil.copyfile(file, temporary / name / file.name)
            shard["raw_data"]["basename"] = f"{name}/{file.name}"
            shards.append(shard)
    return shards


def merge(inputs, output) -> MergeResult:
    """Merge two or more finished datasets of the same format, type and classes into a new one.

    The inputs are not changed. Files that appear more than once are kept and counted.
    """
    paths, out = [Path(p) for p in inputs], Path(output)
    if len(paths) < 2:
        raise AuthpackError("merge needs at least two datasets")
    for path in paths:
        if not path.is_dir():
            raise AuthpackError(f"dataset not found: {path}")
    _check_paths(paths, out)
    datasets = [load_dataset(path) for path in paths]
    _check_compatible(datasets)

    fmt = datasets[0].info["format"]
    samples = [sample for dataset in datasets for sample in dataset.samples]
    duplicates = sum(count - 1 for count in Counter(sha for _, sha in samples).values())

    out.parent.mkdir(parents=True, exist_ok=True)
    needed = sum(file.stat().st_size for dataset in datasets for file, _ in dataset.files)
    free = shutil.disk_usage(out.parent).free
    if needed > free:
        raise AuthpackError(
            f"not enough disk space: {needed / 1024**3:.1f} GB needed, {free / 1024**3:.1f} GB free"
        )

    # build beside the output and rename at the end, so a stopped merge never looks finished
    temporary = out.with_name(out.name + ".merging")
    if temporary.exists():
        if not (temporary / ".authpack").is_dir():
            raise AuthpackError(f"{temporary} exists and authpack did not write it")
        shutil.rmtree(temporary)
    state = temporary / ".authpack"
    (state / "done").mkdir(parents=True)
    shards = _copy_files(datasets, temporary, fmt)
    if fmt == "mds":
        writers.write_json(temporary / "index.json", {"version": 2, "shards": shards})
    writers.write_json(state / "done" / "0.json", {"samples": samples})
    info = {
        "samples": len(samples),
        "classes": datasets[0].info["classes"],
        "modality": datasets[0].info["modality"],
        "format": fmt,
        "errors": [],
        "merged_from": [path.resolve().name for path in paths],
    }
    writers.write_json(state / "complete.json", info)
    if out.exists():
        (out / ".DS_Store").unlink(missing_ok=True)
        out.rmdir()
    temporary.rename(out)

    warnings = []
    if duplicates:
        warnings.append(f"{duplicates} duplicate file(s), kept; the same content appears twice")
    return MergeResult(out, len(samples), info["modality"], fmt, duplicates, warnings)

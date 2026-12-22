"""Combine finished datasets into one, without converting anything again."""

import json
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from authpack import metadata, writers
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
            files = [(writers.raw_shard_path(path, shard), shard) for shard in shards]
        else:
            files = [(file, None) for file in sorted(path.glob("part-*.parquet"))]
    except (OSError, ValueError, KeyError, TypeError) as err:
        raise AuthpackError(f"{path} is damaged: {err}") from err
    writers.check_format(info, path)
    if len(samples) != info["samples"]:
        raise AuthpackError(f"{path} is damaged: its records don't add up; run authpack verify")
    missing = [file for file, _ in files if not file.is_file()]
    if missing:
        raise AuthpackError(f"{path} is damaged: {missing[0].name} is missing")
    return _Dataset(path, info, samples, files)


def _check_compatible(datasets: list) -> None:
    first = datasets[0]
    for other in datasets[1:]:
        for key, name in (
            ("format", "format"),
            ("modality", "type"),
            ("classes", "class names"),
            ("layout", "row layout"),
            ("pair_classes", "--pair-row classes"),
        ):
            if other.info.get(key) != first.info.get(key):
                raise AuthpackError(
                    f"cannot merge, the {name} differs: {first.path} has {first.info.get(key)}, "
                    f"{other.path} has {other.info.get(key)}"
                )


def _check_paths(inputs: list, out: Path) -> None:
    resolved = [path.resolve() for path in inputs]
    if len(set(resolved)) != len(resolved):
        raise AuthpackError("the same dataset is listed twice")
    target = out.resolve()
    for path in resolved:
        if target == path or path in target.parents or target in path.parents:
            raise AuthpackError("the output and an input must not contain each other")
    if out.is_symlink() or (
        out.exists() and (not out.is_dir() or any(p.name != ".DS_Store" for p in out.iterdir()))
    ):
        raise AuthpackError(f"{out} already exists and isn't empty; choose a new folder")


def _copy_files(datasets: list, temporary: Path, fmt: str) -> tuple:
    """Copy every data file under a new part name.

    Returns the MDS index entries, and for each dataset a map from its shard names to the new ones.
    """
    shards, renames, number = [], [], 0
    for dataset in datasets:
        renamed = {}
        for file, shard in dataset.files:
            name = writers.part_name(number, fmt)
            number += 1
            if fmt == "parquet":
                shutil.copyfile(file, temporary / name)
                renamed[file.name] = name
                continue
            (temporary / name).mkdir()
            shutil.copyfile(file, temporary / name / file.name)
            renamed[shard["raw_data"]["basename"]] = f"{name}/{file.name}"
            shard["raw_data"]["basename"] = f"{name}/{file.name}"
            shards.append(shard)
        renames.append(renamed)
    return shards, renames


def _offsets(datasets: list) -> list:
    offsets, total = [], 0
    for dataset in datasets:
        offsets.append(total)
        total += dataset.info["samples"]
    return offsets


def _join_metadata(datasets: list, out: Path, renames: list) -> list:
    sources = [
        (metadata.find(dataset.path), offset, rename.__getitem__)
        for dataset, offset, rename in zip(datasets, _offsets(datasets), renames, strict=True)
    ]
    try:
        return metadata.join(out, sources)
    except (OSError, ValueError, KeyError) as err:
        raise AuthpackError(f"cannot join the {metadata.FILE} files: {err}") from err


def _common_parent(paths: list) -> Path:
    parents = {path.resolve().parent for path in paths}
    if len(parents) != 1:
        raise AuthpackError(
            "these datasets don't share a parent folder; pass --out with a folder that holds them all"
        )
    return parents.pop()


def _check_index_paths(inputs: list, out: Path) -> None:
    """The datasets stay where they are, so each must be inside the folder that gets the index."""
    resolved = [path.resolve() for path in inputs]
    if len(set(resolved)) != len(resolved):
        raise AuthpackError("the same dataset is listed twice")
    if not out.is_dir():
        raise AuthpackError(f"--out must be an existing folder that holds the datasets: {out}")
    target = out.resolve()
    for path in resolved:
        if target not in path.parents:
            raise AuthpackError(f"with --index-only, {path} must be inside {target}")
        if any(other in path.parents for other in resolved):
            raise AuthpackError(f"{path} is inside another dataset in the list")
    state = target / ".authpack"
    unfinished = (state / "index-only").exists() and not (state / "complete.json").exists()
    if not unfinished and (state.exists() or (target / "index.json").exists()):
        raise AuthpackError(
            f"{out} already has a dataset. To make the index again, delete its index.json "
            "and .authpack first"
        )


def _write_index(datasets: list, out: Path, samples: list, info: dict, described: bool) -> list:
    """Write an index over the datasets where they are. No data file is copied or changed."""
    target = out.resolve()
    shards, renames = [], []
    for dataset in datasets:
        prefix = dataset.path.resolve().relative_to(target).as_posix()
        renamed = {}
        for _, shard in dataset.files:
            raw = shard["raw_data"]
            renamed[raw["basename"]] = f"{prefix}/{raw['basename']}"
            shards.append({**shard, "raw_data": {**raw, "basename": f"{prefix}/{raw['basename']}"}})
        renames.append(renamed)
    state = target / ".authpack"
    (state / "done").mkdir(parents=True, exist_ok=True)
    (state / "index-only").touch()
    writers.write_json(state / "done" / "0.json", {"samples": samples})
    notes = _join_metadata(datasets, target, renames) if described else []
    writers.write_json(target / "index.json", {"version": 2, "shards": shards})
    writers.write_json(state / "complete.json", info)  # last: marks the merge as finished
    return notes


def _copy_dataset(
    datasets: list, paths: list, out: Path, samples: list, info: dict, described: bool
) -> list:
    """Copy every data file into a new folder."""
    fmt = info["format"]
    out.parent.mkdir(parents=True, exist_ok=True)
    needed = sum(file.stat().st_size for dataset in datasets for file, _ in dataset.files)
    free = shutil.disk_usage(out.parent).free
    if needed > free:
        raise AuthpackError(
            f"not enough disk space: {needed / 1024**3:.1f} GB needed, {free / 1024**3:.1f} GB free"
        )
    # Each merge owns its staging directory. Rename the completed dataset on the same filesystem.
    with tempfile.TemporaryDirectory(prefix=".authpack-merge-", dir=out.parent) as staging:
        temporary = Path(staging) / "dataset"
        state = temporary / ".authpack"
        (state / "done").mkdir(parents=True)
        shards, renames = _copy_files(datasets, temporary, fmt)
        notes = _join_metadata(datasets, temporary, renames) if described else []
        if fmt == "mds":
            writers.write_json(temporary / "index.json", {"version": 2, "shards": shards})
        writers.write_json(state / "done" / "0.json", {"samples": samples})
        writers.write_json(state / "complete.json", info)
        _check_paths(paths, out)
        try:
            if out.exists():
                (out / ".DS_Store").unlink(missing_ok=True)
                out.rmdir()
            temporary.rename(out)
        except OSError as err:
            raise AuthpackError(f"cannot publish the merged dataset at {out}: {err}") from err
    return notes


def merge(inputs, output=None, *, index_only: bool = False) -> MergeResult:
    """Merge two or more finished datasets of the same format, type and classes into a new one.

    The inputs are not changed. Files that appear more than once are kept and counted.

    With index_only (MDS only) nothing is copied: an index is written into output, a folder that
    holds the inputs (their common parent by default). The result depends on the inputs staying put.
    """
    paths = [Path(p) for p in inputs]
    if len(paths) < 2:
        raise AuthpackError("merge needs at least two datasets")
    for path in paths:
        if not path.is_dir():
            raise AuthpackError(f"dataset not found: {path}")
    if index_only:
        out = Path(output) if output is not None else _common_parent(paths)
        _check_index_paths(paths, out)
    elif output is None:
        raise AuthpackError("merge needs an output folder (--out), or use --index-only")
    else:
        out = Path(output)
        _check_paths(paths, out)
    datasets = [load_dataset(path) for path in paths]
    _check_compatible(datasets)

    fmt = datasets[0].info["format"]
    samples = [sample for dataset in datasets for sample in dataset.samples]
    duplicates = sum(count - 1 for count in Counter(sha for _, sha in samples).values())

    info = {
        "samples": len(samples),
        "classes": datasets[0].info["classes"],
        "modality": datasets[0].info["modality"],
        "format": fmt,
        "errors": [error for dataset in datasets for error in dataset.info.get("errors", [])],
        "format_version": writers.FORMAT_VERSION,
        "merged_from": [path.resolve().name for path in paths],
    }
    for key in ("layout", "pair_classes"):
        if key in datasets[0].info:
            info[key] = datasets[0].info[key]
    undescribed = [d.path for d in datasets if metadata.find(d.path) is None]
    described = not undescribed
    if not index_only:
        notes = _copy_dataset(datasets, paths, out, samples, info, described)
    elif fmt != "mds":
        raise AuthpackError(
            "--index-only is for MDS. Parquet needs no index: give your reader both folders"
        )
    else:
        notes = _write_index(datasets, out, samples, {**info, "index_only": True}, described)

    warnings = list(notes)
    if undescribed:
        warnings.append(
            f"no {metadata.FILE} written: {undescribed[0]} has none (made by an older authpack). "
            f"Run 'authpack describe {undescribed[0]}' for each such input, then merge again"
        )
    if duplicates:
        warnings.append(f"{duplicates} duplicate file(s), kept; the same content appears twice")
    return MergeResult(out, len(samples), info["modality"], fmt, duplicates, warnings)

"""Writing one part (an MDS shard folder or a Parquet file) and merging MDS indexes."""

import json
import os
import shutil
from pathlib import Path

MDS_COLUMNS = {
    "id": "str",
    "sha256": "str",
    "data": "bytes",
    "ext": "str",
    "modality": "str",
    "label": "int",
    "label_name": "str",
    "meta": "json",
}
# a pair row also holds a second file, from the class named second in --pair-row
PAIR_COLUMNS = {
    **MDS_COLUMNS,
    "pair_id": "str",
    "pair_sha256": "str",
    "pair_data": "bytes",
    "pair_ext": "str",
    "pair_label": "int",
    "pair_label_name": "str",
    "pair_meta": "json",
}
SINGLE, PAIR = "single", "pair"
ROW_GROUP_BYTES = 100 << 20
SAMPLE_OVERHEAD = 1024  # rough bytes per sample for everything except the data

# The version of the dataset format: the columns, the metadata file and the .authpack records.
# 1: up to authpack 0.0.4 (not written). 2: from 0.0.5, with the metadata file and pair rows.
# A reader should refuse a version it doesn't know. See CHANGELOG.md.
FORMAT_VERSION = 2  # written to .authpack/complete.json


def check_format(info: dict, where) -> None:
    """Refuse a dataset written in a newer format than this authpack knows."""
    from authpack.errors import AuthpackError

    found = info.get("format_version", 1)
    if not isinstance(found, int) or found > FORMAT_VERSION:
        raise AuthpackError(
            f"{where} uses dataset format {found}, but this authpack reads up to "
            f"{FORMAT_VERSION}; upgrade authpack"
        )



def columns(layout: str) -> dict:
    return PAIR_COLUMNS if layout == PAIR else MDS_COLUMNS


def sample_bytes(sample: dict) -> int:
    return len(sample["data"]) + len(sample.get("pair_data") or b"")


def part_name(index: int, fmt: str) -> str:
    return f"part-{index:05d}" + (".parquet" if fmt == "parquet" else "")


def raw_shard_path(root: Path, shard: dict) -> Path:
    """Return a shard path after checking that it stays inside the dataset."""
    name = shard["raw_data"]["basename"]
    if (
        not isinstance(name, str)
        or "\\" in name
        or any(part in {"", ".", ".."} for part in name.split("/"))
    ):
        raise ValueError(f"invalid shard path: {name!r}")
    relative = Path(name)
    path = root / relative
    if relative.drive or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"shard path points outside the dataset: {name!r}")
    return path


def write_json(path: Path, value) -> None:
    """Write through a temporary file, so a crash can't leave half a file behind."""
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


class MdsPart:
    def __init__(self, path: Path, shard_size: int, classes: tuple, layout: str = SINGLE):
        from streaming import MDSWriter

        self.writer = MDSWriter(
            out=str(path), columns=columns(layout), compression=None, size_limit=shard_size
        )

    def write(self, sample: dict) -> None:
        self.writer.write(sample)

    def close(self) -> None:
        self.writer.finish()


class ParquetPart:
    def __init__(self, path: Path, shard_size: int, classes: tuple, layout: str = SINGLE):
        import pyarrow as pa
        import pyarrow.parquet as pq

        types = {"str": pa.string(), "bytes": pa.large_binary(), "int": pa.int64()}
        self.json = [name for name, kind in columns(layout).items() if kind == "json"]
        self.schema = pa.schema(
            [(name, types.get(kind, pa.string())) for name, kind in columns(layout).items()],
            metadata={"authpack.classes": json.dumps(list(classes))},
        )
        self.writer = pq.ParquetWriter(str(path), self.schema, compression="none")
        self.rows, self.bytes = [], 0

    def write(self, sample: dict) -> None:
        # close the group before it passes the limit: a group slightly over the MDS shard size
        # would turn into a full shard plus a tiny one when converted
        size = sample_bytes(sample) + SAMPLE_OVERHEAD
        if self.bytes + size > ROW_GROUP_BYTES:
            self._flush()
        self.rows.append({**sample, **{name: json.dumps(sample[name]) for name in self.json}})
        self.bytes += size

    def _flush(self) -> None:
        import pyarrow as pa

        if self.rows:
            self.writer.write_table(pa.Table.from_pylist(self.rows, schema=self.schema))
            self.rows, self.bytes = [], 0

    def close(self) -> None:
        self._flush()
        self.writer.close()


PART_WRITERS = {"mds": MdsPart, "parquet": ParquetPart}


def merge_mds_index(out: Path, parts: list) -> int:
    """Write out/index.json covering every part folder. Returns the number of samples."""
    shards = []
    for name in parts:
        index = json.loads((out / name / "index.json").read_text())
        for shard in index["shards"]:
            for key in ("raw_data", "zip_data"):
                if shard.get(key):
                    shard[key]["basename"] = f"{name}/{shard[key]['basename']}"
            shards.append(shard)
    write_json(out / "index.json", {"version": 2, "shards": shards})
    return sum(shard["samples"] for shard in shards)

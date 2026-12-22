"""The metadata file: one row per source row, with the row's position in the dataset.

A row that was written has its position in mds_index (for Parquet, the row number reading the
files in order) and the shard that holds it. A source row that was left out (a broken or
unsupported file) has an empty mds_index and the reason in error, so nothing goes missing.
Every meta and CSV column becomes a column of its own.
"""

import json
import math
import os
from pathlib import Path

# Starts with "_", so readers of a dataset folder (pandas, pyarrow) skip it and see only data.
FILE = "_authpack_metadata.parquet"
FIXED = ["mds_index", "shard", "source", "id", "sha256", "label", "label_name", "ext", "bytes", "error"]
PAIR_FIXED = [
    "pair_source",
    "pair_id",
    "pair_sha256",
    "pair_label",
    "pair_label_name",
    "pair_ext",
    "pair_bytes",
]
RESERVED = set(FIXED) | set(PAIR_FIXED)
_TEXT = ("source", "id", "sha256", "label_name", "ext", "error")
_NUMBER = ("label", "bytes")


def find(path):
    """The metadata file of a dataset folder, or None."""
    file = Path(path) / FILE
    return file if file.is_file() else None


def sample_record(source, sample: dict, pair_source=None) -> dict:
    record = {
        "source": source,
        "id": sample["id"],
        "sha256": sample["sha256"],
        "label": sample["label"],
        "label_name": sample["label_name"],
        "ext": sample["ext"],
        "bytes": len(sample["data"]),
        "meta": sample["meta"],
    }
    if "pair_data" in sample:
        record.update(
            pair_source=pair_source,
            pair_id=sample["pair_id"],
            pair_sha256=sample["pair_sha256"],
            pair_label=sample["pair_label"],
            pair_label_name=sample["pair_label_name"],
            pair_ext=sample["pair_ext"],
            pair_bytes=len(sample["pair_data"]),
            pair_meta=sample["pair_meta"],
        )
    return record


def error_record(source, error: str, **known) -> dict:
    """A source row that is not in the dataset. known may hold label, label_name, meta, pair_*."""
    return {"source": source, "error": error, **known}


def _column(values: list):
    """An Arrow array for one meta column. Mixed or nested values become text."""
    import pyarrow as pa

    values = [None if isinstance(v, float) and math.isnan(v) else v for v in values]
    try:
        array = pa.array(values)
        if not (pa.types.is_nested(array.type) or pa.types.is_binary(array.type)):
            return array
    except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError, OverflowError):
        pass
    return pa.array(
        [None if v is None else v if isinstance(v, str) else json.dumps(v, default=str) for v in values],
        type=pa.string(),
    )


def part_table(records: list):
    """Records as a table: the fixed columns, then one column per meta key."""
    import pyarrow as pa

    pair = any("pair_meta" in r or "pair_source" in r for r in records)
    sides = ("", "pair_") if pair else ("",)
    columns = {}
    for side in sides:
        for name in _TEXT:
            columns[side + name] = pa.array([r.get(side + name) for r in records], type=pa.string())
        for name in _NUMBER:
            columns[side + name] = pa.array([r.get(side + name) for r in records], type=pa.int64())
    columns.pop("pair_error", None)  # one error column covers the row
    for side in sides:
        metas = [r.get(side + "meta") or {} for r in records]
        keys = []
        for meta in metas:
            keys += [key for key in meta if key not in keys]
        for key in keys:
            name = side + key
            if name in RESERVED or name in columns:
                name = f"{side}meta_{key}"
            columns[name] = _column([meta.get(key) for meta in metas])
    return pa.table(list(columns.values()), names=list(columns))


def _write(table, path: Path) -> None:
    import pyarrow.parquet as pq

    temporary = path.with_name(path.name + ".tmp")
    pq.write_table(table, temporary)
    os.replace(temporary, path)


def write_part(path: Path, records: list) -> None:
    _write(part_table(records), path)


def shards_of(out: Path, part, fmt: str) -> list:
    """(shard name, samples) in order, for one part (or the whole dataset when part is None)."""
    if fmt == "parquet":
        import pyarrow.parquet as pq

        files = [part] if part else sorted(p.name for p in out.glob("part-*.parquet"))
        return [(name, pq.read_metadata(out / name).num_rows) for name in files]
    index = json.loads(((out / part) if part else out).joinpath("index.json").read_text("utf-8"))
    prefix = f"{part}/" if part else ""
    return [(f"{prefix}{s['raw_data']['basename']}", s["samples"]) for s in index["shards"]]


def place(table, start: int, shards: list):
    """Add mds_index and shard to the rows without an error, numbering from start."""
    import numpy as np
    import pyarrow as pa

    written = table["error"].is_null().to_numpy(zero_copy_only=False)
    count = int(written.sum())
    if sum(n for _, n in shards) != count:
        raise ValueError("the metadata doesn't match the data files")
    index = np.zeros(len(table), dtype=np.int64)
    index[written] = np.arange(start, start + count)
    shard = np.full(len(table), None, dtype=object)
    if count:
        shard[written] = np.repeat([s for s, _ in shards], [n for _, n in shards])
    table = table.add_column(0, "shard", pa.array(shard, type=pa.string()))
    return table.add_column(0, "mds_index", pa.array(index, mask=~written)), count


def renamed(table) -> list:
    """Meta columns that were renamed because their name is one of the fixed columns."""
    found = []
    for name in table.column_names:
        for side in ("", "pair_"):
            if name.startswith(f"{side}meta_") and side + name[len(side) + 5 :] in RESERVED:
                found.append(name)
    return found


def build(out: Path, fmt: str, parts: list, extra: list) -> tuple:
    """Write the metadata file from the part records. Returns (rows in data files, warnings).

    parts is [(part name or None, part metadata file)] in dataset order; extra holds records
    for source rows that never reached a worker.
    """
    import pyarrow.parquet as pq

    tables, position = [], 0
    for name, file in parts:
        table, count = place(pq.read_table(file), position, shards_of(out, name, fmt) if name else [])
        tables.append(table)
        position += count
    if extra:
        tables.append(place(part_table(extra), position, [])[0])
    table, texted = concat(tables)
    _write(table, out / FILE)
    return position, _warnings(table, texted)


def _warnings(table, texted: list) -> list:
    warnings = []
    moved = renamed(table)
    if moved:
        warnings.append(
            f"metadata column(s) renamed so they don't clash with authpack's own: {', '.join(moved)}"
        )
    if texted:
        warnings.append(
            f"metadata column(s) with mixed types were stored as text: {', '.join(texted)}"
        )
    return warnings


def _common_type(a, b):
    import pyarrow as pa

    if a == b or pa.types.is_null(b):
        return a
    if pa.types.is_null(a):
        return b
    numeric = (pa.types.is_integer, pa.types.is_floating)
    if any(t(a) for t in numeric) and any(t(b) for t in numeric):
        return pa.float64()
    return pa.string()


def _as(column, kind):
    import pyarrow as pa

    if column.type == kind:
        return column
    try:
        return column.cast(kind)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError):
        return pa.array(
            [None if v is None else json.dumps(v, default=str) for v in column.to_pylist()],
            type=kind,
        )


def concat(tables: list) -> tuple:
    """Join tables whose columns differ. Returns (table, columns made text by a type clash).

    A missing column is empty; numbers of different kinds become floats; other clashes, text.
    """
    import pyarrow as pa

    kinds = {}
    for table in tables:
        for field in table.schema:
            kinds[field.name] = _common_type(kinds.get(field.name, field.type), field.type)
    texted = [
        name
        for name, kind in kinds.items()
        if kind == pa.string()
        and any(
            name in t.column_names and t.schema.field(name).type not in (pa.string(), pa.null())
            for t in tables
        )
    ]
    joined = []
    for table in tables:
        columns = [
            _as(table[name], kind) if name in table.column_names else pa.nulls(len(table), kind)
            for name, kind in kinds.items()
        ]
        joined.append(pa.table(columns, names=list(kinds)))
    return pa.concat_tables(joined), texted


def join(out: Path, sources: list) -> list:
    """Write the metadata file for a merged dataset. Returns warnings.

    sources is [(metadata file, position offset, function renaming a shard)], in merge order.
    """
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    tables = []
    for file, offset, rename in sources:
        table = pq.read_table(file)
        index = table.column_names.index("mds_index")
        table = table.set_column(index, "mds_index", pc.add(table["mds_index"], pa.scalar(offset)))
        shards = [None if s is None else rename(s) for s in table["shard"].to_pylist()]
        table = table.set_column(
            table.column_names.index("shard"), "shard", pa.array(shards, type=pa.string())
        )
        tables.append(table)
    table, texted = concat(tables)
    _write(table, out / FILE)
    return _warnings(table.select([]), texted)


def describe(out: Path, fmt: str, records: list) -> list:
    """Write the metadata file of a finished dataset from its rows, in order. Returns warnings."""
    table, _ = place(part_table(records), 0, shards_of(out, None, fmt))
    _write(table, out / FILE)
    return _warnings(table, [])


def read(path, columns=None):
    import pyarrow.parquet as pq

    file = find(path)
    if file is None:
        return None
    return pq.read_table(file, columns=columns)

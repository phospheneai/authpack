"""Write the metadata file for a finished dataset that has none (made by an older authpack)."""

from dataclasses import dataclass, field
from pathlib import Path

from authpack import metadata
from authpack.errors import AuthpackError
from authpack.merge import load_dataset
from authpack.verify import _mds_samples, _parquet_samples

SHOWN = 3


@dataclass
class DescribeResult:
    output: Path
    rows: int
    warnings: list = field(default_factory=list)
    already_described: bool = False


def describe(dataset) -> DescribeResult:
    """Read every row of a finished dataset once and write its metadata file.

    Its source column stays empty: an older dataset doesn't record where its rows came from.
    The bad files convert reported are listed as left out, with their reason; files skipped for
    other reasons (unsupported types, CSV rows with no file) weren't recorded, so they aren't.
    """
    path = Path(dataset)
    if not path.is_dir():
        raise AuthpackError(f"dataset not found: {path}")
    found = load_dataset(path)
    if metadata.find(path) is not None:
        return DescribeResult(path, found.info["samples"], already_described=True)
    fmt, problems, records = found.info["format"], [], []
    if fmt == "mds":
        rows = _mds_samples(path, problems)
    else:
        rows = _parquet_samples([file for file, _ in found.files], problems)
    for _, _, row in rows:
        records.append(metadata.sample_record(None, row, None))
    if problems:
        raise AuthpackError(
            f"{path} is damaged: {'; '.join(problems[:SHOWN])}. Run 'authpack verify {path}'"
        )
    if len(records) != found.info["samples"]:
        raise AuthpackError(
            f"{path} holds {len(records)} rows, but its records say {found.info['samples']}"
        )
    for error in found.info.get("errors", []):
        records.append(metadata.error_record(error["path"], error["error"]))
    try:
        warnings = metadata.describe(path, fmt, records)
    except (OSError, ValueError) as err:
        raise AuthpackError(f"cannot write {metadata.FILE}: {err}") from err
    return DescribeResult(path, len(records), warnings)

import importlib

import pytest
from streaming import StreamingDataset
from typer.testing import CliRunner

import authpack
from authpack import AuthpackError
from authpack.cli import app
from conftest import CLASSES, make_image, make_wav


def dataset(tmp_path, name, colors, to="mds", make=make_image, ext="jpg", **options):
    for color in colors:
        make(tmp_path / f"{name}_raw" / "cat" / f"{color}.{ext}", color)
    options.setdefault("classes", CLASSES)
    authpack.convert(tmp_path / f"{name}_raw", tmp_path / name, to=to, workers=1, **options)
    return tmp_path / name


def contents(path):
    return {p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def test_merge_mds(tmp_path):
    a = dataset(tmp_path, "a", [1, 2], shard_size="1kb")
    b = dataset(tmp_path, "b", [3, 4, 5])
    before = contents(a), contents(b)
    result = authpack.merge([a, b], tmp_path / "ab")
    assert result.samples == 5 and result.duplicates == 0 and not result.warnings
    assert (contents(a), contents(b)) == before
    report = authpack.verify(tmp_path / "ab")
    assert report.ok and report.samples == 5

    merged = StreamingDataset(local=str(tmp_path / "ab"), shuffle=False, batch_size=1)
    originals = {p.read_bytes() for p in tmp_path.glob("?_raw/cat/*")}
    assert {merged[i]["data"] for i in range(merged.num_samples)} == originals
    assert not (tmp_path / "ab.merging").exists()


def test_merge_parquet_then_convert(tmp_path):
    a = dataset(tmp_path, "a", [1], to="parquet")
    b = dataset(tmp_path, "b", [2], to="parquet")
    authpack.merge([a, b], tmp_path / "ab")
    assert authpack.verify(tmp_path / "ab").samples == 2
    assert authpack.convert(tmp_path / "ab", tmp_path / "mds", workers=1).samples == 2


def test_merges_use_independent_staging_folders(tmp_path, monkeypatch):
    a = dataset(tmp_path, "a", [1], to="parquet")
    b = dataset(tmp_path, "b", [2], to="parquet")
    out = tmp_path / "ab"
    module = importlib.import_module("authpack.merge")
    copy = module._copy_files

    def competing_merge(datasets, staging, fmt):
        monkeypatch.setattr(module, "_copy_files", copy)
        authpack.merge([a, b], out)
        return copy(datasets, staging, fmt)

    monkeypatch.setattr(module, "_copy_files", competing_merge)
    with pytest.raises(AuthpackError, match="isn't empty"):
        authpack.merge([a, b], out)
    assert authpack.verify(out).ok
    assert not list(tmp_path.glob(".authpack-merge-*"))


def test_mds_shard_must_stay_within_dataset(tmp_path):
    a = dataset(tmp_path, "a", [1])
    b = dataset(tmp_path, "b", [2])
    shard = a / "part-00000" / "shard.00000.mds"
    outside = tmp_path / "shard.mds"
    shard.rename(outside)
    shard.symlink_to(outside)

    report = authpack.verify(a)
    assert not report.ok and any("outside the dataset" in problem for problem in report.problems)
    with pytest.raises(AuthpackError, match="outside the dataset"):
        authpack.merge([a, b], tmp_path / "ab")


def test_duplicates_are_kept_and_counted(tmp_path):
    a = dataset(tmp_path, "a", [1, 2])
    b = dataset(tmp_path, "b", [1, 3])  # cat/1.jpg is the same file, so the id is too
    result = authpack.merge([a, b], tmp_path / "ab")
    assert result.samples == 4 and result.duplicates == 1 and result.warnings
    assert authpack.verify(tmp_path / "ab").ok
    c = dataset(tmp_path, "c", [4])
    again = authpack.merge([tmp_path / "ab", c], tmp_path / "abc")  # a merge can be merged
    assert again.samples == 5 and authpack.verify(tmp_path / "abc").ok


@pytest.mark.parametrize(
    "options,difference",
    [
        ({"to": "parquet"}, "format"),
        ({"make": lambda p, c: make_wav(p), "ext": "wav"}, "type"),
        ({"classes": "dog,cat"}, "class names"),
    ],
)
def test_datasets_that_differ_are_rejected(tmp_path, options, difference):
    a = dataset(tmp_path, "a", [1])
    b = dataset(tmp_path, "b", [2], **options)
    with pytest.raises(AuthpackError, match=f"the {difference} differs"):
        authpack.merge([a, b], tmp_path / "ab")
    assert not (tmp_path / "ab").exists()


def test_merge_refuses_unsafe_paths(tmp_path):
    a = dataset(tmp_path, "a", [1])
    b = dataset(tmp_path, "b", [2])
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "keep.txt").write_text("keep")
    for inputs, out, message in [
        ([a], tmp_path / "x", "at least two"),
        ([a, a], tmp_path / "x", "twice"),
        ([a, b], a / "x", "contain each other"),
        ([a, b], tmp_path / "mine", "isn't empty"),
        ([a, tmp_path / "a_raw"], tmp_path / "x", "not an authpack dataset"),
    ]:
        with pytest.raises(AuthpackError, match=message):
            authpack.merge(inputs, out)
    assert (tmp_path / "mine" / "keep.txt").read_text() == "keep"


def test_merge_cli(tmp_path):
    a = dataset(tmp_path, "a", [1])
    b = dataset(tmp_path, "b", [2])
    r = CliRunner().invoke(app, ["merge", str(a), str(b), "--out", str(tmp_path / "ab")])
    assert r.exit_code == 0 and "done: 2 image samples" in r.output


def test_index_only_copies_nothing(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    a = dataset(tmp_path, "a", [1, 2]).rename(data / "a")
    b = dataset(tmp_path, "b", [3]).rename(data / "b")
    before = contents(a), contents(b)
    result = authpack.merge([a, b], index_only=True)
    assert result.output == data and result.samples == 3
    assert (contents(a), contents(b)) == before
    assert {p.name for p in data.iterdir()} == {"a", "b", "index.json", "_authpack_metadata.parquet", ".authpack"}
    assert authpack.verify(data).ok and authpack.verify(a).ok
    merged = StreamingDataset(local=str(data), shuffle=False, batch_size=1)
    assert len({merged[i]["data"] for i in range(merged.num_samples)}) == 3
    with pytest.raises(AuthpackError, match="already has a dataset"):
        authpack.merge([a, b], data, index_only=True)
    c = dataset(tmp_path, "c", [4])  # an index-only dataset can be merged like any other
    assert authpack.merge([data, c], tmp_path / "copy").samples == 4
    assert authpack.verify(tmp_path / "copy").ok


def test_index_only_redoes_its_own_unfinished_index(tmp_path):
    a = dataset(tmp_path, "a", [1])
    b = dataset(tmp_path, "b", [2])
    authpack.merge([a, b], index_only=True)
    (tmp_path / ".authpack" / "complete.json").unlink()
    assert authpack.merge([a, b], index_only=True).samples == 2


def test_index_only_refusals(tmp_path):
    a = dataset(tmp_path, "a", [1])
    b = dataset(tmp_path, "b", [2])
    p = dataset(tmp_path, "p", [3], to="parquet")
    q = dataset(tmp_path, "q", [4], to="parquet")
    (tmp_path / "other").mkdir()
    for inputs, out, message in [
        ([a, b], tmp_path / "other", "must be inside"),
        ([a, b], tmp_path / "missing", "existing folder"),
        ([a, a], None, "twice"),
        ([p, q], None, "is for MDS"),
    ]:
        with pytest.raises(AuthpackError, match=message):
            authpack.merge(inputs, out, index_only=True)
    with pytest.raises(AuthpackError, match="--out"):
        authpack.merge([a, b])
    assert not (tmp_path / "index.json").exists() and not (tmp_path / ".authpack").exists()


def test_index_only_cli(tmp_path):
    a = dataset(tmp_path, "a", [1])
    b = dataset(tmp_path, "b", [2])
    r = CliRunner().invoke(app, ["merge", str(a), str(b), "--index-only"])
    assert r.exit_code == 0 and "done: 2 image samples" in r.output

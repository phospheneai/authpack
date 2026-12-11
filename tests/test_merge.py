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

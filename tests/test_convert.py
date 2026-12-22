import importlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from streaming import StreamingDataset

import authpack
from authpack import AuthpackError
from conftest import CLASSES, make_image, make_video, make_wav


def read_mds(path):
    dataset = StreamingDataset(local=str(path), shuffle=False, batch_size=1)
    return [dataset[i] for i in range(dataset.num_samples)]


def by_source(rows, root):
    """Rows keyed by the input file they came from."""
    files = {p.read_bytes(): p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    return {files[row["data"]]: row for row in rows}


@pytest.mark.processes
def test_images_to_mds(images, tmp_path):
    csv = tmp_path / "meta.csv"
    csv.write_text("path,source,width,speaker\nDOG/phone/a.jpg,phone,999,\nnope.jpg,x,,\n")
    result = authpack.convert(images, tmp_path / "out", csv=csv, workers=2, shard_size="2kb", classes=CLASSES)
    assert result.samples == 6 and result.modality == "image" and not result.errors
    assert any("match no file" in w for w in result.warnings)
    assert any("file says 32" in w for w in result.warnings)

    rows = by_source(read_mds(tmp_path / "out"), images)
    assert len(list((tmp_path / "out").glob("part-*"))) > 1
    nested = rows["DOG/studio/v6/a.jpg"]
    assert (nested["label"], nested["label_name"]) == (1, "dog")
    assert nested["meta"] == {"width": 32, "height": 24, "subfolder": "studio/v6"}
    assert nested["ext"] == "jpg" and nested["modality"] == "image"
    assert rows["Cat/b.PNG"]["label"] == 0 and rows["Cat/b.PNG"]["ext"] == "png"
    # the file wins over the CSV, and empty CSV cells are left out
    assert rows["DOG/phone/a.jpg"]["meta"] == {
        "source": "phone",
        "width": 32,
        "height": 24,
        "subfolder": "phone",
    }
    assert len({row["id"] for row in rows.values()}) == 6
    assert authpack.verify(tmp_path / "out").ok


@pytest.mark.processes
def test_parquet_then_mds_keeps_every_column(images, tmp_path):
    authpack.convert(images, tmp_path / "pq", to="parquet", workers=2, classes=CLASSES)
    assert authpack.verify(tmp_path / "pq").ok
    table = pq.read_table(tmp_path / "pq").to_pylist()  # the folder reads as one dataset
    assert len(table) == 6

    result = authpack.convert(tmp_path / "pq", tmp_path / "mds", workers=1)
    assert result.samples == 6
    expected = {r["id"]: {**r, "meta": json.loads(r["meta"])} for r in table}
    assert {r["id"]: r for r in read_mds(tmp_path / "mds")} == expected
    assert authpack.verify(tmp_path / "mds").ok


def test_single_parquet_file_as_input(images, tmp_path):
    authpack.convert(images, tmp_path / "pq", to="parquet", workers=1, classes=CLASSES)
    result = authpack.convert(tmp_path / "pq" / "part-00000.parquet", tmp_path / "mds", workers=1)
    assert result.samples == 6


def test_one_class_is_label_zero(tmp_path):
    make_image(tmp_path / "raw" / "cat" / "a.jpg")
    authpack.convert(tmp_path / "raw", tmp_path / "out", workers=1, classes=CLASSES)
    assert read_mds(tmp_path / "out")[0]["label"] == 0


def test_custom_classes(tmp_path):
    for i, name in enumerate(["cat", "dog", "bird"]):
        make_image(tmp_path / "raw" / name / "a.jpg", i)
    authpack.convert(tmp_path / "raw", tmp_path / "out", classes="Cat,Dog,Bird")
    labels = {r["label_name"]: r["label"] for r in read_mds(tmp_path / "out")}
    assert labels == {"cat": 0, "dog": 1, "bird": 2}


@pytest.mark.parametrize(
    "name,make,expected",
    [
        ("a.wav", make_wav, {"sample_rate": 8000, "channels": 1, "duration": 0.5}),
        ("a.mp4", make_video, {"width": 64, "height": 48, "fps": 10.0, "codec": "mpeg4"}),
        (
            "a.webm",
            lambda p: make_video(p, codec="libvpx"),
            {"width": 64, "height": 48, "codec": "vp8"},
        ),
    ],
)
def test_audio_and_video(tmp_path, name, make, expected):
    make(tmp_path / "raw" / "dog" / name)
    result = authpack.convert(tmp_path / "raw", tmp_path / "out", workers=1, classes=CLASSES)
    (row,) = read_mds(tmp_path / "out")
    assert row["data"] == (tmp_path / "raw" / "dog" / name).read_bytes()
    assert result.modality == ("audio" if name.endswith("wav") else "video")
    assert expected.items() <= row["meta"].items()


def test_wrong_inputs_are_rejected(images, tmp_path):
    with pytest.raises(AuthpackError, match="expected only audio"):
        authpack.convert(images, tmp_path / "out", modality="audio", classes=CLASSES)
    make_wav(images / "cat" / "z.wav")
    with pytest.raises(AuthpackError, match="mixes"):
        authpack.convert(images, tmp_path / "out", classes=CLASSES)
    make_image(images / "reel" / "a.jpg")
    with pytest.raises(AuthpackError, match="unknown class folder.*reel"):
        authpack.convert(images, tmp_path / "out", classes=CLASSES)
    with pytest.raises(AuthpackError, match="contain each other"):
        authpack.convert(images, images / "out", classes=CLASSES)
    assert not (tmp_path / "out").exists()


@pytest.mark.processes
def test_bad_files_are_skipped_and_logged(images, tmp_path):
    (images / "DOG" / "broken.jpg").write_bytes(b"not a jpeg")
    (images / "DOG" / "empty.jpg").write_bytes(b"")
    report = authpack.scan(images, classes=CLASSES)
    assert report.counts == {"cat": 3, "dog": 3}
    assert set(report.bad) == {"DOG/broken.jpg", "DOG/empty.jpg"}
    assert report.skipped["notes.txt"] == "unsupported file type"

    result = authpack.convert(images, tmp_path / "out", workers=1, classes=CLASSES)
    assert result.samples == 6
    logged = (tmp_path / "out" / "_errors.jsonl").read_text().splitlines()
    assert {json.loads(line)["path"] for line in logged} == {"DOG/broken.jpg", "DOG/empty.jpg"}
    assert authpack.verify(tmp_path / "out").ok

    with pytest.raises(AuthpackError, match="max errors"):
        authpack.convert(images, tmp_path / "strict", max_errors=1, workers=1, classes=CLASSES)


def interrupt(out: Path):
    """Make a finished output look like one that stopped before its last part."""
    state = out / ".authpack"
    (state / "complete.json").unlink()
    last = max((state / "done").glob("*.json"), key=lambda p: int(p.stem))
    last.unlink()
    (out / "index.json").unlink()


def test_resume_rules(images, tmp_path):
    out = tmp_path / "out"
    options = {"shard_size": "2kb", "workers": 1}
    authpack.convert(images, out, **options, classes=CLASSES)
    assert authpack.convert(images, out, **options, classes=CLASSES).already_complete
    assert authpack.convert(images, out, resume=True, **options, classes=CLASSES).already_complete

    kept = out / "part-00000" / "shard.00000.mds"
    modified = kept.stat().st_mtime_ns
    interrupt(out)
    with pytest.raises(AuthpackError, match="--resume"):
        authpack.convert(images, out, **options, classes=CLASSES)
    with pytest.raises(AuthpackError, match="unfinished"):
        authpack.verify(out)
    result = authpack.convert(images, out, resume=True, **options, classes=CLASSES)
    assert result.samples == 6 and kept.stat().st_mtime_ns == modified
    assert authpack.verify(out).ok

    with pytest.raises(AuthpackError, match="shard_size was 2048"):
        authpack.convert(images, out, resume=True, shard_size="4kb", classes=CLASSES)
    make_image(images / "cat" / "new.jpg", 9)
    with pytest.raises(AuthpackError, match="1 input file.* added"):
        authpack.convert(images, out, resume=True, **options, classes=CLASSES)


def test_other_peoples_files_are_left_alone(images, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "mine.txt").write_text("keep")
    with pytest.raises(AuthpackError, match="did not write"):
        authpack.convert(images, out, resume=True, classes=CLASSES)
    assert [p.name for p in out.iterdir()] == ["mine.txt"]


@pytest.mark.parametrize("fmt", ["mds", "parquet"])
@pytest.mark.parametrize("missing", [True, False], ids=["missing", "truncated"])
def test_resume_rebuilds_an_incomplete_artifact(images, tmp_path, fmt, missing):
    out = tmp_path / "out"
    options = {"to": fmt, "workers": 1, "classes": CLASSES}
    authpack.convert(images, out, **options)
    (out / ".authpack" / "complete.json").unlink()
    artifact = (
        out / "part-00000" / "shard.00000.mds" if fmt == "mds" else out / "part-00000.parquet"
    )
    if missing:
        artifact.unlink()
    else:
        artifact.write_bytes(b"truncated")
    assert authpack.convert(images, out, resume=True, **options).samples == 6
    assert artifact.is_file() and authpack.verify(out).ok


def test_verify_finds_damage(images, tmp_path):
    authpack.convert(images, tmp_path / "out", workers=1, classes=CLASSES)
    shard = tmp_path / "out" / "part-00000" / "shard.00000.mds"
    content = bytearray(shard.read_bytes())
    at = content.index(b"JFIF")
    content[at] ^= 1
    shard.write_bytes(bytes(content))
    report = authpack.verify(tmp_path / "out")
    assert not report.ok and any("sha256" in p for p in report.problems)


def test_verify_rejects_unsafe_mds_encoding(images, tmp_path):
    out = tmp_path / "out"
    authpack.convert(images, out, workers=1, classes=CLASSES)
    index_file = out / "index.json"
    index = json.loads(index_file.read_text())
    shard = index["shards"][0]
    shard["column_encodings"][shard["column_names"].index("data")] = "pkl"
    index_file.write_text(json.dumps(index))

    report = authpack.verify(out)
    assert not report.ok and any("unsafe type" in problem for problem in report.problems)


def test_class_names_are_needed(images, tmp_path):
    with pytest.raises(AuthpackError, match="class names are needed"):
        authpack.convert(images, tmp_path / "out")
    with pytest.raises(AuthpackError, match="class names are needed"):
        authpack.scan(images)
    assert not (tmp_path / "out").exists()


def _plan_items(counts, sizes=100):
    items = {}
    for label, count in enumerate(counts):
        for i in range(count):
            key = f"c{label}/{i}.png"
            items[key] = {"size": sizes, "label": label, "subfolder": ""}
    return items


def test_stratify_spreads_classes_across_parts():
    c = importlib.import_module("authpack.convert")

    items = _plan_items([60, 20])
    size = 100 + c.writers.SAMPLE_OVERHEAD
    parts = c._plan_parts(items, size * 8, stratify=True)
    assert sorted(k for p in parts for k in p) == sorted(items)
    for part in parts[:-1]:
        rare = sum(items[k]["label"] == 1 for k in part)
        assert rare == 2  # 25% of 8
    assert parts == c._plan_parts(items, size * 8, stratify=True)  # deterministic


def test_pair_keeps_same_named_files_together():
    c = importlib.import_module("authpack.convert")

    items = _plan_items([10, 10])
    size = 100 + c.writers.SAMPLE_OVERHEAD
    parts = c._plan_parts(items, size * 6, pair=True)
    for part in parts:
        stems = sorted(k.split("/")[1] for k in part)
        assert all(stems.count(s) == 2 for s in stems)
        assert sum(items[k]["label"] == 0 for k in part) == sum(items[k]["label"] == 1 for k in part)


@pytest.mark.processes
def test_pair_end_to_end_and_parquet_input_rejected(tmp_path):
    for i in range(4):
        make_image(tmp_path / "in" / "cat" / f"{i}.png", i)
        make_image(tmp_path / "in" / "dog" / f"{i}.jpg", i + 1)
    result = authpack.convert(
        tmp_path / "in", tmp_path / "out", classes="cat,dog", pair=True, workers=1, shard_size="2kb"
    )
    assert result.samples == 8 and not result.warnings
    assert authpack.verify(tmp_path / "out").ok
    authpack.convert(tmp_path / "in", tmp_path / "pq", to="parquet", classes="cat,dog", workers=1)
    with pytest.raises(AuthpackError, match="raw folders"):
        authpack.convert(tmp_path / "pq", tmp_path / "x", pair=True)
    assert authpack.convert(tmp_path / "pq", tmp_path / "y", stratify=True, workers=1).samples == 8

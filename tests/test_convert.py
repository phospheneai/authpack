import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from streaming import StreamingDataset

import authpack
from authpack import AuthpackError
from conftest import make_image, make_video, make_wav


def read_mds(path):
    dataset = StreamingDataset(local=str(path), shuffle=False, batch_size=1)
    return [dataset[i] for i in range(dataset.num_samples)]


def by_source(rows, root):
    """Rows keyed by the input file they came from."""
    files = {p.read_bytes(): p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    return {files[row["data"]]: row for row in rows}


def test_images_to_mds(images, tmp_path):
    csv = tmp_path / "meta.csv"
    csv.write_text("path,generator,width,speaker\nFAKE/flux/a.jpg,flux,999,\nnope.jpg,x,,\n")
    result = authpack.convert(images, tmp_path / "out", csv=csv, workers=2, shard_size="2kb")
    assert result.samples == 6 and result.modality == "image" and not result.errors
    assert any("match no file" in w for w in result.warnings)
    assert any("file says 32" in w for w in result.warnings)

    rows = by_source(read_mds(tmp_path / "out"), images)
    assert len(list((tmp_path / "out").glob("part-*"))) > 1
    nested = rows["FAKE/midjourney/v6/a.jpg"]
    assert (nested["label"], nested["label_name"]) == (1, "fake")
    assert nested["meta"] == {"width": 32, "height": 24, "subfolder": "midjourney/v6"}
    assert nested["ext"] == "jpg" and nested["modality"] == "image"
    assert rows["Real/b.PNG"]["label"] == 0 and rows["Real/b.PNG"]["ext"] == "png"
    # the file wins over the CSV, and empty CSV cells are left out
    assert rows["FAKE/flux/a.jpg"]["meta"] == {
        "generator": "flux",
        "width": 32,
        "height": 24,
        "subfolder": "flux",
    }
    assert len({row["id"] for row in rows.values()}) == 6
    assert authpack.verify(tmp_path / "out").ok


def test_parquet_then_mds_keeps_every_column(images, tmp_path):
    authpack.convert(images, tmp_path / "pq", to="parquet", workers=2)
    assert authpack.verify(tmp_path / "pq").ok
    table = pq.read_table(tmp_path / "pq").to_pylist()  # the folder reads as one dataset
    assert len(table) == 6

    result = authpack.convert(tmp_path / "pq", tmp_path / "mds", workers=1)
    assert result.samples == 6
    expected = {r["id"]: {**r, "meta": json.loads(r["meta"])} for r in table}
    assert {r["id"]: r for r in read_mds(tmp_path / "mds")} == expected
    assert authpack.verify(tmp_path / "mds").ok


def test_single_parquet_file_as_input(images, tmp_path):
    authpack.convert(images, tmp_path / "pq", to="parquet", workers=1)
    result = authpack.convert(tmp_path / "pq" / "part-00000.parquet", tmp_path / "mds", workers=1)
    assert result.samples == 6


def test_real_only_is_label_zero(tmp_path):
    make_image(tmp_path / "raw" / "real" / "a.jpg")
    authpack.convert(tmp_path / "raw", tmp_path / "out", workers=1)
    assert read_mds(tmp_path / "out")[0]["label"] == 0


def test_custom_classes(tmp_path):
    for i, name in enumerate(["real", "faceswap", "generated"]):
        make_image(tmp_path / "raw" / name / "a.jpg", i)
    authpack.convert(tmp_path / "raw", tmp_path / "out", classes="Real,FaceSwap,Generated")
    labels = {r["label_name"]: r["label"] for r in read_mds(tmp_path / "out")}
    assert labels == {"real": 0, "faceswap": 1, "generated": 2}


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
    make(tmp_path / "raw" / "fake" / name)
    result = authpack.convert(tmp_path / "raw", tmp_path / "out", workers=1)
    (row,) = read_mds(tmp_path / "out")
    assert row["data"] == (tmp_path / "raw" / "fake" / name).read_bytes()
    assert result.modality == ("audio" if name.endswith("wav") else "video")
    assert expected.items() <= row["meta"].items()


def test_wrong_inputs_are_rejected(images, tmp_path):
    with pytest.raises(AuthpackError, match="expected only audio"):
        authpack.convert(images, tmp_path / "out", modality="audio")
    make_wav(images / "real" / "z.wav")
    with pytest.raises(AuthpackError, match="mixes"):
        authpack.convert(images, tmp_path / "out")
    make_image(images / "reel" / "a.jpg")
    with pytest.raises(AuthpackError, match="unknown class folder.*reel"):
        authpack.convert(images, tmp_path / "out")
    with pytest.raises(AuthpackError, match="contain each other"):
        authpack.convert(images, images / "out")
    assert not (tmp_path / "out").exists()


def test_bad_files_are_skipped_and_logged(images, tmp_path):
    (images / "FAKE" / "broken.jpg").write_bytes(b"not a jpeg")
    (images / "FAKE" / "empty.jpg").write_bytes(b"")
    report = authpack.scan(images)
    assert report.counts == {"real": 3, "fake": 3}
    assert set(report.bad) == {"FAKE/broken.jpg", "FAKE/empty.jpg"}
    assert report.skipped["notes.txt"] == "unsupported file type"

    result = authpack.convert(images, tmp_path / "out", workers=1)
    assert result.samples == 6
    logged = (tmp_path / "out" / "_errors.jsonl").read_text().splitlines()
    assert {json.loads(line)["path"] for line in logged} == {"FAKE/broken.jpg", "FAKE/empty.jpg"}
    assert authpack.verify(tmp_path / "out").ok

    with pytest.raises(AuthpackError, match="max errors"):
        authpack.convert(images, tmp_path / "strict", max_errors=1, workers=1)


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
    authpack.convert(images, out, **options)
    assert authpack.convert(images, out, **options).already_complete
    assert authpack.convert(images, out, resume=True, **options).already_complete

    kept = out / "part-00000" / "shard.00000.mds"
    modified = kept.stat().st_mtime_ns
    interrupt(out)
    with pytest.raises(AuthpackError, match="--resume"):
        authpack.convert(images, out, **options)
    with pytest.raises(AuthpackError, match="unfinished"):
        authpack.verify(out)
    result = authpack.convert(images, out, resume=True, **options)
    assert result.samples == 6 and kept.stat().st_mtime_ns == modified
    assert authpack.verify(out).ok

    with pytest.raises(AuthpackError, match="shard_size was 2048"):
        authpack.convert(images, out, resume=True, shard_size="4kb")
    make_image(images / "real" / "new.jpg", 9)
    with pytest.raises(AuthpackError, match="1 input file.* added"):
        authpack.convert(images, out, resume=True, **options)


def test_other_peoples_files_are_left_alone(images, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "mine.txt").write_text("keep")
    with pytest.raises(AuthpackError, match="did not write"):
        authpack.convert(images, out, resume=True)
    assert [p.name for p in out.iterdir()] == ["mine.txt"]


def test_verify_finds_damage(images, tmp_path):
    authpack.convert(images, tmp_path / "out", workers=1)
    shard = tmp_path / "out" / "part-00000" / "shard.00000.mds"
    content = bytearray(shard.read_bytes())
    at = content.index(b"JFIF")
    content[at] ^= 1
    shard.write_bytes(bytes(content))
    report = authpack.verify(tmp_path / "out")
    assert not report.ok and any("sha256" in p for p in report.problems)

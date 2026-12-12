"""Regression tests for bugs found by review."""

import os
import subprocess
import sys
import time
from enum import Flag
from types import SimpleNamespace

import psutil
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

import authpack
from authpack import AuthpackError, media, runner
from conftest import CLASSES, make_image


def test_resume_retries_files_that_failed(tmp_path):
    for i in range(3):
        make_image(tmp_path / "raw" / "cat" / f"{i}.jpg", i)
    locked = tmp_path / "raw" / "cat" / "1.jpg"
    locked.chmod(0)
    if os.access(locked, os.R_OK):
        pytest.skip("permissions are not enforced for this user")
    with pytest.raises(AuthpackError, match="max errors"):
        authpack.convert(tmp_path / "raw", tmp_path / "out", workers=1, max_errors=0, classes=CLASSES)
    locked.chmod(0o644)
    result = authpack.convert(tmp_path / "raw", tmp_path / "out", workers=1, resume=True, classes=CLASSES)
    assert result.samples == 3 and not result.errors
    assert not (tmp_path / "out" / "_errors.jsonl").exists()


@pytest.mark.parametrize(
    "option", [{"workers": 0}, {"reserve_memory": "lots"}, {"max_errors": -1}]
)
def test_a_bad_option_writes_nothing(images, tmp_path, option):
    with pytest.raises(AuthpackError):
        authpack.convert(images, tmp_path / "out", **option, classes=CLASSES)
    assert not (tmp_path / "out").exists()


def test_linked_folders_are_all_read_but_loops_end(tmp_path):
    make_image(tmp_path / "shared" / "a.jpg")
    for name in ("cat", "dog"):
        (tmp_path / "raw" / name).mkdir(parents=True)
        (tmp_path / "raw" / name / "x").symlink_to(tmp_path / "shared")
    (tmp_path / "shared" / "loop").symlink_to(tmp_path / "shared")
    assert authpack.scan(tmp_path / "raw", classes=CLASSES).counts == {"cat": 1, "dog": 1}


def test_csv_encoding_and_accents(tmp_path):
    make_image(tmp_path / "raw" / "cat" / "Jose\u0301.jpg")  # decomposed, as some disks store it
    csv = tmp_path / "m.csv"
    csv.write_text("path,speaker\ncat/Jos\u00e9.jpg,a\n", encoding="utf-8")
    assert not authpack.scan(tmp_path / "raw", csv=csv, classes=CLASSES).warnings
    csv.write_bytes("path,speaker\ncat/a.jpg,Jos\u00e9\n".encode("latin-1"))
    with pytest.raises(AuthpackError, match="UTF-8"):
        authpack.scan(tmp_path / "raw", csv=csv, classes=CLASSES)


def edited_parquet(tmp_path, column, value):
    make_image(tmp_path / "raw" / "cat" / "a.jpg", 1)
    make_image(tmp_path / "raw" / "cat" / "b.jpg", 2)
    authpack.convert(tmp_path / "raw", tmp_path / "pq", to="parquet", workers=1, classes=CLASSES)
    table = pq.read_table(tmp_path / "pq" / "part-00000.parquet")
    values = table.column(column).to_pylist()
    values[0] = value
    changed = pa.array(values, type=table.schema.field(column).type)
    table = table.set_column(table.column_names.index(column), column, changed)
    pq.write_table(table, tmp_path / "edited.parquet")
    return authpack.convert(tmp_path / "edited.parquet", tmp_path / "mds", workers=1)


def test_parquet_label_name_is_lowercased(tmp_path):
    assert edited_parquet(tmp_path, "label_name", "Cat").samples == 2
    assert authpack.verify(tmp_path / "mds").ok


@pytest.mark.parametrize("column,value", [("meta", "oops"), ("meta", "[1]"), ("id", None)])
def test_a_bad_parquet_row_is_skipped(tmp_path, column, value):
    result = edited_parquet(tmp_path, column, value)
    assert result.samples == 1 and len(result.errors) == 1


@pytest.mark.parametrize(
    "metadata,modality,message",
    [
        (b'{"cat": 0}', "image", "authpack.classes"),
        (b"bad json", "image", "cannot read"),
        (b'["cat"]', "other", "unsupported Parquet modalities"),
    ],
)
def test_invalid_parquet_metadata_fails_before_writing(
    images, tmp_path, metadata, modality, message
):
    packed = tmp_path / "packed"
    authpack.convert(images, packed, to="parquet", workers=1, classes=CLASSES)
    table = pq.read_table(packed / "part-00000.parquet")
    table = table.set_column(
        table.column_names.index("modality"), "modality", pa.array([modality] * table.num_rows)
    )
    path = tmp_path / "input.parquet"
    pq.write_table(table.replace_schema_metadata({b"authpack.classes": metadata}), path)

    out = tmp_path / "out"
    with pytest.raises(AuthpackError, match=message):
        authpack.convert(path, out, workers=1)
    assert not out.exists()


def test_a_truncated_image_is_bad(tmp_path):
    path = tmp_path / "raw" / "cat" / "a.jpg"
    path.parent.mkdir(parents=True)
    Image.effect_noise((600, 600), 90).convert("RGB").save(path)
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    assert list(authpack.scan(tmp_path / "raw", classes=CLASSES).bad) == ["cat/a.jpg"]


@pytest.mark.parametrize("use_flag", [False, True], ids=["integer", "enum"])
def test_cover_art_is_not_video(use_flag):
    disposition = Flag("Disposition", {"ATTACHED_PIC": media.ATTACHED_PIC}) if use_flag else int
    streams = [SimpleNamespace(disposition=disposition(d)) for d in (media.ATTACHED_PIC, 0)]
    container = SimpleNamespace(streams=SimpleNamespace(video=streams))
    assert media._video_streams(container) == [streams[1]]


def runs_out_of_memory_once(task):
    flag = os.path.join(task["state"], "failed")
    if not os.path.exists(flag):
        open(flag, "w").close()
        raise MemoryError


def test_out_of_memory_is_retried(tmp_path):
    (tmp_path / "current").mkdir()
    done = []
    task = {"index": 0, "state": str(tmp_path), "skip": []}
    runner.run_parts(runs_out_of_memory_once, [task], 2, tmp_path, done.append)
    assert done == [task]


def test_workers_exit_when_the_parent_is_killed(tmp_path):
    script = tmp_path / "parent.py"
    script.write_text(
        "import sys, time\n"
        "from authpack import runner\n"
        "if __name__ == '__main__':\n"
        "    pool = runner._pool(2)\n"
        "    [pool.submit(time.sleep, 60) for _ in range(2)]\n"
        "    time.sleep(60)\n"
    )
    parent = subprocess.Popen([sys.executable, str(script)])
    try:
        for _ in range(200):
            children = psutil.Process(parent.pid).children()
            if len(children) >= 3:  # two workers and the resource tracker
                break
            time.sleep(0.1)
        time.sleep(1)
    finally:
        parent.kill()
        parent.wait()
    _, alive = psutil.wait_procs(children, timeout=15)
    for process in alive:
        process.kill()
    assert not alive

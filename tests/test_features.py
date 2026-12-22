"""The metadata file, subset, Parquet with its own columns, verify against a source, pair rows,
and Parquet input from the Hugging Face Hub."""

import datetime
import json
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fsspec.implementations.local import LocalFileSystem
from typer.testing import CliRunner

import authpack
from authpack import AuthpackError, source
from authpack.cli import app
from authpack.metadata import FILE
from conftest import CLASSES, make_image
from test_convert import read_mds


def meta(path):
    return pq.read_table(authpack.metadata.find(path)).to_pylist()


def image_bytes(tmp_path, color, name="x.png"):
    path = tmp_path / "bytes" / f"{color}-{name}"
    make_image(path, color)
    return path.read_bytes()


def test_metadata_lists_every_source_row(images, tmp_path):
    (images / "Cat" / "empty.jpg").write_bytes(b"")
    (images / "DOG" / "broken.jpg").write_bytes(b"not an image")
    csv = tmp_path / "meta.csv"
    csv.write_text("path,year,label\nCat/b.PNG,2024,cat\nDOG/d.jpg,2025,dog\nnope.jpg,2023,\n")
    out = tmp_path / "out"
    result = authpack.convert(images, out, classes=CLASSES, csv=csv, shard_size="2kb")
    assert result.samples == 6

    rows = {r["source"]: r for r in meta(out)}
    written = [r for r in rows.values() if r["mds_index"] is not None]
    assert sorted(r["mds_index"] for r in written) == list(range(6))
    assert all(r["error"] is None and r["shard"] for r in written)
    assert rows["Cat/b.PNG"]["year"] == "2024" and rows["Cat/b.PNG"]["meta_label"] == "cat"
    assert rows["Cat/b.PNG"]["width"] == 32 and rows["Cat/b.PNG"]["label_name"] == "cat"
    assert rows["DOG/studio/v6/a.jpg"]["subfolder"] == "studio/v6"
    # left out, with the reason and no position
    assert rows["Cat/empty.jpg"]["error"] == "empty file" and rows["Cat/empty.jpg"]["label"] == 0
    assert rows["DOG/broken.jpg"]["mds_index"] is None and rows["DOG/broken.jpg"]["label"] == 1
    assert rows["notes.txt"]["error"] == "unsupported file type"
    assert rows["nope.jpg"]["error"] == "no such file" and rows["nope.jpg"]["year"] == "2023"

    by_position = {r["mds_index"]: r for r in written}
    for i, sample in enumerate(read_mds(out)):
        assert (sample["id"], sample["sha256"]) == (by_position[i]["id"], by_position[i]["sha256"])
    assert authpack.verify(out).ok


def test_verify_catches_metadata_that_does_not_match(images, tmp_path):
    out = tmp_path / "out"
    authpack.convert(images, out, classes=CLASSES)
    table = pq.read_table(out / FILE)
    ids = table["id"].to_pylist()
    ids[0], ids[1] = ids[1], ids[0]
    pq.write_table(table.set_column(table.column_names.index("id"), "id", pa.array(ids)), out / FILE)
    report = authpack.verify(out)
    assert not report.ok and any(f"{FILE} says" in p for p in report.problems)


def test_merge_joins_metadata(images, tmp_path):
    data = tmp_path / "data"
    authpack.convert(images, data / "a", classes=CLASSES, shard_size="2kb")
    authpack.convert(images, data / "b", classes=CLASSES, to="parquet")
    authpack.convert(images, data / "c", classes=CLASSES)

    copied = authpack.merge([data / "a", data / "c"], tmp_path / "copy")
    rows = [r for r in meta(tmp_path / "copy") if r["mds_index"] is not None]
    assert sorted(r["mds_index"] for r in rows) == list(range(12))
    assert all((tmp_path / "copy" / r["shard"]).is_file() for r in rows)
    assert copied.samples == 12 and authpack.verify(tmp_path / "copy").ok

    authpack.merge([data / "a", data / "c"], index_only=True)
    rows = [r for r in meta(data) if r["mds_index"] is not None]
    assert {r["shard"].split("/")[0] for r in rows} == {"a", "c"}
    assert all((data / r["shard"]).is_file() for r in rows)
    assert authpack.verify(data).ok


def test_verify_against_a_source(images, tmp_path):
    out = tmp_path / "out"
    authpack.convert(images, out, classes=CLASSES)
    good = tmp_path / "good.csv"
    lines = ["path,label"] + [
        f"{p.relative_to(images).as_posix()},{p.relative_to(images).parts[0].lower()}"
        for p in sorted(images.rglob("*"))
        if p.suffix.lower() in (".jpg", ".png")
    ]
    good.write_text("\n".join(lines) + "\n")
    report = authpack.verify(out, source_file=good)
    assert report.ok and report.checked_against_source == 6

    bad = tmp_path / "bad.csv"
    bad.write_text(good.read_text().replace("DOG/d.jpg,dog", "DOG/d.jpg,cat") + "extra.jpg,cat\n")
    report = authpack.verify(out, source_file=bad)
    assert any("label differs: DOG/d.jpg" in p for p in report.problems)
    assert any("not in the dataset" in p for p in report.problems)

    numbers = tmp_path / "numbers.parquet"
    table = pq.read_table(out / FILE).select(["source", "label"])
    pq.write_table(table.rename_columns(["path", "label"]), numbers)
    report = authpack.verify(out, source_file=numbers)
    assert report.ok and report.left_out == 1  # notes.txt: left out at conversion, not a problem


def mapped_parquet(tmp_path, name="input.parquet"):
    rows = [
        {"image": {"bytes": image_bytes(tmp_path, 1), "path": "a.png"}, "label": "Cat", "key": "k1", "when": datetime.date(2025, 1, 2)},
        {"image": {"bytes": image_bytes(tmp_path, 2, "b.jpg"), "path": None}, "label": "1", "key": "k2", "when": datetime.date(2024, 5, 1)},
        {"image": {"bytes": b"garbage", "path": None}, "label": "0", "key": "k3", "when": None},
        {"image": {"bytes": image_bytes(tmp_path, 3), "path": "c.png"}, "label": "bird", "key": "k4", "when": None},
    ]
    path = tmp_path / name
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)
    return path


def test_parquet_with_its_own_columns(tmp_path):
    path = mapped_parquet(tmp_path)
    out = tmp_path / "out"
    result = authpack.convert(path, out, data_column="image", id_column="key", classes=CLASSES)
    assert result.samples == 2 and len(result.errors) == 2
    samples = {s["meta"]["key"]: s for s in read_mds(out)}
    assert samples["k1"]["label_name"] == "cat" and samples["k1"]["ext"] == "png"
    assert samples["k2"]["label"] == 1 and samples["k2"]["ext"] == "jpg"  # found from the bytes
    assert samples["k1"]["meta"]["when"] == "2025-01-02" and "image" not in samples["k1"]["meta"]

    rows = {r["key"]: r for r in meta(out)}
    assert rows["k3"]["mds_index"] is None and rows["k4"]["mds_index"] is None
    assert "not one of" in rows["k4"]["error"]
    assert rows["k1"]["source"] == "input.parquet:0" and rows["k3"]["source"] == "input.parquet:2"
    assert authpack.verify(out).ok

    # the source's own "id" column is kept as meta_id, and matched by that name
    renamed = tmp_path / "renamed.parquet"
    pq.write_table(pq.read_table(path).rename_columns(["image", "label", "id", "when"]), renamed)
    authpack.convert(renamed, tmp_path / "ids", data_column="image", classes=CLASSES)
    assert authpack.verify(tmp_path / "ids", source_file=renamed, key="id").checked_against_source == 2

    # k4's label isn't a class, so it was left out before a label was known: only k1-k3 compare
    checked = authpack.verify(out, source_file=path, key="key")
    assert checked.checked_against_source == 2
    # the two rows convert left out are counted, not reported as problems
    assert checked.ok and checked.left_out == 2


def test_parquet_columns_need_classes_and_known_columns(tmp_path):
    path = mapped_parquet(tmp_path)
    with pytest.raises(AuthpackError, match="--classes"):
        authpack.convert(path, tmp_path / "a", data_column="image")
    with pytest.raises(AuthpackError, match="no column 'pixels'"):
        authpack.convert(path, tmp_path / "b", data_column="pixels", classes=CLASSES)
    with pytest.raises(AuthpackError, match="--data-column"):
        authpack.convert(path, tmp_path / "c", classes=CLASSES)
    with pytest.raises(AuthpackError, match="go with --data-column"):
        authpack.convert(path, tmp_path / "d", label_column="label", classes=CLASSES)


def test_subset_copies_chosen_rows(images, tmp_path):
    out = tmp_path / "out"
    authpack.convert(images, out, classes=CLASSES, shard_size="2kb")
    rows = {r["source"]: r for r in meta(out) if r["mds_index"] is not None}
    chosen = [rows["Cat/b.PNG"]["mds_index"], rows["DOG/d.jpg"]["mds_index"]]
    listing = tmp_path / "rows.txt"
    listing.write_text(f"mds_index\n{chosen[0]}\n{rows['DOG/phone/a.jpg']['id']}\n\n{chosen[1]}\n")

    result = authpack.subset(out, tmp_path / "small", rows=listing)
    assert result.samples == 3 and result.report.ok
    copied = {s["sha256"]: s for s in read_mds(tmp_path / "small")}
    original = {s["sha256"]: s for s in read_mds(out)}
    for sha, sample in copied.items():
        assert sample == original[sha]
    sources = {r["source"] for r in meta(tmp_path / "small")}
    assert sources == {"Cat/b.PNG", "DOG/d.jpg", "DOG/phone/a.jpg"}

    again = authpack.subset(out, tmp_path / "small", rows=listing)
    assert again.already_complete
    with pytest.raises(AuthpackError, match="not in"):
        authpack.subset(out, tmp_path / "x", rows=[999, "nope"])
    with pytest.raises(AuthpackError, match="empty"):
        authpack.subset(out, tmp_path / "y", rows=[])


def test_subset_of_a_parquet_dataset(images, tmp_path):
    out = tmp_path / "pq"
    authpack.convert(images, out, classes=CLASSES, to="parquet")
    result = authpack.subset(out, tmp_path / "small", rows=[0, 5, 2], to="parquet")
    assert result.samples == 3 and authpack.verify(tmp_path / "small").ok


def paired_folder(tmp_path):
    root = tmp_path / "in"
    for i in range(3):
        make_image(root / "cat" / f"{i}.png", i)
        make_image(root / "dog" / f"{i}.jpg", i + 10)
    make_image(root / "cat" / "alone.png", 20)
    return root


def test_pair_rows(tmp_path):
    root = paired_folder(tmp_path)
    out = tmp_path / "out"
    result = authpack.convert(root, out, classes=CLASSES, pair_row="dog,cat")
    assert result.samples == 3 and any("no single partner" in w for w in result.warnings)
    for row in read_mds(out):
        assert row["label_name"] == "dog" and row["pair_label_name"] == "cat"
        assert row["ext"] == "jpg" and row["pair_ext"] == "png"
        assert row["data"] != row["pair_data"]
    rows = {r["source"]: r for r in meta(out)}
    assert rows["dog/1.jpg"]["pair_source"] == "cat/1.png"
    assert rows["cat/alone.png"]["mds_index"] is None
    assert authpack.verify(out).ok
    info = json.loads((out / ".authpack" / "complete.json").read_text())
    assert info["layout"] == "pair" and info["pair_classes"] == ["dog", "cat"]

    small = authpack.subset(out, tmp_path / "small", rows=[0, 2])
    assert small.samples == 2 and all("pair_data" in r for r in read_mds(tmp_path / "small"))

    authpack.convert(root, tmp_path / "pq", classes=CLASSES, pair_row="dog,cat", to="parquet")
    again = authpack.convert(tmp_path / "pq", tmp_path / "mds")
    assert again.samples == 3 and authpack.verify(tmp_path / "mds").ok

    authpack.convert(root, tmp_path / "single", classes=CLASSES)
    with pytest.raises(AuthpackError, match="row layout"):
        authpack.merge([out, tmp_path / "single"], tmp_path / "merged")


def test_pair_row_names_both_classes(tmp_path):
    root = paired_folder(tmp_path)
    with pytest.raises(AuthpackError, match="--pair-row"):
        authpack.convert(root, tmp_path / "a", classes=CLASSES, pair_row="dog,bird")
    with pytest.raises(AuthpackError, match="--pair-row"):
        authpack.convert(root, tmp_path / "b", classes=CLASSES, pair_row="dog")


class LocalHub(LocalFileSystem):
    """hf://datasets/<owner>/<name> backed by a local folder."""

    root = None

    def _local(self, path):
        return str(self.root / path)

    def find(self, path, detail=False, **kwargs):
        found = super().find(self._local(path), detail=True)
        return {
            name[len(str(self.root)) + 1 :]: {**info, "blob_id": f"sha-{info['size']}"}
            for name, info in found.items()
        }

    def info(self, path, **kwargs):
        return super().info(self._local(path))

    def open(self, path, mode="rb", **kwargs):
        return super().open(self._local(path), mode)


def test_parquet_from_the_hub(tmp_path, monkeypatch):
    repo = tmp_path / "hub" / "datasets" / "someone" / "things" / "data"
    repo.mkdir(parents=True)
    mapped_parquet(tmp_path, "x.parquet").rename(repo / "train-0.parquet")
    LocalHub.root = tmp_path / "hub"
    monkeypatch.setattr(source, "_hub", LocalHub)

    out = tmp_path / "out"
    url = "hf://datasets/someone/things/data"
    result = authpack.convert(url, out, data_column="image", classes=CLASSES)
    assert result.samples == 2 and authpack.verify(out).ok
    assert {r["source"] for r in meta(out)} >= {"train-0.parquet:0", "train-0.parquet:1"}
    assert authpack.convert(url, out, data_column="image", classes=CLASSES).already_complete


def test_cli_subset_and_verify_source(images, tmp_path):
    runner = CliRunner()
    out = str(tmp_path / "out")
    r = runner.invoke(app, ["convert", str(images), out, "--classes", CLASSES, "--workers", "1"])
    assert r.exit_code == 0, r.output
    rows = tmp_path / "rows.txt"
    rows.write_text("0\n1\n")
    r = runner.invoke(app, ["subset", out, str(tmp_path / "small"), "--rows", str(rows)])
    assert r.exit_code == 0 and "2 image samples" in r.output and "verified" in r.output
    csv = tmp_path / "labels.csv"
    csv.write_text("path,label\nCat/b.PNG,dog\n")
    r = runner.invoke(app, ["verify", out, "--source", str(csv)])
    assert r.exit_code == 1 and "label differs: Cat/b.PNG" in r.output


def sorted_parquet(tmp_path, groups=8, rows=4):
    """Rows sorted by class: the first half of the row groups all cat, the rest all dog."""
    table = []
    for g in range(groups):
        for r in range(rows):
            table.append({"image": image_bytes(tmp_path, g * rows + r), "label": "cat" if g < groups // 2 else "dog"})
    path = tmp_path / "sorted.parquet"
    pq.write_table(pa.Table.from_pylist(table), path, row_group_size=rows)
    return path


def test_stratify_parquet_mixes_row_groups(tmp_path):
    path = sorted_parquet(tmp_path)
    out = tmp_path / "out"
    group = pq.ParquetFile(path).metadata.row_group(0).total_byte_size
    authpack.convert(path, out, data_column="image", classes=CLASSES, stratify=True, shard_size=group)
    parts = {}
    for row in meta(out):
        parts.setdefault(row["shard"].split("/")[0], []).append(row["label_name"])
    assert len(parts) == 2
    for labels in parts.values():
        assert labels.count("cat") == labels.count("dog") == 8
    order = [r["label_name"] for r in sorted(meta(out), key=lambda r: r["mds_index"])]
    assert "cat,cat,cat" not in ",".join(order) and "dog,dog,dog" not in ",".join(order)
    assert authpack.verify(out).ok


def test_parquet_pair_columns(tmp_path):
    rows = [
        {"one": image_bytes(tmp_path, i), "two": image_bytes(tmp_path, i + 50), "key": f"k{i}"}
        for i in range(3)
    ]
    rows.append({"one": image_bytes(tmp_path, 9), "two": None, "key": "k9"})
    path = tmp_path / "pairs.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path)
    out = tmp_path / "out"
    result = authpack.convert(
        path, out, data_column="one", pair_data_column="two", pair_row="dog,cat", classes=CLASSES
    )
    assert result.samples == 3 and len(result.errors) == 1
    for row in read_mds(out):
        assert (row["label_name"], row["pair_label_name"]) == ("dog", "cat")
        assert row["meta"]["key"].startswith("k") and row["data"] != row["pair_data"]
    rows = {r["key"]: r for r in meta(out)}
    assert rows["k0"]["pair_source"] == rows["k0"]["source"]
    assert "two" in rows["k9"]["error"] and rows["k9"]["mds_index"] is None
    assert authpack.verify(out).ok
    with pytest.raises(AuthpackError, match="go together"):
        authpack.convert(path, tmp_path / "a", data_column="one", pair_data_column="two", classes=CLASSES)
    with pytest.raises(AuthpackError, match="isn't used"):
        authpack.convert(
            path, tmp_path / "b", data_column="one", pair_data_column="two",
            pair_row="dog,cat", label_column="key", classes=CLASSES,
        )


def test_header_check_lets_a_cut_off_image_pass(tmp_path):
    root = tmp_path / "in"
    make_image(root / "cat" / "whole.jpg", 1, size=(256, 256))
    make_image(root / "dog" / "cut.jpg", 2, size=(256, 256))
    whole = (root / "dog" / "cut.jpg").read_bytes()
    (root / "dog" / "cut.jpg").write_bytes(whole[: len(whole) // 2])
    full = authpack.convert(root, tmp_path / "full", classes=CLASSES)
    assert full.samples == 1 and full.errors
    header = authpack.convert(root, tmp_path / "header", classes=CLASSES, check="header")
    assert header.samples == 2
    with pytest.raises(AuthpackError, match="full or header"):
        authpack.convert(root, tmp_path / "x", classes=CLASSES, check="quick")


def test_extra_columns_are_kept_or_reported(images, tmp_path):
    path = tmp_path / "with-mask.parquet"
    rows = [{"image": image_bytes(tmp_path, i), "label": "cat", "mask": b"\x00\x01", "note": "n"} for i in range(2)]
    pq.write_table(pa.Table.from_pylist(rows), path)
    result = authpack.convert(path, tmp_path / "a", data_column="image", classes=CLASSES)
    assert any("mask" in w and "not kept" in w for w in result.warnings)
    assert all("mask" not in r["meta"] and r["meta"]["note"] == "n" for r in read_mds(tmp_path / "a"))

    authpack.convert(images, tmp_path / "pq", classes=CLASSES, to="parquet")
    for file in (tmp_path / "pq").glob("part-*.parquet"):
        table = pq.read_table(file)
        table = table.append_column("year", pa.array(["2025"] * len(table)))
        pq.write_table(table.replace_schema_metadata(pq.read_schema(file).metadata), file)
    shutil.rmtree(tmp_path / "pq" / ".authpack")  # copied without it: the metadata file must be skipped
    result = authpack.convert(tmp_path / "pq", tmp_path / "mds")
    assert result.samples == 6 and any("year" in w and "kept in meta" in w for w in result.warnings)
    assert all(r["meta"]["year"] == "2025" for r in read_mds(tmp_path / "mds"))


def test_renamed_and_mixed_metadata_columns_are_reported(images, tmp_path):
    csv = tmp_path / "meta.csv"
    csv.write_text("path,label,year\nCat/b.PNG,cat,2024\n")
    result = authpack.convert(images, tmp_path / "a", classes=CLASSES, csv=csv)
    assert any("renamed" in w and "meta_label" in w for w in result.warnings)

    numbers = tmp_path / "numbers.parquet"
    pq.write_table(pa.Table.from_pylist([{"image": image_bytes(tmp_path, 1), "label": "cat", "year": 2024}]), numbers)
    authpack.convert(numbers, tmp_path / "data" / "b", data_column="image", classes=CLASSES)
    texts = tmp_path / "texts.parquet"
    pq.write_table(pa.Table.from_pylist([{"image": image_bytes(tmp_path, 2), "label": "cat", "year": "x"}]), texts)
    authpack.convert(texts, tmp_path / "data" / "c", data_column="image", classes=CLASSES)
    merged = authpack.merge([tmp_path / "data" / "b", tmp_path / "data" / "c"], tmp_path / "m")
    assert any("stored as text: year" in w for w in merged.warnings)


def test_describe_an_older_dataset(images, tmp_path):
    out = tmp_path / "out"
    authpack.convert(images, out, classes=CLASSES, shard_size="2kb")
    (out / FILE).unlink()
    with pytest.raises(AuthpackError, match="authpack describe"):
        authpack.subset(out, tmp_path / "small", rows=[0])
    result = authpack.describe(out)
    assert result.rows == 6 and authpack.verify(out).ok
    assert all(r["source"] is None and r["width"] == 32 for r in meta(out))
    assert authpack.describe(out).already_described
    assert authpack.subset(out, tmp_path / "small", rows=[0, 1]).samples == 2


def test_left_out_rows_are_counted_and_must_match_what_convert_reported(images, tmp_path):
    (images / "DOG" / "broken.jpg").write_bytes(b"not an image")
    out = tmp_path / "out"
    result = authpack.convert(images, out, classes=CLASSES)
    assert len(result.errors) == 1
    report = authpack.verify(out)
    assert report.ok and report.left_out == 2  # the broken image and notes.txt

    authpack.convert(images, tmp_path / "again", classes=CLASSES)
    authpack.merge([out, tmp_path / "again"], tmp_path / "merged")
    assert authpack.verify(tmp_path / "merged").ok

    table = pq.read_table(out / FILE)
    keep = [s != "DOG/broken.jpg" for s in table["source"].to_pylist()]
    pq.write_table(table.filter(pa.array(keep)), out / FILE)
    report = authpack.verify(out)
    assert any("reported by convert are not listed" in p for p in report.problems)

    (out / FILE).unlink()
    authpack.describe(out)
    assert authpack.verify(out).ok and authpack.verify(out).left_out == 1


def test_format_version_is_written_and_newer_formats_are_refused(images, tmp_path):
    out = tmp_path / "out"
    authpack.convert(images, out, classes=CLASSES)
    complete = json.loads((out / ".authpack" / "complete.json").read_text())
    assert complete["format_version"] == authpack.writers.FORMAT_VERSION == 2

    (out / ".authpack" / "complete.json").write_text(json.dumps({**complete, "format_version": 3}))
    with pytest.raises(AuthpackError, match="format 3.*upgrade authpack"):
        authpack.verify(out)
    with pytest.raises(AuthpackError, match="upgrade authpack"):
        authpack.subset(out, tmp_path / "small", rows=[0])

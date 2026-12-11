import pyarrow.parquet as pq

from authpack import writers


def test_row_groups_stay_under_the_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(writers, "ROW_GROUP_BYTES", 10_000)
    part = writers.ParquetPart(tmp_path / "a.parquet", 0, ("real", "fake"))
    for i in range(10):
        sample = dict.fromkeys(writers.MDS_COLUMNS, "x")
        part.write({**sample, "id": str(i), "data": bytes(3000), "label": 0, "meta": {}})
    part.close()
    metadata = pq.ParquetFile(tmp_path / "a.parquet").metadata
    groups = [metadata.row_group(i) for i in range(metadata.num_row_groups)]
    assert sum(g.num_rows for g in groups) == 10
    assert len(groups) > 1 and all(g.total_byte_size <= 10_000 for g in groups)

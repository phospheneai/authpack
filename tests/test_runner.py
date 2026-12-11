import os

import pytest

from authpack import runner


def crashes_on_poison(task):
    """Stands in for a worker whose process dies while reading one particular file."""
    marker = os.path.join(task["state"], "current", f"{task['index']}.txt")
    for name in task["items"]:
        if name in task["skip"]:
            continue
        with open(marker, "w") as f:
            f.write(name)
        if name == "poison":
            os._exit(1)


def test_a_crashing_file_is_isolated(tmp_path):
    (tmp_path / "current").mkdir()
    tasks = [
        {"index": i, "state": str(tmp_path), "skip": [], "items": [f"ok{i}"]} for i in range(5)
    ]
    tasks[2]["items"] = ["a", "poison", "b"]
    done = []
    runner.run_parts(crashes_on_poison, tasks, 3, tmp_path, lambda t: done.append(t["index"]))
    assert sorted(done) == [0, 1, 2, 3, 4]
    assert [t["skip"] for t in tasks] == [[], [], ["poison"], [], []]


@pytest.mark.parametrize("workers", [0, -1])
def test_workers_must_be_positive(workers):
    with pytest.raises(runner.AuthpackError):
        runner.resolve_workers(workers, None, 1, 1, 1)


def test_workers_shrink_when_memory_is_short():
    assert runner.resolve_workers(None, 1 << 60, 1 << 20, 1, 100) == 1

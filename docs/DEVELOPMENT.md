# Development

```
git clone https://github.com/phospheneai/authpack.git
cd authpack
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check .
pytest
```

The tests generate their own images, audio and video. Uploads run against `moto` and stand-ins, so
no cloud account is used.

Most tests convert inside the test process, because each worker process spends about 5 seconds
loading PyTorch. Mark a test `@pytest.mark.processes` if it needs real workers.

## Layout

| File | What it holds |
|---|---|
| `cli.py` | The command line |
| `convert.py` | Planning, resume rules and finishing a dataset |
| `source.py`, `media.py` | Finding input files and reading their metadata |
| `worker.py`, `writers.py` | Writing one MDS shard or Parquet file |
| `runner.py` | Worker processes, memory limits, crash recovery |
| `scan.py`, `verify.py`, `merge.py` | Those commands |
| `upload.py`, `remote.py` | Uploading and the cloud clients |

All are in `src/authpack/`.

## CI

`.github/workflows/ci.yml` runs lint and tests on every pull request and push to `main`, on Linux
with Python 3.10 to 3.12.

## Releasing to PyPI

`.github/workflows/release.yml` runs on every push to `main` that changes `src/authpack/`, and can
be started by hand. It tests, picks the version, builds, tags, publishes to PyPI and creates a
GitHub release.

- The first release uses the version in `src/authpack/__init__.py`. Later ones add 1 to the patch
  number. For a new minor or major version, set it in that file without tagging it.
- It needs the repository secret `PYPI_API_TOKEN`. Without it the job does nothing.

```
gh secret set PYPI_API_TOKEN --repo phospheneai/authpack   # paste the token when asked
gh workflow run release.yml --repo phospheneai/authpack
```

A version published to PyPI can't be replaced, only yanked.

The first release needs a token that covers the whole PyPI account, because the project doesn't
exist yet. Afterwards, replace it with one limited to `authpack`.

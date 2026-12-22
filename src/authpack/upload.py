"""Upload a finished dataset."""

import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

from authpack import metadata
from authpack.errors import AuthpackError
from authpack.merge import load_dataset
from authpack.remote import open_remote

MARKER = ".authpack/upload.json"  # says which dataset the destination holds


@dataclass
class UploadResult:
    destination: str
    files: int  # files sent in this run
    samples: int
    already_uploaded: bool = False


def _plan(path: Path) -> tuple:
    """(data and record files, files that go last, fingerprint, sample count)."""
    dataset = load_dataset(path)
    state = path / ".authpack"
    body = [file for file, _ in dataset.files] + sorted((state / "done").glob("*.json"))
    described = metadata.find(path)
    if described is not None:
        body.append(described)
    last = [state / "complete.json"]
    if dataset.info["format"] == "mds":
        last.insert(0, path / "index.json")

    def named(files):
        return [(file, file.relative_to(path).as_posix()) for file in files]

    body, last = named(body), named(last)
    identity = {
        "files": sorted((name, file.stat().st_size) for file, name in body),
        "samples": sorted(dataset.samples),
        "classes": dataset.info["classes"],
        "format": dataset.info["format"],
    }
    fingerprint = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    return body, last, fingerprint, dataset.info["samples"]


def upload(
    path,
    destination: str,
    *,
    resume: bool = False,
    workers: int = 8,
    public: bool = False,
    region: str | None = None,
    progress=None,
) -> UploadResult:
    """Upload a finished dataset to s3://, r2://, gs:// or hf://. Nothing remote is deleted.

    progress, if given, is called as progress(files_done, files_total).
    """
    path = Path(path)
    if workers < 1:
        raise AuthpackError("workers must be at least 1")
    if not path.is_dir():
        raise AuthpackError(f"dataset not found: {path}")
    body, last, fingerprint, samples = _plan(path)
    remote = open_remote(destination, public, region)

    try:
        existing = remote.sizes()
        marker = json.loads(remote.read(MARKER)) if MARKER in existing else None
    except AuthpackError:
        raise
    except Exception as err:
        raise AuthpackError(
            f"cannot read {destination}: {type(err).__name__}: {err}. Check your login."
        ) from err

    if existing and marker is None:
        raise AuthpackError(f"{destination} already has other files; choose an empty folder")
    if marker is not None and marker.get("fingerprint") != fingerprint:
        raise AuthpackError(f"{destination} holds a different dataset; choose another folder")

    def missing(files):
        return [(file, name) for file, name in files if existing.get(name) != file.stat().st_size]

    send_body, send_last = missing(body), missing(last)
    if marker is not None and not send_body and not send_last:
        return UploadResult(destination, 0, samples, True)
    if marker is not None and not resume:
        raise AuthpackError(f"{destination} holds a partial upload. Add --resume to continue it.")

    total, done = len(send_body) + len(send_last), 0

    def on_file() -> None:
        nonlocal done
        done += 1
        if progress:
            progress(done, total)

    with tempfile.TemporaryDirectory() as temporary:
        if marker is None:
            file = Path(temporary) / "upload.json"
            file.write_text(json.dumps({"fingerprint": fingerprint}))
            remote.upload([(file, MARKER)], 1, lambda: None)
        remote.upload(send_body, workers, on_file)
    # the index and completion record go last, so a partial upload can't be mistaken for whole
    for item in send_last:
        remote.upload([item], 1, on_file)
    return UploadResult(destination, total, samples)

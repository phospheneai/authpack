"""Uploads, against moto for S3 and R2 and small stand-ins for Cloud Storage and Hugging Face."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import boto3
import google.cloud.storage
import huggingface_hub
import pytest
from huggingface_hub.utils import RepositoryNotFoundError
from moto import mock_aws

import authpack
from authpack import AuthpackError, remote
from conftest import CLASSES, make_image

R2_ENDPOINT = "https://testaccount.r2.cloudflarestorage.com"


@pytest.fixture(autouse=True)
def no_real_accounts(monkeypatch, tmp_path):
    """Fake credentials, so a mistake can't reach a real account."""
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "R2_ACCESS_KEY_ID"):
        monkeypatch.setenv(name, "testing")
    monkeypatch.setenv("R2_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("R2_ACCOUNT_ID", "testaccount")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "none"))
    monkeypatch.setenv("HF_TOKEN", "testing")
    for name in ("S3_ENDPOINT_URL", "AWS_PROFILE", "R2_ENDPOINT_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(remote.time, "sleep", lambda seconds: None)


def dataset(tmp_path, name="d", colors=(1, 2, 3), to="mds"):
    for color in colors:
        make_image(tmp_path / f"{name}_raw" / "cat" / f"{color}.jpg", color)
    authpack.convert(
        tmp_path / f"{name}_raw",
        tmp_path / name,
        to=to,
        classes=CLASSES,
        workers=1,
        shard_size="2kb",
    )
    return tmp_path / name


def keys(client, bucket="bkt"):
    return {o["Key"] for o in client.list_objects_v2(Bucket=bucket).get("Contents", [])}


@pytest.fixture
def s3(monkeypatch):
    monkeypatch.setenv("MOTO_S3_CUSTOM_ENDPOINTS", R2_ENDPOINT)
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket="bkt")
        yield client


@pytest.mark.parametrize("scheme", ["s3", "r2"])
def test_upload_resume_and_refusals(tmp_path, s3, scheme):
    path = dataset(tmp_path)
    url = f"{scheme}://bkt/sets/train"
    result = authpack.upload(path, url)
    uploaded = keys(s3)
    assert result.samples == 3 and result.files == len(uploaded) - 1  # plus the marker
    assert {"sets/train/index.json", "sets/train/.authpack/complete.json"} <= uploaded
    assert not any("plan.json" in key or "lock" in key for key in uploaded)
    assert authpack.upload(path, url).already_uploaded

    s3.delete_object(Bucket="bkt", Key="sets/train/index.json")
    with pytest.raises(AuthpackError, match="--resume"):
        authpack.upload(path, url)
    assert authpack.upload(path, url, resume=True).files == 1
    assert keys(s3) == uploaded

    with pytest.raises(AuthpackError, match="different dataset"):
        authpack.upload(dataset(tmp_path, "other", (7, 8)), url, resume=True)
    s3.put_object(Bucket="bkt", Key="mine/file", Body=b"keep")
    with pytest.raises(AuthpackError, match="other files"):
        authpack.upload(path, f"{scheme}://bkt/mine", resume=True)


def test_a_downloaded_copy_verifies(tmp_path, s3):
    authpack.upload(dataset(tmp_path), "s3://bkt/d")
    for key in keys(s3):
        target = tmp_path / "down" / key.removeprefix("d/")
        target.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file("bkt", key, str(target))
    assert authpack.verify(tmp_path / "down").samples == 3


def test_google_cloud_storage(tmp_path, monkeypatch):
    stored = {}

    class Blob:
        def __init__(self, name):
            self.name = name

        def upload_from_filename(self, filename):
            stored[self.name] = Path(filename).read_bytes()

        def download_as_bytes(self):
            return stored[self.name]

    class Bucket:
        def blob(self, name):
            return Blob(name)

        def list_blobs(self, prefix):
            return [
                SimpleNamespace(name=n, size=len(b))
                for n, b in stored.items()
                if n.startswith(prefix)
            ]

    monkeypatch.setattr(
        google.cloud.storage, "Client", lambda: SimpleNamespace(bucket=lambda name: Bucket())
    )
    path = dataset(tmp_path, to="parquet")
    assert authpack.upload(path, "gs://bkt/p").samples == 3
    assert "p/.authpack/complete.json" in stored and "p/part-00000.parquet" in stored
    assert authpack.upload(path, "gs://bkt/p").already_uploaded


class FakeHub:
    repos: ClassVar[dict] = {}

    def repo_info(self, repo, repo_type):
        if repo not in self.repos:
            response = SimpleNamespace(status_code=404, headers={}, request=None)
            raise RepositoryNotFoundError("missing", response=response)
        return SimpleNamespace(private=self.repos[repo]["private"])

    def create_repo(self, repo, repo_type, private, exist_ok):
        self.repos.setdefault(repo, {"private": private, "files": {}})

    def create_commit(self, repo, repo_type, operations, commit_message, num_threads):
        for op in operations:
            self.repos[repo]["files"][op.path_in_repo] = Path(op.path_or_fileobj).read_bytes()

    def list_repo_tree(self, repo, repo_type, recursive):
        return [SimpleNamespace(path=p, size=len(b)) for p, b in self.repos[repo]["files"].items()]

    def hf_hub_download(self, repo, name, repo_type):
        target = Path(self.folder) / "downloaded"
        target.write_bytes(self.repos[repo]["files"][name])
        return str(target)


def test_hugging_face_is_private_unless_asked(tmp_path, monkeypatch):
    FakeHub.repos, FakeHub.folder = {}, tmp_path
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHub)
    path = dataset(tmp_path)
    assert authpack.upload(path, "hf://datasets/org/name").samples == 3
    repo = FakeHub.repos["org/name"]
    assert repo["private"] and "index.json" in repo["files"]
    assert json.loads(repo["files"][".authpack/complete.json"])["samples"] == 3
    assert authpack.upload(path, "hf://org/name").already_uploaded

    repo["private"] = False
    with pytest.raises(AuthpackError, match="--public"):
        authpack.upload(path, "hf://org/name")
    assert authpack.upload(path, "hf://org/name", public=True).already_uploaded


@pytest.mark.parametrize(
    "url", ["bkt/folder", "ftp://bkt", "s3://", "hf://datasets/only-owner"]
)
def test_bad_destinations(tmp_path, url):
    with pytest.raises(AuthpackError):
        authpack.upload(dataset(tmp_path), url)


def test_r2_needs_its_own_keys(tmp_path, monkeypatch):
    monkeypatch.delenv("R2_ACCESS_KEY_ID")
    with pytest.raises(AuthpackError, match="R2_ACCESS_KEY_ID"):
        authpack.upload(dataset(tmp_path), "r2://bkt/d")


def test_unfinished_datasets_are_not_uploaded(tmp_path):
    path = dataset(tmp_path)
    (path / ".authpack" / "complete.json").unlink()
    with pytest.raises(AuthpackError, match="unfinished"):
        authpack.upload(path, "s3://bkt/d")


def test_region_is_for_s3_only(tmp_path):
    assert remote.open_remote("s3://bkt/d", region="ap-south-1").client.meta.region_name == (
        "ap-south-1"
    )
    for url in ("r2://bkt/d", "gs://bkt/d", "hf://org/name"):
        with pytest.raises(AuthpackError, match="--region only applies"):
            remote.open_remote(url, region="ap-south-1")


def test_an_index_only_dataset_uploads_with_its_shards(tmp_path, s3):
    data = tmp_path / "data"
    data.mkdir()
    a = dataset(tmp_path, "a", (1, 2)).rename(data / "a")
    b = dataset(tmp_path, "b", (3,)).rename(data / "b")
    authpack.merge([a, b], index_only=True)
    assert authpack.upload(data, "s3://bkt/data").samples == 3
    for key in keys(s3):
        target = tmp_path / "down" / key.removeprefix("data/")
        target.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file("bkt", key, str(target))
    assert authpack.verify(tmp_path / "down").samples == 3

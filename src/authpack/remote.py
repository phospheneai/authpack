"""Cloud destinations. Each lists what is there, reads a small file and uploads files.

Credentials come from the environment or the provider's own login, never from arguments.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from authpack.errors import AuthpackError

SCHEMES = ("s3", "r2", "gs", "hf")
ATTEMPTS = 3
HF_BATCH = 100  # files per commit; Hugging Face limits commits per hour


def _retry(action, what: str):
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return action()
        except Exception as err:
            if attempt == ATTEMPTS:
                raise AuthpackError(f"{what} failed: {type(err).__name__}: {err}") from err
            time.sleep(2**attempt)


class _ObjectStore:
    """Shared by S3, R2 and Cloud Storage. Names are relative to the destination folder."""

    def __init__(self, bucket: str, prefix: str):
        self.bucket = bucket
        self.prefix = prefix + "/" if prefix else ""

    def upload(self, files: list, workers: int, on_file) -> None:
        """files is a list of (local path, relative name)."""
        with ThreadPoolExecutor(workers) as pool:
            futures = {
                pool.submit(
                    _retry,
                    lambda path=path, name=name: self._put(path, self.prefix + name),
                    f"uploading {name}",
                ): name
                for path, name in files
            }
            try:
                for future in as_completed(futures):
                    future.result()
                    on_file()
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise


class S3(_ObjectStore):
    def __init__(self, bucket: str, prefix: str, **client_options):
        super().__init__(bucket, prefix)
        import boto3

        client_options.setdefault("endpoint_url", os.environ.get("S3_ENDPOINT_URL") or None)
        self.client = boto3.session.Session().client("s3", **client_options)

    def sizes(self) -> dict:
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=self.prefix
        )
        return {
            item["Key"][len(self.prefix) :]: item["Size"]
            for page in pages
            for item in page.get("Contents", [])
        }

    def read(self, name: str) -> bytes:
        return self.client.get_object(Bucket=self.bucket, Key=self.prefix + name)["Body"].read()

    def _put(self, path, key: str) -> None:
        self.client.upload_file(str(path), self.bucket, key)


def _r2(bucket: str, prefix: str) -> S3:
    from botocore.config import Config

    account = os.environ.get("R2_ACCOUNT_ID")
    endpoint = os.environ.get("R2_ENDPOINT_URL") or (
        f"https://{account}.r2.cloudflarestorage.com" if account else None
    )
    key = os.environ.get("R2_ACCESS_KEY_ID")
    secret = os.environ.get("R2_SECRET_ACCESS_KEY")
    if not (endpoint and key and secret):
        raise AuthpackError(
            "for r2:// set R2_ACCOUNT_ID (or R2_ENDPOINT_URL), R2_ACCESS_KEY_ID "
            "and R2_SECRET_ACCESS_KEY"
        )
    return S3(
        bucket,
        prefix,
        endpoint_url=endpoint,
        aws_access_key_id=key,
        aws_secret_access_key=secret,
        region_name="auto",
        # R2 rejects the extra checksums that newer boto3 sends by default
        config=Config(
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )


class GCS(_ObjectStore):
    def __init__(self, bucket: str, prefix: str):
        super().__init__(bucket, prefix)
        from google.cloud import storage

        self.handle = storage.Client().bucket(bucket)

    def sizes(self) -> dict:
        return {
            blob.name[len(self.prefix) :]: blob.size
            for blob in self.handle.list_blobs(prefix=self.prefix)
        }

    def read(self, name: str) -> bytes:
        return self.handle.blob(self.prefix + name).download_as_bytes()

    def _put(self, path, key: str) -> None:
        self.handle.blob(key).upload_from_filename(str(path))


class HuggingFace:
    """A dataset repository. It is created private unless public is asked for."""

    def __init__(self, repo: str, prefix: str, public: bool):
        from huggingface_hub import HfApi

        self.api, self.repo, self.public = HfApi(), repo, public
        self.prefix = prefix + "/" if prefix else ""

    def _exists(self) -> bool:
        from huggingface_hub.utils import RepositoryNotFoundError

        try:
            info = self.api.repo_info(self.repo, repo_type="dataset")
        except RepositoryNotFoundError:
            return False
        if not info.private and not self.public:
            raise AuthpackError(
                f"{self.repo} is a public repository. Add --public if you mean to publish there."
            )
        return True

    def sizes(self) -> dict:
        if not self._exists():
            return {}
        found = {}
        for item in self.api.list_repo_tree(self.repo, repo_type="dataset", recursive=True):
            size = getattr(item, "size", None)  # folders have none
            if size is not None and item.path.startswith(self.prefix):
                found[item.path[len(self.prefix) :]] = size
        # every new repository starts with these
        found.pop(".gitattributes", None)
        found.pop("README.md", None)
        return found

    def read(self, name: str) -> bytes:
        path = self.api.hf_hub_download(self.repo, self.prefix + name, repo_type="dataset")
        with open(path, "rb") as f:
            return f.read()

    def upload(self, files: list, workers: int, on_file) -> None:
        from huggingface_hub import CommitOperationAdd

        _retry(
            lambda: self.api.create_repo(
                self.repo, repo_type="dataset", private=not self.public, exist_ok=True
            ),
            f"creating {self.repo}",
        )
        for start in range(0, len(files), HF_BATCH):
            batch = files[start : start + HF_BATCH]
            _retry(
                lambda batch=batch: self.api.create_commit(
                    self.repo,
                    repo_type="dataset",
                    operations=[
                        CommitOperationAdd(self.prefix + name, str(path)) for path, name in batch
                    ],
                    commit_message=f"authpack upload: {len(batch)} file(s)",
                    num_threads=workers,
                ),
                f"uploading to {self.repo}",
            )
            for _ in batch:
                on_file()


def open_remote(url: str, public: bool = False, region: str | None = None):
    scheme, separator, rest = url.partition("://")
    scheme = scheme.lower()
    if not separator or scheme not in SCHEMES:
        raise AuthpackError(f"destination must start with s3://, r2://, gs:// or hf://: {url!r}")
    parts = [p for p in rest.split("/") if p]
    if public and scheme != "hf":
        raise AuthpackError("--public only applies to hf://; set bucket access with your provider")
    if region and scheme != "s3":
        raise AuthpackError(
            "--region only applies to s3://. R2 chooses it itself, a Cloud Storage bucket has the "
            "region it was created in, and Hugging Face has no setting for it here."
        )
    if scheme == "hf":
        if parts[:1] == ["datasets"]:
            parts = parts[1:]
        if len(parts) < 2:
            raise AuthpackError("use hf://datasets/<owner>/<name>[/folder]")
        return HuggingFace("/".join(parts[:2]), "/".join(parts[2:]), public)
    if not parts:
        raise AuthpackError(f"no bucket in {url!r}")
    store = {"s3": S3, "r2": _r2, "gs": GCS}[scheme]
    options = {"region_name": region} if region else {}
    return store(parts[0], "/".join(parts[1:]), **options)

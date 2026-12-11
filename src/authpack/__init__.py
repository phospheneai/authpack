"""Pack image, video and audio classification datasets into MDS or Parquet."""

from authpack.convert import ConvertResult, convert
from authpack.errors import AuthpackError
from authpack.merge import MergeResult, merge
from authpack.scan import ScanReport, scan
from authpack.upload import UploadResult, upload
from authpack.verify import VerifyReport, verify

__version__ = "0.0.2"

__all__ = [
    "AuthpackError",
    "ConvertResult",
    "MergeResult",
    "ScanReport",
    "UploadResult",
    "VerifyReport",
    "convert",
    "merge",
    "scan",
    "upload",
    "verify",
]

"""File types, and the technical metadata read from a file's header."""

import contextlib
import io
from pathlib import Path

IMAGE = "image"
VIDEO = "video"
AUDIO = "audio"
MODALITIES = (IMAGE, VIDEO, AUDIO)

_EXTENSIONS = {
    IMAGE: ("jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"),
    VIDEO: ("mp4", "mov", "avi", "mkv", "webm"),
    AUDIO: ("wav", "mp3", "flac", "m4a", "ogg"),
}
EXTENSION_MODALITY = {ext: modality for modality, exts in _EXTENSIONS.items() for ext in exts}
AMBIGUOUS = ("webm", "ogg")  # can hold audio or video, so the file has to be opened
ATTACHED_PIC = 1024  # AV_DISPOSITION_ATTACHED_PIC


def extension(path: str) -> str:
    return Path(path).suffix.lower().lstrip(".")


def _open_target(source):
    return io.BytesIO(source) if isinstance(source, bytes) else str(source)


def _video_streams(container):
    streams = []
    for stream in container.streams.video:
        disposition = stream.disposition
        # Attached pictures carry the cover art.
        if not getattr(disposition, "value", disposition) & ATTACHED_PIC:
            streams.append(stream)
    return streams


def detect_modality(path: str, source) -> str:
    """The modality from the extension; webm and ogg are opened to look for a video stream."""
    ext = extension(path)
    if ext not in AMBIGUOUS:
        return EXTENSION_MODALITY[ext]
    import av

    try:
        with av.open(_open_target(source)) as container:
            return VIDEO if _video_streams(container) else AUDIO
    except Exception:
        return EXTENSION_MODALITY[ext]  # unreadable: probe() reports it


_IMAGE_FORMATS = {"jpeg": "jpg", "mpo": "jpg", "png": "png", "webp": "webp", "bmp": "bmp", "tiff": "tiff"}


def sniff(data: bytes) -> tuple:
    """(extension, modality) from a file's bytes, for input that has no file name.

    Raises ValueError if the bytes are not a supported image, video or audio file.
    """
    from PIL import Image

    ext = None
    # not an image: go on to the video and audio formats
    with contextlib.suppress(Exception), Image.open(io.BytesIO(data)) as image:
        ext = _IMAGE_FORMATS.get((image.format or "").lower())
    if ext:
        return ext, IMAGE
    import av

    try:
        with av.open(io.BytesIO(data)) as container:
            names = set(container.format.name.split(","))
            video = bool(_video_streams(container))
    except Exception as err:
        raise ValueError("not a supported image, video or audio file") from err
    if names & {"matroska", "webm"}:
        ext = "mkv" if video else "webm"
    elif names & {"mov", "mp4"}:
        ext = "mp4" if video else "m4a"
    else:
        found = names & {"avi", "wav", "mp3", "flac", "ogg"}
        if not found:
            raise ValueError(f"unsupported container: {container.format.name}")
        ext = found.pop()
    return ext, VIDEO if video else AUDIO


def probe(source, modality: str, full: bool = True) -> dict:
    """Read technical metadata from bytes or a path. Raises if the file can't be read.

    Images are decoded completely, unless full is False: then only the header is read, which
    is much faster but lets a cut-off image pass. For audio and video only the header is read.
    """
    if modality == IMAGE:
        from PIL import Image

        with Image.open(_open_target(source)) as image:
            width, height = image.size
            if full:
                image.load()  # decode it all: a truncated file would otherwise pass
        return {"width": width, "height": height}

    import av

    with av.open(_open_target(source)) as container:
        duration = container.duration / av.time_base if container.duration else None
        if modality == VIDEO:
            streams = _video_streams(container)
            if not streams:
                raise ValueError("no video stream")
            stream = streams[0]
            info = {
                "width": stream.codec_context.width,
                "height": stream.codec_context.height,
                "codec": stream.codec_context.name,
                "fps": round(float(stream.average_rate), 3) if stream.average_rate else None,
            }
        else:
            if not container.streams.audio:
                raise ValueError("no audio stream")
            stream = container.streams.audio[0]
            info = {
                "sample_rate": stream.codec_context.sample_rate,
                "channels": stream.codec_context.channels,
                "codec": stream.codec_context.name,
            }
        if duration is None and stream.duration and stream.time_base:
            duration = float(stream.duration * stream.time_base)
        info["duration"] = round(duration, 3) if duration is not None else None
    return {key: value for key, value in info.items() if value is not None}

"""Small real media files, generated on the fly."""

import math
import struct
import sys
import wave
from types import SimpleNamespace

import av
import numpy as np
import pytest
from PIL import Image

from authpack import runner

CLASSES = "cat,dog"


def make_image(path, color=0, size=(32, 24)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (color * 40 % 256, 80, 120)).save(path)


def make_wav(path, seconds=0.5, rate=8000, pitch=440):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(
            b"".join(
                struct.pack("<h", int(8000 * math.sin(2 * math.pi * pitch * i / rate)))
                for i in range(int(seconds * rate))
            )
        )


def make_video(path, frames=10, fps=10, codec="mpeg4"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream(codec, rate=fps)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(frames):
            picture = np.full((48, 64, 3), i * 20 % 256, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _run_here(function, tasks, workers, state, on_done) -> None:
    for task in tasks:
        function(task)
        on_done(task)


@pytest.fixture(autouse=True)
def conversions_in_this_process(request, monkeypatch):
    """Load PyTorch once, not once per conversion. Starting a worker takes about 5 seconds.

    Tests marked `processes` keep real workers. Only what convert() uses is replaced, so
    test_runner.py always runs real processes.
    """
    if request.node.get_closest_marker("processes"):
        return
    stand_in = SimpleNamespace(resolve_workers=runner.resolve_workers, run_parts=_run_here)
    monkeypatch.setattr(sys.modules["authpack.convert"], "runner", stand_in)


@pytest.fixture
def images(tmp_path):
    """Three images in each of two classes, nested, with mixed-case folder and file names."""
    root = tmp_path / "raw"
    make_image(root / "Cat" / "camera" / "2024" / "a.jpg", 1)
    make_image(root / "Cat" / "b.PNG", 2)
    make_image(root / "cat" / "c.jpg", 3)
    make_image(root / "DOG" / "studio" / "v6" / "a.jpg", 4)
    make_image(root / "DOG" / "phone" / "a.jpg", 5)
    make_image(root / "DOG" / "d.jpg", 6)
    (root / ".DS_Store").write_bytes(b"x")
    (root / "notes.txt").write_text("not media")
    return root

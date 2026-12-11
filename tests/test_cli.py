from typer.testing import CliRunner

from authpack import __version__
from authpack.cli import app
from conftest import CLASSES

runner = CliRunner()


def test_version():
    r = runner.invoke(app, ["--version"])
    assert r.exit_code == 0 and r.output.strip() == __version__


def test_scan_convert_verify(images, tmp_path):
    out = str(tmp_path / "out")
    r = runner.invoke(app, ["scan", str(images), "--classes", CLASSES])
    assert r.exit_code == 0 and "cat: 3" in r.output and "notes.txt" in r.output
    r = runner.invoke(app, ["convert", str(images), out, "--classes", CLASSES, "--to", "PARQUET", "--workers", "1"])
    assert r.exit_code == 0, r.output
    assert "done: 6 image samples" in r.output
    r = runner.invoke(app, ["verify", out])
    assert r.exit_code == 0 and "ok: 6 samples" in r.output


def test_errors_are_one_line(tmp_path):
    r = runner.invoke(app, ["convert", str(tmp_path / "missing"), str(tmp_path / "out")])
    assert r.exit_code == 1 and r.output.startswith("error: input not found")

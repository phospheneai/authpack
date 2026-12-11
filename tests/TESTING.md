# Testing status

What has been tested, and what is left for later. Update this file when you test something new.

## Automated tests

```
pip install -e ".[dev]"
pytest
```

Real image, audio and video files are generated on the fly. The tests cover all three conversions,
reading MDS back with `StreamingDataset`, merging, metadata, bad files, resume rules, `verify`, a crashing
worker and the CLI.

## Tested by hand (macOS, Python 3.12)

3,000 WAV files (926 MB): Ctrl-C and `kill -9` during an MDS conversion, then `--resume` and
`verify`.

## CI

Lint and tests run on Linux with Python 3.10 to 3.12.

## Not tested yet

- Uploads to real S3, R2, Cloud Storage or Hugging Face accounts (S3 and R2 are tested against
  `moto`, the other two against stand-ins)
- Windows
- Real datasets, and large video files
- A real out-of-memory kill, or a full disk
- Training from the output on more than one node

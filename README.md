# authpack

[![CI](https://github.com/phospheneai/authpack/actions/workflows/ci.yml/badge.svg)](https://github.com/phospheneai/authpack/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/phospheneai/authpack/blob/main/LICENSE)

Pack image, video and audio classification datasets into
[MDS](https://github.com/mosaicml/streaming) (Mosaic streaming) or Parquet, from the command line
or from Python.

It was written for detection datasets, such as real against AI-generated or manipulated media.

- **Folder names are the classes.** No label file needed.
- **Original bytes are stored**, with no re-encoding, so compression traces survive.
- **Parallel and resumable**, with bad files skipped and logged.
- **Metadata travels with the data**, from your CSV and from the files themselves.
- **Merge, verify and upload** to S3, R2, Google Cloud Storage or Hugging Face.

[API reference](https://github.com/phospheneai/authpack/blob/main/docs/API.md) ·
[Examples](https://github.com/phospheneai/authpack/blob/main/examples/EXAMPLE_USAGE.md) ·
[Development](https://github.com/phospheneai/authpack/blob/main/docs/DEVELOPMENT.md)

## Install

```
pip install authpack
```

Python 3.10 or newer. `authpack` depends on `mosaicml-streaming`, which depends on PyTorch, so the
install is large. For a CPU-only machine on Linux, install the CPU build of PyTorch first:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install authpack
```

## Quickstart

Put each class in its own folder. Folders below that can nest to any depth.

```
train_raw/
  real/  camera/001.jpg
  fake/  midjourney/v6/002.png
         flux/003.png
```

```
authpack scan    ./train_raw               # counts and problem files, writes nothing
authpack convert ./train_raw ./out/train   # raw folder to MDS
authpack verify  ./out/train               # check the result
```

Convert your test set the same way, as its own run.

## Commands

| Command | What it does |
|---|---|
| `authpack scan INPUT` | Class counts, and broken or skipped files |
| `authpack convert INPUT OUTPUT` | Raw folder to MDS or Parquet, or Parquet to MDS |
| `authpack verify OUTPUT` | Reads every sample back and checks it |
| `authpack merge A B --out C` | Combines converted datasets |
| `authpack upload OUTPUT URL` | Uploads to `s3://`, `r2://`, `gs://` or `hf://` |

`authpack COMMAND --help` lists the options. The
[API reference](https://github.com/phospheneai/authpack/blob/main/docs/API.md) describes them all.

## Classes and labels

`real` is 0 and `fake` is 1 by default. Names ignore case. A folder holding only `real/` is valid,
which suits real-only pretraining. For other classes, name them in label order:

```
authpack convert ./raw ./out --classes real,faceswap,generated
```

## Extra metadata

Give a CSV with a `path` column relative to the input folder, and any other columns:

```csv
path,generator,speaker
fake/tts/001.wav,elevenlabs,spk01
```

```
authpack convert ./raw ./out --csv meta.csv
```

Each sample has these columns, the same in MDS and Parquet:

| Column | Content |
|---|---|
| `id`, `sha256` | Identity and integrity |
| `data` | The original file bytes |
| `ext`, `modality` | For example `jpg` and `image` |
| `label`, `label_name` | For example `0` and `real` |
| `meta` | Your CSV columns, the subfolder, and values read from the file (size, duration, fps, sample rate, codec) |

## Train from the output

`data` holds the file's bytes, so decode them in your dataset:

```python
import io

from PIL import Image
from streaming import StreamingDataset
from torch.utils.data import DataLoader
from torchvision.transforms.functional import pil_to_tensor, resize


class Images(StreamingDataset):
    def __getitem__(self, index):
        sample = super().__getitem__(index)
        image = Image.open(io.BytesIO(sample["data"])).convert("RGB")
        return resize(pil_to_tensor(image), [224, 224]), sample["label"]


loader = DataLoader(Images(local="out/train", shuffle=True, batch_size=32), batch_size=32)
```

Point `local` at a download folder and pass `remote="s3://..."` to stream from cloud storage.

## From Python

```python
import authpack

if __name__ == "__main__":  # required: conversion starts worker processes
    result = authpack.convert("train_raw", "out/train", csv="train.csv")
    print(result.samples, result.errors)
    print(authpack.verify("out/train").ok)
    authpack.upload("out/train", "s3://my-bucket/train", region="ap-south-1")
```

## Interrupted runs

```
authpack convert ./train_raw ./out/train --resume
```

Finished shards are kept. `authpack` doesn't overwrite or delete a finished dataset; use a new
output folder when your files or settings change.

## Limits

- Images are decoded fully. For video and audio only the header is checked, so a file cut off
  partway can pass.
- One conversion takes one type: image, video or audio.
- Parquet input needs the columns above.
- Tested on Linux (CI) and macOS. Not tested on Windows.
- Early release: the format and options may change.

## License

Apache-2.0

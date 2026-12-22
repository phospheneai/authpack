# authpack <a href="https://www.authenta.ai"><img align="right" src="https://raw.githubusercontent.com/phospheneai/authpack/main/docs/assets/made-at-authenta.png" alt="Made at Authenta" height="36"></a>

[![PyPI](https://img.shields.io/badge/pypi-authpack-blue)](https://pypi.org/project/authpack/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/phospheneai/authpack/blob/main/LICENSE)

Pack image, video and audio classification datasets into
[MDS](https://github.com/mosaicml/streaming) (Mosaic streaming) or Parquet, from the command line
or from Python.

- **Folder names are the classes**, any number of them. No label file needed.
- **Original bytes are stored**, with no re-encoding, so nothing is lost.
- **Parallel and resumable**, with bad files skipped and logged.
- **Metadata travels with the data**, from your CSV and from the files themselves.
- **Merge, verify and upload** to S3, R2, Google Cloud Storage or Hugging Face.


[API reference](https://github.com/phospheneai/authpack/blob/main/docs/API.md) ·
[Examples](https://github.com/phospheneai/authpack/blob/main/examples/EXAMPLE_USAGE.md) ·
[Development](https://github.com/phospheneai/authpack/blob/main/docs/DEVELOPMENT.md) ·
[Changelog](https://github.com/phospheneai/authpack/blob/main/CHANGELOG.md)


## Install

```
pip install authpack           # latest, 0.0.7
pip install authpack==0.0.7    # this version exactly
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
  cat/  camera/001.jpg
  dog/  batch1/v2/002.png
  bird/ 004.jpg
```

```
authpack scan    ./train_raw --classes cat,dog,bird               # counts and problem files, writes nothing
authpack convert ./train_raw ./out/train --classes cat,dog,bird   # raw folder to MDS
authpack verify  ./out/train                                      # check the result
```

`--classes` lists the class folders in label order: here `cat` is 0, `dog` 1 and `bird` 2. Give the
same list every time, so each class keeps its number.

## Commands

| Command | What it does |
|---|---|
| `authpack scan INPUT` | Class counts, and broken or skipped files |
| `authpack convert INPUT OUTPUT` | Raw folder or Parquet (local or `hf://`) to MDS or Parquet |
| `authpack verify OUTPUT` | Reads every sample back and checks it |
| `authpack subset DATASET OUT --rows FILE` | Copies chosen rows into a new dataset |
| `authpack merge A B --out C` | Combines converted datasets into a new folder |
| `authpack upload OUTPUT URL` | Uploads to `s3://`, `r2://`, `gs://` or `hf://` |

`authpack COMMAND --help` lists the options, with the rarely needed ones under "Advanced".

## Train from the output

Each sample holds `data` (the file's bytes), `label`, `label_name`, `id`, `sha256`, `ext`,
`modality` and `meta` (your CSV columns and values read from the file, such as `width` or
`duration`). Decode `data` in your dataset:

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

## Common options

```
authpack convert ./raw ./out --classes cat,dog --csv meta.csv      # extra metadata, a 'path' column per file
authpack convert ./raw ./out --classes cat,dog --stratify          # every shard gets the class mix
authpack convert ./raw ./out --classes cat,dog --pair cat,dog      # cat/1.png and dog/1.jpg in one row
authpack convert ./raw ./out --classes cat,dog --resume            # continue an interrupted run
```

With `--pair`, each row holds the `cat` file in `data` and its `dog` partner in `pair_data`.
[Details](https://github.com/phospheneai/authpack/blob/main/docs/API.md#pair-rows)

## Parquet input, and the Hugging Face Hub

```
authpack convert data.parquet ./out --data-column image --classes cat,dog
authpack convert hf://datasets/owner/name/data ./out --data-column image --classes cat,dog
```

The label comes from `--label-column` (default `label`), as class names or numbers. Every other
column is kept in `meta`.
[Details](https://github.com/phospheneai/authpack/blob/main/docs/API.md#parquet-with-its-own-columns)

## Find and choose rows

Every dataset gets `_authpack_metadata.parquet`: one row per input file, with its position
(`mds_index`), label and every metadata field as a column. Files that were left out (broken,
unsupported) are there too, with the reason in `error`. Choose rows with pandas, then copy them:

```python
import pandas as pd
m = pd.read_parquet("out/_authpack_metadata.parquet")
m[m.label_name == "cat"]["mds_index"].dropna().astype(int).to_csv("rows.txt", index=False, header=False)
```
```
authpack subset ./out ./out-cats --rows rows.txt
```

## Check labels against the source

```
authpack verify ./out --source labels.csv     # matched by path
```

Files left out at conversion aren't problems; `verify` reports how many.

## From Python

```python
import authpack

if __name__ == "__main__":  # required: conversion starts worker processes
    result = authpack.convert("train_raw", "out/train", classes="cat,dog,bird", csv="train.csv")
    print(result.samples, result.errors)
    print(authpack.verify("out/train").ok)
    authpack.upload("out/train", "s3://my-bucket/train", region="ap-south-1")
```

## Limits

- Images are decoded fully. For video and audio only the header is checked, so a file cut off
  partway can pass.
- One conversion takes one type: image, video or audio.
- `authpack` doesn't overwrite a finished dataset; use a new output folder when your files or
  settings change.
- Tested on Linux (CI) and macOS. Not tested on Windows.
- Early release: the format and options may change.

## License

Apache-2.0

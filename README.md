# authpack <a href="https://www.authenta.ai"><img align="right" src="https://raw.githubusercontent.com/phospheneai/authpack/main/docs/assets/made-at-authenta.png" alt="Made at Authenta" height="36"></a>

[![PyPI](https://img.shields.io/pypi/v/authpack)](https://pypi.org/project/authpack/)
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
  cat/  camera/001.jpg
  dog/  batch1/v2/002.png
         batch2/003.png
  bird/  004.jpg
```

```
authpack scan    ./train_raw --classes cat,dog,bird               # counts and problem files, writes nothing
authpack convert ./train_raw ./out/train --classes cat,dog,bird   # raw folder to MDS
authpack verify  ./out/train               # check the result
```

Convert your test set the same way, as its own run.

## Commands

| Command | What it does |
|---|---|
| `authpack scan INPUT` | Class counts, and broken or skipped files |
| `authpack convert INPUT OUTPUT` | Raw folder to MDS or Parquet, or Parquet to MDS |
| `authpack verify OUTPUT` | Reads every sample back and checks it |
| `authpack merge A B --out C` | Combines converted datasets into a new folder |
| `authpack merge A B --index-only` | Combines MDS datasets without copying them |
| `authpack upload OUTPUT URL` | Uploads to `s3://`, `r2://`, `gs://` or `hf://` |

`authpack COMMAND --help` lists the options. The
[API reference](https://github.com/phospheneai/authpack/blob/main/docs/API.md) describes them all.

## Classes and labels

**`--classes` is needed** for `scan` and for converting a raw folder. There is no default. List your
class folders in label order:

```
authpack convert ./raw ./out --classes cat,dog,bird
```

| Folder | Label |
|---|---|
| `cat/` | 0 |
| `dog/` | 1 |
| `bird/` | 2 |

Names ignore case, and a folder with media that isn't listed stops the run. A dataset may lack some
classes: give the same list every time and each class keeps its number. Parquet input already
records its classes, so it doesn't need the option.

## Extra metadata (CSV)

Folder names give the class, so a CSV is only needed for extra information. It has one row per file:

```csv
path,source,speaker
cat/batch1/001.wav,studio,spk01
dog/batch2/002.wav,,spk02
```

```
authpack convert ./raw ./out --classes cat,dog,bird --csv meta.csv
```

| Rule | Detail |
|---|---|
| `path` column | Required. The file's path relative to the input folder, with `/` |
| Other columns | Any names, any number |
| Encoding | UTF-8, comma-separated, with a header row |
| Values | Stored as text. Empty cells are left out |
| Class | Always from the folder. A `label` column doesn't change it |
| Missing rows | Files without a row are still converted, with a warning |
| Clashes | For values read from the file, such as `width` or `duration`, the file wins |

For the first audio file above, `meta` would be:

```json
{"source": "studio", "speaker": "spk01", "subfolder": "batch1",
 "sample_rate": 16000, "channels": 1, "codec": "pcm_s16le", "duration": 3.2}
```

## Output columns

Each sample has these columns, the same in MDS and Parquet:

| Column | Content |
|---|---|
| `id`, `sha256` | Identity and integrity |
| `data` | The original file bytes |
| `ext`, `modality` | For example `jpg` and `image` |
| `label`, `label_name` | For example `0` and `cat` |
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

## Balance classes across shards

By default files are shuffled with a fixed seed, so each shard gets roughly the dataset's class
mix, but a small shard or a rare class can drift. Two options for a raw folder:

```
authpack convert ./data ./out --classes cat,dog --stratify
authpack convert ./data ./out --classes cat,dog --pair
```

- `--stratify` spreads every class evenly, so each shard has about the dataset's class mix.
- `--pair` keeps files with the same name in different class folders in one shard, so each shard
  holds equal numbers of every class (1 cat + 1 dog, 2 cats + 2 dogs, ...). `cat/1.png` pairs
  with `dog/1.jpg`: the extension doesn't matter, but the folder below the class folder must.
  Files with no partner are kept, with a warning.

Shards still fill by size, so the number of samples per shard varies. Neither option works on
Parquet input.
[Details](https://github.com/phospheneai/authpack/blob/main/docs/API.md#balancing-classes-across-shards)

## Merge large datasets without copying

A normal merge copies everything, which needs as much free space again. For MDS, `--index-only`
writes a single index over the datasets where they are:

```
authpack merge ./data/a ./data/b --index-only
```

Then use `data/` as one dataset, locally or in a bucket. It depends on `a/` and `b/` staying where
they are. [Details](https://github.com/phospheneai/authpack/blob/main/docs/API.md#without-copying---index-only)

## From Python

```python
import authpack

if __name__ == "__main__":  # required: conversion starts worker processes
    result = authpack.convert(
        "train_raw", "out/train", classes="cat,dog,bird", csv="train.csv"
    )
    print(result.samples, result.errors)
    print(authpack.verify("out/train").ok)
    authpack.upload("out/train", "s3://my-bucket/train", region="ap-south-1")
```

## Interrupted runs

```
authpack convert ./train_raw ./out/train --classes cat,dog,bird --resume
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

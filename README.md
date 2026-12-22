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
pip install authpack           # latest, 0.0.6
pip install authpack==0.0.6    # this version exactly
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
| `authpack convert INPUT OUTPUT` | Raw folder or Parquet (local or `hf://`) to MDS or Parquet |
| `authpack verify OUTPUT` | Reads every sample back and checks it |
| `authpack subset DATASET OUT --rows FILE` | Copies chosen rows into a new dataset |
| `authpack describe DATASET` | Writes the metadata file of a dataset made by an older authpack |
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

Shards still fill by size, so the number of samples per shard varies. `--stratify` also works on
Parquet input, where each part mixes several row groups so shards come close to the dataset's
mix. `--pair` is for raw folders; for Parquet, see pair rows below.
[Details](https://github.com/phospheneai/authpack/blob/main/docs/API.md#balancing-classes-across-shards)

## Pair rows

`--pair-row` puts each same-named pair in one row. Name the class of each column, in order:

```
authpack convert ./data ./out --classes cat,dog --pair-row cat,dog
```

Each row holds the `cat` file in `data` and its `dog` partner in `pair_data`, each with its own
`label`, `sha256` and `meta` (`pair_label`, `pair_sha256`, `pair_meta`, ...). Files without exactly
one partner are left out and listed in the metadata file.

From Parquet whose rows already hold both files, name the two columns and their classes:

```
authpack convert pairs.parquet ./out --classes cat,dog --data-column one \
  --pair-data-column two --pair-row cat,dog
```

## Choose rows: the metadata file and subset

Every dataset gets `_authpack_metadata.parquet`, with one row per source row: its position (`mds_index`),
`shard`, `source`, `id`, `sha256`, label, and every meta and CSV column as a column of its own.
Rows that were left out (broken or unsupported files) have an empty `mds_index` and the reason in
`error`. `merge`, including `--index-only`, joins the files and renumbers the positions.

Pick rows with any tool, then copy them into a new, shuffled dataset that is verified when done:

```python
import pandas as pd
m = pd.read_parquet("out/_authpack_metadata.parquet")
m[(m.label_name == "cat") & (m.year >= "2025")]["mds_index"].dropna().astype(int).to_csv(
    "rows.txt", index=False, header=False)
```
```
authpack subset ./out ./out-small --rows rows.txt   # positions or ids, one per line
```

The copy downloads only what it holds, unlike streaming a sparse selection from a big dataset.
For a dataset made by an older authpack, `authpack describe ./out` writes the metadata file first.

## Parquet with its own columns, and the Hugging Face Hub

```
authpack convert data.parquet ./out --data-column image --label-column label --classes cat,dog
authpack convert hf://datasets/owner/name/data ./out --data-column image --classes cat,dog
```

The data column holds bytes, or a `{bytes, path}` struct as Hugging Face writes images. Labels
can be class names or numbers. `--id-column` names a column that identifies each row. The `id`
of each row is a hash of that value and the file's bytes, not the value itself, which is kept in
`meta` ([details](https://github.com/phospheneai/authpack/blob/main/docs/API.md#the-id)). Every
other column is kept as metadata (binary columns aren't, with a warning). From `hf://`, files
are read in ranges by the workers, so nothing is saved to disk, and `--resume` works as usual.

Every image is decoded completely, which catches cut-off files and is the slowest step. For a
dataset you trust, `--check header` reads only headers and is much faster.

## Check labels against the source

```
authpack verify ./out --source labels.csv                            # matched by path
authpack verify ./out --source data.parquet --source-key key --source-label label
```

Each row's label is compared with the source row that has the same key. Rows that convert left out
(broken files, for example) aren't problems: `verify` reports how many, as `left_out` in Python.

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

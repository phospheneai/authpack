# authpack API reference

Version 0.0.1.

## Command line

| Command | What it does |
|---|---|
| `authpack convert INPUT OUTPUT` | Raw folder to MDS or Parquet, or Parquet to MDS |
| `authpack scan INPUT` | Class counts and problem files; writes nothing |
| `authpack merge A B ... --out C` | Combines converted datasets into a new one |
| `authpack merge A B ... --index-only` | Combines MDS datasets without copying them |
| `authpack upload OUTPUT URL` | Uploads a converted dataset |
| `authpack verify OUTPUT` | Checks hashes, labels, metadata, ids and the sample count |

Options of `convert` (`scan` takes `--csv`, `--classes`, which it needs, and `--modality`):

| Option | Default | Meaning |
|---|---|---|
| `--to` | `mds` | `mds` or `parquet` |
| `--csv` | none | Extra metadata, one row per file |
| `--classes` | none, needed for a raw folder | Class folders, in label order |
| `--modality` | detected | Require `image`, `video` or `audio` |
| `--shard-size` | 100mb; video 256mb | Target size of an MDS shard or Parquet file |
| `--resume` | off | Continue an interrupted run |
| `--workers` | CPU cores minus 1, fewer if memory is short | Worker processes |
| `--reserve-memory` | 2gb or 20% of RAM, the larger | Memory left free for the OS |
| `--max-errors` | 100 | Stop after this many bad files |
| `--stratify` | off | Give every shard about the dataset's class mix (raw folder only) |
| `--pair` | off | Keep same-named files from different class folders (`cat/1.png`, `dog/1.jpg`) in one shard, so each shard holds equal numbers of every class (raw folder only) |

## Python

```python
authpack.convert(input, output, *, to="mds", csv=None, classes=None, modality=None,
                 shard_size=None, resume=False, workers=None, reserve_memory=None,
                 max_errors=100, stratify=False, pair=False, progress=None) -> ConvertResult
authpack.scan(input, *, csv=None, classes=None, modality=None) -> ScanReport
authpack.verify(output) -> VerifyReport
authpack.merge([a, b, ...], output=None, *, index_only=False) -> MergeResult
authpack.upload(path, destination, *, resume=False, workers=8, public=False, region=None,
                progress=None) -> UploadResult
```

- `ConvertResult`: `output`, `samples`, `classes`, `modality`, `errors`, `warnings`, `already_complete`
- `ScanReport`: `modality`, `counts`, `bad`, `skipped`, `warnings`
- `VerifyReport`: `ok`, `samples`, `counts`, `problems`
- `MergeResult`: `output`, `samples`, `modality`, `format`, `duplicates`, `warnings`
- Problems you can fix raise `authpack.AuthpackError`.

`convert` starts worker processes, so a script must call it under `if __name__ == "__main__":`.

## Input

| Type | Extensions (any case) |
|---|---|
| Image | jpg, jpeg, png, webp, bmp, tif, tiff |
| Video | mp4, mov, avi, mkv, webm |
| Audio | wav, mp3, flac, m4a, ogg |

- One conversion takes one type. `webm` and `ogg` files are opened to see whether they hold video.
- Hidden files are ignored. Other file types, and files outside a class folder, are skipped.
- With `--classes`, a folder with media in it that isn't listed stops the run.
- Parquet input needs the columns below, as written by `authpack`.

### CSV

A `path` column, relative to the input folder, plus any columns you like:

```csv
path,source,speaker
cat/batch1/001.wav,studio,spk01
```

Empty cells are left out. The class always comes from the folder, not the CSV.

## Output columns

| Column | Content |
|---|---|
| `id` | Made from the relative path and the file contents |
| `sha256` | Hash of `data` |
| `data` | Original file bytes |
| `ext`, `modality` | For example `jpg`, `image` |
| `label`, `label_name` | For example `0`, `cat` |
| `meta` | JSON: CSV columns (as text), `subfolder`, and the values below |

| Type | Read from each file |
|---|---|
| Image | `width`, `height` |
| Video | `width`, `height`, `fps`, `duration`, `codec` |
| Audio | `sample_rate`, `channels`, `duration`, `codec` |

If the CSV and the file disagree, the file wins and you get a warning. MDS stores `meta` as `json`,
so it loads as a dict. Parquet stores it as a JSON string.

Images are decoded completely. For video and audio only the header is read, so damage further into
the file may go unnoticed.

## Balancing classes across shards

Without options, `convert` shuffles files with a fixed seed (42) and fills each shard up to
`--shard-size`. Shards get about the dataset's class mix by chance only.

| Option | Effect |
|---|---|
| `--stratify` | Orders files so each class is spread evenly, in proportion to its share. Every shard gets about the dataset's class mix. |
| `--pair` | Groups files that share a subfolder and a name without extension across class folders (`cat/a/1.png`, `dog/a/1.jpg`). A group is never split, so each shard holds equal numbers of every class. |

- Both are deterministic, and both are saved in the plan: `--resume` needs the same options, and
  changing them on an existing output folder stops with a message.
- `--pair` implies the even spreading of `--stratify`. Files without a partner in every class are
  kept as groups of their own and reported as a warning; their shards are not perfectly balanced.
- Shards still fill by bytes, so samples per shard vary. A group larger than `--shard-size` gets a
  shard of its own.
- Raw folders only. Parquet input stops with an error.

## Output folder

```
out/
  index.json                 # MDS only
  part-00000/                # one shard each; Parquet writes part-00000.parquet
  _errors.jsonl              # only if files were skipped
  .authpack/                 # plan and progress, used by --resume and verify
```

| State of the output folder | What `convert` does |
|---|---|
| Missing or empty | Converts |
| Interrupted run | Stops; add `--resume` to continue |
| Finished, same input and settings | Reports complete, changes nothing |
| Input or settings changed | Stops and says what changed; use a new folder |
| Holds other files | Stops |

## Merge

```
authpack merge ./out/a ./out/b --out ./out/combined
```

- The datasets must have the same format, type and class names, and keep their `.authpack` folder.
- Data files are copied, not converted again, so you need disk space for the copy.
- The inputs are not changed. The output must be new or empty.
- Files with the same content are kept and counted in a warning.
- Shards are not reshuffled, so shuffle in your training loader.
- Run the same command to retry an interrupted merge. A process killed during a merge may leave
  a hidden `.authpack-merge-*` staging folder beside the output.

### Without copying: `--index-only`

For large MDS datasets, keep them where they are and write one index over them:

```
authpack merge ./data/a ./data/b --index-only
```

```
data/
  index.json    # new: lists the shards in a/ and b/
  .authpack/    # new: records used by verify, upload and merge
  a/            # unchanged
  b/            # unchanged
```

- The index goes in the datasets' common parent folder, or in `--out` if that folder holds them all.
- It takes almost no extra space and copies no data.
- **The combined dataset depends on `a/` and `b/`.** Moving, deleting or reconverting either breaks it.
- `verify`, `upload` and a later `merge` work on `data/`. Upload sends the shards from `a/` and `b/`.
- It refuses a folder that already has an `index.json` or `.authpack`. To include a new dataset,
  delete both from `data/` and run it again with the full list.
- MDS only. For Parquet, give your reader both folders.

## Upload

```
authpack upload ./out/train s3://my-bucket/datasets/train
authpack upload ./out/train r2://my-bucket/datasets/train
authpack upload ./out/train gs://my-bucket/datasets/train
authpack upload ./out/train hf://datasets/my-org/my-dataset
```

| Destination | Login |
|---|---|
| `s3://` | The usual AWS variables or `~/.aws`; `S3_ENDPOINT_URL` for other S3 services |
| `r2://` | `R2_ACCOUNT_ID` (or `R2_ENDPOINT_URL`), `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY` |
| `gs://` | `gcloud auth application-default login`, or `GOOGLE_APPLICATION_CREDENTIALS` |
| `hf://` | `hf auth login`, or `HF_TOKEN` |

- `--region` sets the S3 region, for example `--region ap-south-1`. Without it, `AWS_REGION` or
  `~/.aws/config` applies. It is only accepted for `s3://`: R2 chooses its own, and a Cloud Storage
  bucket keeps the region it was created in.
- Only finished datasets can be uploaded. Run `verify` first if the folder was copied.
- Hugging Face repositories are created private. Uploading to a public one needs `--public`.
- Remote files are never deleted, and a folder holding something else is not written to.
- A partial upload continues with `--resume`. Files already there with the right size are not resent.
- `_errors.jsonl` and the conversion plan stay on your machine. The records in `.authpack/` are
  uploaded, so a downloaded copy can still be verified and merged.

To train from R2 with `mosaicml-streaming`, set `S3_ENDPOINT_URL` to your R2 endpoint, put the R2
keys in the AWS variables and use an `s3://` address.

## Failures

- A file that can't be read is skipped and listed in `_errors.jsonl`. `--resume` on an interrupted
  run tries those files again.
- If a worker process dies, the run continues with fewer workers. A file that kills a worker twice on
  its own is skipped.

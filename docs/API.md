# authpack API reference

Version 0.0.8.

## Command line

| Command | What it does |
|---|---|
| `authpack convert INPUT OUTPUT` | Raw folder or Parquet (a file, a folder or `hf://datasets/...`) to MDS or Parquet |
| `authpack subset DATASET OUT --rows FILE` | Copies chosen rows into a new shuffled dataset, then verifies it |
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
| `--resume` | off | Continue an interrupted run |
| `--stratify` | off | Give every shard about the dataset's class mix |
| `--pair` | off | `A,B`: put each pair in one row, the `A` file in `data` and the `B` file in `pair_data` ([pair rows](#pair-rows)) |

For Parquet with its own column names ([details](#parquet-with-its-own-columns)):

| Option | Default | Meaning |
|---|---|---|
| `--data-column` | none | The column holding the file |
| `--label-column` | `label` | Class names or label numbers |
| `--id-column` | none | A column that identifies each row |
| `--pair-data-column` | none | A second file column, for `--pair` |

Advanced; the defaults suit most runs:

| Option | Default | Meaning |
|---|---|---|
| `--modality` | detected | Require `image`, `video` or `audio` |
| `--shard-size` | 100mb; video 256mb | Target size of an MDS shard or Parquet file |
| `--check` | `full` | `full` decodes every image, catching cut-off files; `header` reads headers only, much faster |
| `--max-errors` | 100 | Stop after this many bad files |
| `--workers` | CPU cores minus 1, fewer if memory is short | Worker processes |
| `--reserve-memory` | 2gb or 20% of RAM, the larger | Memory left free for the OS |

Options of `verify`:

| Option | Default | Meaning |
|---|---|---|
| `--source` | none | CSV, or Parquet file, folder or `hf://`, to compare each row's label with |
| `--source-key` | `path` | Column matching source rows to dataset rows: `path` matches `source` in the metadata, any other name the column of that name |
| `--source-label` | `label` | Column of the source holding the class |

Options of `subset`: `--rows` (needed), `--to`, `--shard-size`, `--stratify`, `--resume`, `--workers`.

## Python

```python
authpack.convert(input, output, *, to="mds", csv=None, classes=None, modality=None,
                 shard_size=None, resume=False, workers=None, reserve_memory=None,
                 max_errors=100, stratify=False, pair=None, data_column=None,
                 label_column=None, id_column=None, pair_data_column=None, check="full",
                 progress=None) -> ConvertResult
authpack.scan(input, *, csv=None, classes=None, modality=None) -> ScanReport
authpack.verify(output, *, source_file=None, key="path", label_column="label") -> VerifyReport
authpack.subset(dataset, output, *, rows, to="mds", shard_size=None, stratify=False,
                resume=False, workers=None, reserve_memory=None, progress=None) -> SubsetResult
authpack.merge([a, b, ...], output=None, *, index_only=False) -> MergeResult
authpack.upload(path, destination, *, resume=False, workers=8, public=False, region=None,
                progress=None) -> UploadResult
```

- `ConvertResult`: `output`, `samples`, `classes`, `modality`, `errors`, `warnings`, `already_complete`
- `ScanReport`: `modality`, `counts`, `bad`, `skipped`, `warnings`
- `VerifyReport`: `ok`, `samples`, `counts`, `problems`, `checked_against_source`, `left_out`
- `SubsetResult`: `output`, `samples`, `modality`, `errors`, `warnings`, `already_complete`, `report`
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
| `id` | A hash of the row's identity and the file contents ([below](#the-id)) |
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

### The id

`id` is the first 32 hex digits of `sha256(identity + "\0" + sha256 of the file's bytes)`, where
`identity` is:

| Input | identity |
|---|---|
| Raw folder | The file's path below the input folder, e.g. `cat/2024/001.jpg` |
| Parquet with `--id-column` | That column's value, as text |
| Parquet without `--id-column` | `<file>:<row>`, e.g. `train-0.parquet:41` |
| Parquet written by authpack | The `id` already in the file, unchanged |

So the same row with the same bytes always gets the same id, across reruns, merges and subsets;
if the bytes change, the id changes too. The id is **not** the `--id-column` value itself: that
value is kept unchanged in `meta` (and as a column of the metadata file), so match on it there.
In a pair row, `pair_id` is made the same way from `identity + "\0pair"` and the partner's bytes.

## Balancing classes across shards

Without options, `convert` shuffles files with a fixed seed (42) and fills each shard up to
`--shard-size`. Shards get about the dataset's class mix by chance only.

`--stratify` orders files so each class is spread evenly, in proportion to its share, so every
shard gets about the dataset's class mix.

- It is deterministic and saved in the plan: `--resume` needs the same options, and changing them
  on an existing output folder stops with a message.
- Shards still fill by bytes, so samples per shard vary.
- On a raw folder the mix is exact to within a file. On Parquet input it is close, not exact:
  whole row groups are dealt to the parts, then mixed (see below).
- To keep two classes exactly balanced, store them as [pair rows](#pair-rows).

## Parquet with its own columns

`--data-column` reads Parquet that wasn't written by authpack, from a file, a folder or
`hf://datasets/<owner>/<name>[/folder or file.parquet]`.

- The data column holds bytes, or a `{bytes, path}` struct. The file type comes from `path` when it
  has a known extension, otherwise from the bytes.
- `--classes` is needed. The label column holds class names (any case) or label numbers.
- Every other column goes into `meta`. Binary columns are not kept, and a warning names them.
  Dates become ISO text.
- Files and folders whose names start with `_` or `.` are skipped, as pandas and pyarrow do.
- Each part reads several row groups (about four shards' worth) chosen at random and shuffles
  their rows together, so input sorted by class doesn't give one-class shards. With
  `--stratify`, row groups are dealt so each part's class mix is near the dataset's, and the
  classes are interleaved inside the part. A worker holds its part's row groups in memory.
- Rows are counted: a row group that can't be read counts every row towards `--max-errors`.
- From the Hub, workers read row groups in ranges; nothing is saved to disk. A changed file on the
  Hub is detected by its hash, so `--resume` stops rather than mixing versions.
- A row that can't be read is skipped and listed in the metadata with its other columns.
- Parquet written by authpack converts to MDS without options. Columns added to it later are
  kept in `meta`, with a warning; where `meta` already has the key, `meta`'s value wins.

## Pair rows

`--pair A,B` writes each pair as one row. In a raw folder, files pair when they share the
subfolder and the name without extension (`cat/a/1.png` with `dog/a/1.jpg`). In Parquet, a row that already holds both files is read
with `--data-column` (class `A`) and `--pair-data-column` (class `B`); `--label-column` isn't used,
and a row missing either file is left out.

| Column | Holds |
|---|---|
| `data`, `id`, `sha256`, `ext`, `label`, `label_name`, `meta` | The file of class `A` |
| `pair_data`, `pair_id`, `pair_sha256`, `pair_ext`, `pair_label`, `pair_label_name`, `pair_meta` | Its partner of class `B` |
| `modality` | Shared |

- `A,B` must be the two classes of `--classes`, in either order.
- A file with no partner, or with more than one, is left out with a warning, and listed in the
  metadata with the reason.
- `complete.json` records `"layout": "pair"` and `"pair_classes"`. Merge refuses to mix layouts.

## The metadata file

Every dataset gets `_authpack_metadata.parquet`, with one row per source row. Its name starts with `_`, so
readers of a Parquet dataset folder (pandas, pyarrow) skip it.

| Column | Meaning |
|---|---|
| `mds_index` | Position in the dataset (Parquet: row number reading the files in order); empty if left out |
| `shard` | The shard or Parquet file that holds the row |
| `source` | Input path, or `<file>:<row>` for Parquet input |
| `id`, `sha256`, `label`, `label_name`, `ext`, `bytes` | As in the data |
| `error` | Why the row was left out (broken file, unsupported type, no such file, no partner) |
| `pair_*` | With `--pair`: the same for the partner file |
| others | Every meta and CSV column. A name that clashes with the columns above gets `meta_` in front, with a warning |

`verify` checks that every position matches the data. `merge` joins the files and renumbers
positions to match the merged index, for `--index-only` too; a column whose type differs between
the datasets (a number in one, text in another) is stored as text, with a warning. `subset` gives its copy its own file,
whose `source` still names the original input. `upload` sends it with the data.

### Where information is kept

| To | Use |
|---|---|
| Train | The data: `label` and `meta` in each sample |
| Find, count or choose rows | The metadata file: one column per field, readable with pandas |
| See which files were left out, and why | The metadata file: rows with an empty `mds_index` and an `error` |
| Glance at the files that couldn't be read | `_errors.jsonl`, one JSON line per file |

The metadata file is the full record; `meta` in the data carries the same values for your loader.

## Subset

```
authpack subset ./out ./out-small --rows rows.txt
```

- `rows.txt` holds one `mds_index` or `id` per line; blank lines and a header line are ignored.
  An id that appears more than once selects every copy.
- Rows are copied unchanged into a new, shuffled dataset, which is then verified.
- The dataset needs a metadata file. A dataset made by authpack 0.0.4 or older has none: convert
  its source again.

## Output folder

```
out/
  index.json                 # MDS only
  part-00000/                # one shard each; Parquet writes part-00000.parquet
  _authpack_metadata.parquet  # one row per source row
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

## Format version

The dataset format (the columns, the metadata file and the `.authpack` records) has a version,
`"format_version"` in `.authpack/complete.json`:

| Version | authpack | Change |
|---|---|---|
| 1 | up to 0.0.4 | Not written: a dataset without the key is version 1 |
| 2 | 0.0.5 and later | The metadata file; pair rows (`pair_*` columns); Parquet input with its own columns |

authpack refuses to read a dataset with a newer version than it knows, and a loader should do the
same. Every change to the format raises the version and is listed in
[CHANGELOG.md](https://github.com/phospheneai/authpack/blob/main/CHANGELOG.md).

## Failures

- A file that can't be read is skipped and listed in `_errors.jsonl` and, with the reason, in the
  metadata file. `verify` counts such rows in `VerifyReport.left_out`, not as problems.
  `--resume` on an interrupted run tries those files again.
- If a worker process dies, the run continues with fewer workers. A file that kills a worker twice on
  its own is skipped.

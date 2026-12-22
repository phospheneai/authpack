# Changelog

Changes that affect the dataset format raise the format version (see
[the API reference](docs/API.md#format-version)) and are marked **Format**.

## Unreleased

- **Format:** the format version is written, as `format_version` in `.authpack/complete.json`.
  authpack refuses to read a newer format. Datasets without it are version 1.
- `verify` no longer counts rows that convert left out (broken, empty or unsupported files) as
  problems, with or without `--source`. It reports how many in `VerifyReport.left_out`, and
  checks that every bad file convert reported is listed as left out in the metadata file.
- `merge` keeps the inputs' lists of bad files, so a merged dataset passes the same check.
- `describe` lists the bad files convert reported as left out.
- Documented how `id` is made, including with `--id-column`.

## 0.0.6

- Lint fixes only. No change in behavior or format.

## 0.0.5

- **Format (version 2):** every dataset gets `_authpack_metadata.parquet`, with one row per source
  row: `mds_index`, `shard`, `source`, `id`, `sha256`, label, `ext`, `bytes`, `error`, and every
  meta and CSV column as a column of its own.
- **Format:** pair rows (`--pair-row`), with `pair_data`, `pair_id`, `pair_sha256`, `pair_ext`,
  `pair_label`, `pair_label_name` and `pair_meta` columns. `complete.json` records
  `"layout": "pair"` and `"pair_classes"`.
- New commands: `subset` (copy chosen rows into a new dataset) and `describe` (write the metadata
  file of an older dataset).
- Parquet input with its own column names (`--data-column`, `--label-column`, `--id-column`,
  `--pair-data-column`), from a file, a folder or `hf://datasets/...`.
- `--stratify` works on Parquet input; each part mixes several row groups.
- `verify --source` compares each row's label with a CSV or Parquet source.
- `--check header` reads only image headers.
- Columns that are dropped, renamed or stored as text are reported as warnings.

## 0.0.4

- `--stratify` and `--pair` for raw folders: balance classes across shards.

## 0.0.3

- `merge --index-only`. Hardened resume, merge, verify and Parquet input.

## 0.0.2

- `--classes` is required; there are no default class names.

## 0.0.1

- First release: `convert`, `scan`, `verify`, `merge` and `upload`.

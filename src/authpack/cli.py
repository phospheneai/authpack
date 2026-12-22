"""The `authpack` command line."""

import typer

import authpack

app = typer.Typer(no_args_is_help=True, add_completion=False)
SHOWN = 20  # problem files listed before the rest are summarised

CsvOpt = typer.Option(None, "--csv", help="Extra metadata, with a 'path' column.")
ClassesOpt = typer.Option(None, "--classes", help="Class names in label order, e.g. cat,dog. [needed for a raw folder]")
ModalityOpt = typer.Option(None, "--modality", help="Require image, video or audio.")
DatasetsArg = typer.Argument(..., help="Two or more converted datasets.")


def _fail(error: Exception):
    typer.echo(f"error: {error}", err=True)
    raise typer.Exit(1)


def _print_version(value: bool) -> None:
    if value:
        typer.echo(authpack.__version__)
        raise typer.Exit()


def _list(title: str, lines: list) -> None:
    if lines:
        typer.echo(f"{title} ({len(lines)}):")
        for line in lines[:SHOWN]:
            typer.echo(f"  {line}")
        if len(lines) > SHOWN:
            typer.echo(f"  ... and {len(lines) - SHOWN} more")


@app.callback()
def main(
    version: bool = typer.Option(
        False, "--version", callback=_print_version, is_eager=True, help="Show the version."
    ),
):
    """Pack classification datasets into MDS or Parquet."""


@app.command()
def convert(
    input: str = typer.Argument(
        ..., help="Raw class folder, Parquet file or folder, or hf://datasets/<owner>/<name>."
    ),
    output: str = typer.Argument(..., help="Output folder."),
    to: str = typer.Option("mds", "--to", help="mds or parquet."),
    csv: str = CsvOpt,
    classes: str = ClassesOpt,
    modality: str = ModalityOpt,
    shard_size: str = typer.Option(
        None, "--shard-size", help="e.g. 100mb. [default: 100mb; video 256mb]"
    ),
    resume: bool = typer.Option(False, "--resume", help="Continue an interrupted run."),
    workers: int = typer.Option(None, "--workers", help="[default: CPU cores minus 1]"),
    reserve_memory: str = typer.Option(
        None, "--reserve-memory", help="Left free for the OS. [default: 2gb or 20%]"
    ),
    max_errors: int = typer.Option(100, "--max-errors", help="Stop after this many bad files."),
    stratify: bool = typer.Option(
        False,
        "--stratify",
        help="Give every shard about the dataset's class mix (Parquet: close to it).",
    ),
    pair: bool = typer.Option(
        False,
        "--pair",
        help="Keep same-named files from different classes (cat/1.png, dog/1.jpg) in one shard.",
    ),
    pair_row: str = typer.Option(
        None,
        "--pair-row",
        help="Put each same-named pair in one row: e.g. cat,dog puts the cat file in data and "
        "the dog file in pair_data.",
    ),
    data_column: str = typer.Option(
        None, "--data-column", help="Parquet: the column holding the file bytes."
    ),
    label_column: str = typer.Option(
        None, "--label-column", help="Parquet: the column holding the class. [default: label]"
    ),
    id_column: str = typer.Option(
        None, "--id-column", help="Parquet: a column that identifies each row."
    ),
    pair_data_column: str = typer.Option(
        None,
        "--pair-data-column",
        help="Parquet: a second file column; with --pair-row, each row becomes a pair row.",
    ),
    check: str = typer.Option(
        "full", "--check", help="full: decode every image. header: read headers only, faster."
    ),
):
    """Convert a raw folder to MDS or Parquet, or Parquet to MDS."""

    def progress(done: int, total: int) -> None:
        typer.echo(f"\rparts {done}/{total}", nl=done == total, err=True)

    try:
        result = authpack.convert(
            input,
            output,
            to=to.lower(),
            csv=csv,
            classes=classes,
            modality=modality.lower() if modality else None,
            shard_size=shard_size,
            resume=resume,
            workers=workers,
            reserve_memory=reserve_memory,
            max_errors=max_errors,
            stratify=stratify,
            pair=pair,
            pair_row=pair_row,
            data_column=data_column,
            label_column=label_column,
            id_column=id_column,
            pair_data_column=pair_data_column,
            check=check.lower(),
            progress=progress,
        )
    except (authpack.AuthpackError, OSError) as err:
        _fail(err)
    except KeyboardInterrupt:
        typer.echo("\nstopped. Run the same command with --resume to continue.", err=True)
        raise typer.Exit(130) from None
    for warning in result.warnings:
        typer.echo(f"warning: {warning}", err=True)
    if result.already_complete:
        typer.echo(f"already complete: {result.samples} {result.modality} samples in {output}")
    else:
        labels = ", ".join(f"{name}={number}" for number, name in enumerate(result.classes))
        typer.echo(f"classes: {labels}")
        typer.echo(f"done: {result.samples} {result.modality} samples in {output}")
    if result.errors:
        typer.echo(f"{len(result.errors)} bad file(s) skipped, see {output}/_errors.jsonl")


@app.command()
def scan(
    input: str = typer.Argument(..., help="Raw class folder."),
    csv: str = CsvOpt,
    classes: str = ClassesOpt,
    modality: str = ModalityOpt,
):
    """Show class counts and problem files. Writes nothing."""
    try:
        report = authpack.scan(
            input, csv=csv, classes=classes, modality=modality.lower() if modality else None
        )
    except (authpack.AuthpackError, OSError) as err:
        _fail(err)
    typer.echo(f"type: {report.modality}")
    for name, count in report.counts.items():
        typer.echo(f"{name}: {count}")
    _list("bad files", [f"{path}: {why}" for path, why in report.bad.items()])
    _list("skipped files", [f"{path}: {why}" for path, why in report.skipped.items()])
    for warning in report.warnings:
        typer.echo(f"warning: {warning}")


@app.command()
def merge(
    inputs: list[str] = DatasetsArg,
    out: str = typer.Option(
        None, "--out", help="New folder for the copy. With --index-only, the folder holding them."
    ),
    index_only: bool = typer.Option(
        False, "--index-only", help="MDS: write an index over the datasets, copying nothing."
    ),
):
    """Combine converted datasets into one. The inputs are not changed."""
    try:
        result = authpack.merge(inputs, out, index_only=index_only)
    except (authpack.AuthpackError, OSError) as err:
        _fail(err)
    except KeyboardInterrupt:
        typer.echo("\nstopped. Run the same command again.", err=True)
        raise typer.Exit(130) from None
    for warning in result.warnings:
        typer.echo(f"warning: {warning}", err=True)
    typer.echo(f"done: {result.samples} {result.modality} samples in {result.output}")


@app.command()
def upload(
    path: str = typer.Argument(..., help="A converted dataset."),
    destination: str = typer.Argument(..., help="s3://, r2://, gs:// or hf://datasets/..."),
    resume: bool = typer.Option(False, "--resume", help="Continue a partial upload."),
    workers: int = typer.Option(8, "--workers", help="Parallel uploads."),
    public: bool = typer.Option(False, "--public", help="Hugging Face: allow a public repository."),
    region: str = typer.Option(None, "--region", help="S3 bucket region. [default: your AWS one]"),
):
    """Upload a converted dataset to S3, R2, Google Cloud Storage or Hugging Face."""

    def progress(done: int, total: int) -> None:
        typer.echo(f"\rfiles {done}/{total}", nl=done == total, err=True)

    try:
        result = authpack.upload(
            path,
            destination,
            resume=resume,
            workers=workers,
            public=public,
            region=region,
            progress=progress,
        )
    except (authpack.AuthpackError, OSError) as err:
        _fail(err)
    except KeyboardInterrupt:
        typer.echo("\nstopped. Run the same command with --resume to continue.", err=True)
        raise typer.Exit(130) from None
    if result.already_uploaded:
        typer.echo(f"already uploaded: {result.samples} samples at {destination}")
    else:
        typer.echo(f"done: {result.files} files, {result.samples} samples at {destination}")


@app.command()
def subset(
    dataset: str = typer.Argument(..., help="A converted dataset with a metadata file."),
    output: str = typer.Argument(..., help="New folder for the chosen rows."),
    rows: str = typer.Option(
        ..., "--rows", help="File with one mds_index or id per line, e.g. made from its metadata file."
    ),
    to: str = typer.Option("mds", "--to", help="mds or parquet."),
    shard_size: str = typer.Option(None, "--shard-size", help="e.g. 100mb."),
    stratify: bool = typer.Option(
        False, "--stratify", help="Give every shard about the subset's class mix."
    ),
    resume: bool = typer.Option(False, "--resume", help="Continue an interrupted run."),
    workers: int = typer.Option(None, "--workers", help="[default: CPU cores minus 1]"),
):
    """Copy chosen rows, unchanged, into a new shuffled dataset, then verify it."""

    def progress(done: int, total: int) -> None:
        typer.echo(f"\rparts {done}/{total}", nl=done == total, err=True)

    try:
        result = authpack.subset(
            dataset,
            output,
            rows=rows,
            to=to.lower(),
            shard_size=shard_size,
            stratify=stratify,
            resume=resume,
            workers=workers,
            progress=progress,
        )
    except (authpack.AuthpackError, OSError) as err:
        _fail(err)
    except KeyboardInterrupt:
        typer.echo("\nstopped. Run the same command with --resume to continue.", err=True)
        raise typer.Exit(130) from None
    for warning in result.warnings:
        typer.echo(f"warning: {warning}", err=True)
    state = "already complete" if result.already_complete else "done"
    typer.echo(f"{state}: {result.samples} {result.modality} samples in {output}, verified")


@app.command()
def describe(dataset: str = typer.Argument(..., help="A converted dataset with no metadata file.")):
    """Write the metadata file of a dataset made by an older authpack. Reads every row once."""
    try:
        result = authpack.describe(dataset)
    except (authpack.AuthpackError, OSError) as err:
        _fail(err)
    for warning in result.warnings:
        typer.echo(f"warning: {warning}", err=True)
    state = "already described" if result.already_described else "done"
    typer.echo(f"{state}: {result.rows} rows in {dataset}")


@app.command()
def verify(
    output: str = typer.Argument(..., help="A converted dataset."),
    source: str = typer.Option(
        None, "--source", help="CSV or Parquet to compare each row's label with."
    ),
    source_key: str = typer.Option(
        "path", "--source-key", help="Column matching source rows to dataset rows."
    ),
    source_label: str = typer.Option(
        "label", "--source-label", help="Column of the source holding the class."
    ),
):
    """Check that a converted dataset is intact."""
    try:
        report = authpack.verify(
            output, source_file=source, key=source_key, label_column=source_label
        )
    except (authpack.AuthpackError, OSError) as err:
        _fail(err)
    for name, count in sorted(report.counts.items()):
        typer.echo(f"{name}: {count}")
    if source:
        typer.echo(f"labels checked against the source: {report.checked_against_source}")
    if report.left_out:
        typer.echo(f"left out at conversion, with the reason in the metadata: {report.left_out}")
    _list("problems", report.problems)
    typer.echo(f"{'ok' if report.ok else 'FAILED'}: {report.samples} samples")
    if not report.ok:
        raise typer.Exit(1)

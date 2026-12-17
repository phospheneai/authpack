# Examples

## Train and test sets

Each is its own conversion.

```
authpack convert ./train_raw ./out/train --classes cat,dog,bird
authpack convert ./test_raw  ./out/test --classes cat,dog,bird
```

## One class on its own

Give the full class list, so the folder keeps the label it has in your full sets.

```
authpack convert ./extra_raw ./out/extra --classes cat,dog,bird
```

## Resume after an interruption

```
authpack convert ./train_raw ./out/train --classes cat,dog,bird --resume
```

## Reading the result with Mosaic streaming

```python
from streaming import StreamingDataset

dataset = StreamingDataset(local="out/train", shuffle=True, batch_size=32)
sample = dataset[0]
sample["data"], sample["label"], sample["meta"]
```

`data` holds the file's bytes. Decode them in your dataloader, for example with
`PIL.Image.open(io.BytesIO(sample["data"]))` for images.

## Balanced shards

Every shard with the dataset's class mix:

```
authpack convert ./data ./out --classes cat,dog --stratify
```

Same-named pairs (`cat/1.png` with `dog/1.jpg`) kept together, so each shard holds equal numbers
of each class:

```
authpack convert ./data ./out --classes cat,dog --pair
```

## Combine two datasets

```
authpack merge ./out/batch1 ./out/batch2 --out ./out/all
```

For large MDS datasets, combine them without copying. The index is written into `./out`:

```
authpack merge ./out/batch1 ./out/batch2 --index-only
```

## Upload

```
authpack upload ./out/train s3://my-bucket/train --region ap-south-1
authpack upload ./out/train hf://datasets/my-org/my-dataset
```

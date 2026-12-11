# Examples

## Train and test sets

Each is its own conversion.

```
authpack convert ./train_raw ./out/train
authpack convert ./test_raw  ./out/test
```

## One class on its own

A folder with only `real/` is valid. Its files get the same label as in your two-class sets.

```
authpack convert ./extra_raw ./out/extra
```

## Resume after an interruption

```
authpack convert ./train_raw ./out/train --resume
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

## Combine two datasets

```
authpack merge ./out/batch1 ./out/batch2 --out ./out/all
```

## Upload

```
authpack upload ./out/train s3://my-bucket/train --region ap-south-1
authpack upload ./out/train hf://datasets/my-org/my-dataset
```

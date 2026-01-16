import json, pandas as pd, pathlib

jsonl_path = pathlib.Path("/home/hlmquan/beer/ocr_results.jsonl")
with jsonl_path.open() as f:
    rows = [json.loads(line) for line in f if line.strip()]

df = pd.DataFrame(rows)
df["path"] = df["path"].apply(lambda p: pathlib.Path(p).name)
df["texts_joined"] = df["texts"].apply(lambda xs: ", ".join(xs))
df.to_csv(jsonl_path.with_suffix(".csv"), index=False)
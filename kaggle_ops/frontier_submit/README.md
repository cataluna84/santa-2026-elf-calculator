# Verified frontier merge notebook

`build_notebook.py` writes `frontier-merge.ipynb`. The notebook exact-replays every `id,program` CSV under
`/kaggle/input`. For each puzzle it keeps the shortest valid program and writes `submission.csv`.

```
python kaggle_ops/frontier_submit/build_notebook.py
KAGGLE_API_TOKEN=... kaggle kernels push -p kaggle_ops/frontier_submit
kaggle competitions submit santa-2026 -k cataluna84/santa-2026-verified-frontier-merge -v <N> -f submission.csv -m "..."
```

To add our own improvements, put them in a dataset and list it in `dataset_sources` in `kernel-metadata.json`.

# attn-bench

Trains a small ViT to compare Morphottention with standard attention.

Run from this directory:

```bash
python -m src.main --dataset stl10 --data-root ~/Datasets
```

`--epochs` overrides the preset. Presets are in `src/configs/presets.py`, and the best checkpoint is written to `models/`.

The attention implementation is picked with `ATTN_MOROPHO`:

| Value | Attention |
|---|---|
| `0` (default) | Dot-product attention |
| `1` | Morphottention CUDA kernels |

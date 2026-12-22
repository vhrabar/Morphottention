# attn-bench

Trains a small ViT to compare Morphottention with standard attention.

Run from this directory:

```bash
python -m src.main --dataset stl10 --data-root ~/Datasets
```

`--epochs` overrides the preset. Presets are in `src/configs/presets.py`, and the best checkpoint is written to `models/`.

The attention implementation is picked with `--attention`:

| Value | Attention |
|---|---|
| `default` | Dot-product attention |
| `morpho` | Morphottention CUDA kernels |

Attention options:

| Option | Meaning | Attention |
|---|---|---|
| `--score` | Attention score, selects `morpho` by itself: `soft_hamming` (default), `shared`, `separate`, `product_jaccard`, `weighted_l1` or `minmax_jaccard` | Morphottention |
| `--cube-m` | Cube width per head, from 1 to 128. 64 by default | Morphottention |
| `--scale` | Softmax scale, `cube_m**-0.5` by default. The Jaccard scores need a larger one | Morphottention |
| `--mask-diag` | Tokens do not attend to themselves | both |
| `--causal` | Tokens only attend to themselves and earlier tokens. The class token comes first, so it then sees no patches and the classifier cannot learn | both |

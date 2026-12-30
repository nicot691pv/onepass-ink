# OnePass Ink

*By Nicolas Trabet, December 2026. Code and weights under the MIT licence.*

**A drop-in ink reader for flattened 9.4 µm surface volumes. More accurate than reader-v3 on two scrolls outside its training, and about 6 to 17 times faster than Reader V5 on a 6 GB laptop GPU. Reader V5 stays better on hand-traced letters, and we show by how much.**

OnePass Ink is a checkpoint with the reader-v3 architecture. In a single pass it imitates a slow ensemble of three readers, each averaged over four rotations. It loads unchanged in the Vesuvius Challenge ink inference command.

## Use it

Download `onepass-ink.pth` from the [release page](https://github.com/nicot691pv/onepass-ink/releases/latest) (272,902,597 bytes, SHA-256 `1864344266dcfbe1b36df1b0d2d9da60bb1bc4d410b72fbc8abdf4d75461ea5d`).

**With the official command** of [villa](https://github.com/ScrollPrize/villa), once `vesuvius` and `vc-reader` are installed as its [README](https://github.com/ScrollPrize/villa/tree/main/vesuvius) explains:

```bash
python -m vesuvius.ink_detection.inference.infer surface.zarr onepass-ink.pth ink.tif \
    --overlap 0.5 --blend-mode hann --direction both --no-compile
```

**With the short program here**, which does not need `vc-reader`, normalises on the GPU and gives practically the same maps (correlation 0.9997 on one PHerc0814 window):

```bash
git clone --filter=blob:none https://github.com/ScrollPrize/villa.git
git -C villa checkout 521da2e0150349d3cbff46c549b5cec9ed479a37   # main, 29 December 2026
pip install -r requirements.txt
export PYTHONPATH=$PWD/villa/vesuvius/src

python read_ink.py surface.zarr onepass-ink.pth ink.tif --direction both                         # precise
python read_ink.py surface.zarr onepass-ink.pth ink.tif --direction both --overlap 0.15 --batch 3  # fast
```

Input: a uint8 surface volume with axes (layers, height, width) and at least 17 layers, as Zarr, `.npy` or multi-page TIFF. Use `--direction both` when you do not know the layer order, and keep the map where letters appear. The scores below were measured with the code of villa pull request 2802. Both ways also run with the villa commit above and with the current head of that pull request (`fb06d07`), and give the same maps on both, checked on a small synthetic volume on CPU.

## Results

The choice of the model was frozen in writing before any of our final readers saw these windows. Each reader then read them once, with no retuning. The "original x" columns come from a second reading made after the test, see below. Windows are 1040 x 1040 pixels, about 1 cm². Per-window values are in [`results/`](results).

### PHerc0841: 18 windows on 3 sheets, against the public fine-scan ink prediction

| Reader | Correlation | AUC | Correlation, original x | AUC, original x |
|---|---|---|---|---|
| reader-v4 | 0.647 | 0.893 | 0.639 | 0.891 |
| Reader V5 (default) | 0.708 | 0.918 | 0.709 | 0.920 |
| reader-v3 | 0.710 | 0.909 | 0.702 | 0.909 |
| OnePass Ink, overlap 0.15 (fast) | 0.721 | 0.922 | 0.719 | 0.921 |
| **OnePass Ink, overlap 0.5 (precise)** | **0.729** | **0.927** | **0.725** | **0.924** |

Precise reading minus reader-v3: +0.019 correlation (95 % interval +0.012 to +0.026, 16 windows of 18). Minus Reader V5: +0.020 (+0.006 to +0.035, 13 of 18). By sheet, the gain is clear on two sheets and absent on the third (+0.001 against reader-v3, -0.003 against V5). The fast reading beats reader-v3 but is level with V5. With original x, the precise reading is +0.023 above reader-v3 (+0.012 to +0.035, 14 of 18) and +0.016 above V5 (+0.003 to +0.028, 12 of 18). In AUC with original x, it is level with V5 (+0.005, -0.002 to +0.011).

![PHerc0841, sheet 1](images/PHerc0841_20260220213127_120_36.png)
![PHerc0841, sheet 2](images/PHerc0841_20260220214732_102_36.png)
![PHerc0841, sheet 3](images/PHerc0841_20260221022814_102_30.png)

### PHerc0846B: 16 windows on 2 pages, against hand-traced letters

AUC of the traced strokes against papyrus within 3 mm of a stroke.

| Reader | AUC | AUC, original x |
|---|---|---|
| reader-v3 | 0.807 | 0.819 |
| reader-v4 | 0.815 | 0.820 |
| OnePass Ink, overlap 0.5 (precise) | 0.829 | 0.837 |
| OnePass Ink, overlap 0.15 (fast) | 0.830 | 0.836 |
| **Reader V5 (default)** | **0.875** | **0.876** |

**Reader V5 is clearly better here**: 0.046 above ours (0.030 to 0.062), on 15 windows of 16. OnePass Ink beats reader-v3 by 0.022 (0.006 to 0.037) and is level with reader-v4. Our own first recipe, trained with fewer unlabelled windows, scored 0.838 here, 0.009 above the final one. With original x, V5 is 0.039 above ours (0.025 to 0.054, 15 of 16), and ours is 0.017 above reader-v3 (0.008 to 0.026, 14 of 16).

![PHerc0846B, page b03](images/PHerc0846B_b03_1095_573.png)
![PHerc0846B, page g161](images/PHerc0846B_g161_1092_451.png)

The images come from the test reading and are shown in the original left-right orientation. They show the first window of each sheet or page in file-name order, a rule set before the test. Every map is stretched the same way, from its 1st to its 99th percentile.

### Speed

RTX 4050 Laptop, 6 GB. Median of 3 rounds on 8 windows (7.6 cm²), data already in memory.

| Reader | s per cm² | GPU memory |
|---|---|---|
| Reader V5, batch 2 | 8.9 | 2.4 GB |
| reader-v3, overlap 0.5, CPU normalisation | 2.2 | 0.6 GB |
| OnePass Ink, overlap 0.5 | 1.3 | 0.8 GB |
| OnePass Ink, overlap 0.15, batch 3 | 0.43 | 2.6 GB |

Batch 2 is the fastest V5 setting we measured on this card; its default batch of 6 does not fit in 6 GB. The gain over reader-v3 comes from the reading code, and would help reader-v3 too. Counting loading time, the ratios to V5 are about 6 and 17.

## How it was trained

- **Start:** [reader-v3](https://huggingface.co/domenicor046/reader-v3) by Domenico Russo (MIT).
- **Teacher:** mean of reader-v3, [reader-v4](https://huggingface.co/domenicor046/reader-v4) (MIT) and an earlier reader of ours, each over four rotations. That earlier reader was fine-tuned from reader-v3 on fine-scan predictions and on 42 hand-labelled windows of the official open data (`ink-labels`, version 20260918: 38 on PHerc0139, 3 on PHerc0500P2, 1 on PHerc0009B). Reader V5 took no part in the training.
- **Loss:** half imitation of the teacher, half the public fine-scan ink prediction where there is one.
- **Data:** 398 windows. 294 have a fine-scan prediction (PHerc0139, PHerc0009B, PHerc0500P2). 104 have none and use the teacher only (PHerc0009B, 0139, 0172, 0211, 0306B, 0500P2, 0800, 1447); they make up half of the draws.
- **Settings:** 15,000 steps, batch 8, patches of 256 x 256, SGD (momentum 0.99, Nesterov, weight decay 3e-5), peak learning rate 2e-3, cosine decay, seed 0. Random rotation, depth shift, tilt and mild noise. 3 h 50 on the 6 GB laptop GPU.
- **Final weights:** 75 % trained running average and 25 % reader-v3, at step 12,000.

PHerc0814 was used to pick the step, the blend and the recipe among ten runs, so our scores on it are optimistic. On its recomputed and original scans, at overlap 0.15, correlation is 0.676 and 0.636. A second seed of the same recipe gives the same rounded scores. Reader-v3 gives 0.653 and 0.619, Reader V5 0.662 and 0.626, both at overlap 0.5. At overlap 0.5, OnePass Ink gives 0.679 and 0.641.

The checkpoint file keeps the configuration block of reader-v3, which the loader needs. Its training paths and data lists describe reader-v3, not this model.

## Limits

- **The PHerc0841 reference is a model output,** close to our training targets. It can reward shared mistakes and favours us over V5. PHerc0846B, traced by hand, is the fairer test of letters, and V5 wins it.
- **The PHerc0846B strokes were traced over maps from reader-v3, reader-v4 and Studio.** This should favour those readers and ours.
- **These scrolls were not fully unseen.** Reader-v3, reader-v4 and an earlier reader of ours had been scored on hand-labelled windows of PHerc0841. The author of V5 had published results on PHerc0846B.
- **Layer order was set beforehand and was the same for all readers:** with reader-v3 against the reference on PHerc0841, with V5's own detector on PHerc0846B.
- **Left-right orientation:** when the layer order was reversed (all test windows), we also flipped the x axis, as in our training. The official `--direction reverse` flips the layers only. After the test we read every window again that way: these are the "original x" columns. The conclusions hold, with small changes in both directions. The model had already been frozen.
- **Few sheets:** three on one scroll, two pages on the other.
- We claim no new letters.

## Licence and credits

Author: Nicolas Trabet. Code and weights: MIT (see `LICENSE`).

The training data, scans and fine-scan predictions come from the [Vesuvius Challenge open data](https://scrollprize.org), published under CC BY-NC 4.0. The images in `images/` show these data and keep that licence. The PHerc0846B strokes and surfaces come from [pherc0846b-wsmv3-herculabels](https://github.com/daviddemeij/pherc0846b-wsmv3-herculabels) (CC BY-NC 4.0), used for testing only.

Thanks to Domenico Russo for reader-v3, reader-v4 and Reader V5, and to the Vesuvius Challenge team for the data and the inference code.

# Papsmear Helper

Point a Jupyter notebook at a folder of Pap smear photos and get back one annotated photo per input: every nucleus is outlined and graded on the Bethesda scale (NILM, ASC-US, LSIL, ASC-H, HSIL, SCC), or grouped as healthy / low-grade / ASC-H+.

> **Research prototype, not a diagnostic tool.** Grades are model suggestions for a trained cytologist to review. On held-out test photos the detector found about 70% of the graded cells and the classifier was about 66% correct on the cells it found; ASC-H, HSIL and SCC are the hardest grades. The model was trained on one dataset (CRIC) and may do much worse on photos from a different microscope or stain.

## How it works
photo -> nucleus U-Net (ResNet50 encoder) -> clean-up (threshold 0.6, drop blobs under 250 px and crescent shapes) -> optional "rescue" circles for deleted small blobs -> 192 px window per nucleus -> six-class classifier -> label.

## Setup
```
pip install -r requirements.txt
```
Folder layout:
```
Papsmear_Helper/
  Final_Pipeline.ipynb
  pipeline.py  compare_embeddings.py  finetune_classifier.py
  train_nucleus_unet.py  postprocess_eval.py
  models/
    unet_resnet50_cric_nuclei.pth
    classifier_all.pth
  photos/          <- put your images here (or set PHOTO_DIR)
```

## Use
Open `Final_Pipeline.ipynb`, edit the settings cell, run all cells.

| setting | meaning |
|---|---|
| `PHOTO_DIR` | folder of photos (`.png .jpg .jpeg .tif .tiff .bmp`) |
| `MODE` | `"six"` = six grades, `"three"` = healthy / low-grade / ASC-H+ (predictions are grouped by adding probabilities) |
| `RESCUE` | `True` = grade a typical-size circle where the clean-up would delete a blob (white ring and `*` in the output) |
| `SHOW` | how many results to display in the notebook (all are saved) |

Outputs in `results/`: `overlays/<photo>_overlay.png`, `cells.csv` (one row per nucleus, with all six probabilities) and `summary.csv` (one row per photo).

A command-line version also exists: `python pipeline.py --nucleus-ckpt models/unet_resnet50_cric_nuclei.pth --classifier models/classifier_all.pth --image-dir photos --out results [--rescue] [--label-all]` (it always uses six grades).

## Model files
The two `.pth` files are large (roughly 100 MB or more each). GitHub rejects files over 100 MB, so use Git LFS (`git lfs track "*.pth"`) or attach them to a GitHub Release and tell users to download them into `models/`.

## Data credit

The models were trained on the **CRIC Cervix Collection**, released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The trained model files in `models/` are derived from that dataset. If you use this project or the dataset, please cite:

> Rezende, M. T., Silva, R., Bernardo, F. d. O., Tobias, A. H. G., Oliveira, P. H. C., Machado, T. M., Costa, C. S., Medeiros, F. N. S., Ushizima, D. M., Carneiro, C. M., & Bianchi, A. G. C. (2021). CRIC searchable image database as a public platform for conventional pap smear cytology data. *Scientific Data*, 8(1), 151. [https://doi.org/10.1038/s41597-021-00933-8](https://doi.org/10.1038/s41597-021-00933-8)

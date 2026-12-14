# Development of a Real-Time Ultrasound Breast Imaging Reporting and Data Scoring System (BI-RADS) Using a Deep Learning Algorithm

This is my final year project, and **it is still in progress**. The goal is a system that scores breast ultrasound
lesions as **BI-RADS 2, 3, 4 or 5** in real time. What is in this repository so far is the scoring model itself.
A U-Net finds the lesion, I compute eight shape and texture features from the mask it draws, and a three-stage
cascade classifier (a CNN image embedding joined with those features) gives the score.

## Where the project is now

| Part | Status |
|---|---|
| Lesion segmentation (U-Net) | done |
| Feature extraction and cascade classifier, 20 backbones compared | done |
| Lesion-only vs whole-image experiment | done (results below) |
| External testing on data the model has not seen | **under way** |
| Real-time version (speed measurement, live input, no hand-drawn boxes) | **not started yet**, planned after external testing |

So nothing here claims the system is real-time yet. The numbers below are from an internal test split of
two public datasets.

## The experiment in this repository

One question I wanted to answer along the way: **does the classifier do better when it only sees the lesion,
or when it sees the whole image?** So I trained everything twice, changing only the input:

| `--input-mode` | What the CNN sees |
|---|---|
| `mask_only` | the lesion pixels only; the background is set to zero with the U-Net mask |
| `full` | the same cropped, contrast-enhanced image, with the background left in |

Everything else is the same for both (split, features, augmentation, hyper-parameters, seed, evaluation),
so any difference in the results comes from the input type.

## Pipeline

```mermaid
flowchart LR
    A[Ultrasound image] --> B[CLAHE]
    B --> C[U-Net ResNet34<br/>lesion mask]
    C --> D[8 morphology features]
    B --> E{input mode}
    C --> E
    E -->|full| F[CNN backbone]
    E -->|mask_only| F
    D --> G[Fusion head]
    F --> G
    G --> H[Stage 1<br/>benign vs malignant]
    H -->|benign| I[Stage 2a<br/>BI-RADS 2 vs 3]
    H -->|malignant| J[Stage 2b<br/>BI-RADS 4 vs 5]
```

## Results

Test split: 323 images, patient-level 70/15/15 split (no patient appears in two splits). Every model was
trained twice with everything else identical: once on the **lesion only** (background removed with the U-Net mask,
`mask_only`) and once on the **whole image** (the image around the lesion with the surrounding tissue kept, `full`).
For BUS-BRA that image is cropped around the lesion box with a margin; BrEaST images are used whole.

**20 ImageNet-pretrained backbones** were trained with one seed. The five below were then repeated with three seeds
(mean ± SD over seeds 42, 43, 44; Val = mean best validation accuracy of the three stages, lesion-only model):

| Model | Lesion-only accuracy | Lesion-only kappa | Whole-image accuracy | Whole-image kappa | Val |
|---|---|---|---|---|---|
| EfficientNet-B0 | 0.627 ± 0.005 | 0.716 ± 0.020 | 0.514 ± 0.015 | 0.622 ± 0.009 | 0.795 |
| ConvNeXt-Tiny | 0.613 ± 0.016 | 0.689 ± 0.017 | 0.512 ± 0.022 | 0.626 ± 0.035 | 0.824 |
| DenseNet201 | 0.610 ± 0.003 | 0.675 ± 0.022 | 0.523 ± 0.002 | 0.613 ± 0.010 | 0.803 |
| VGG16 | 0.606 ± 0.008 | 0.664 ± 0.024 | 0.4888 ± 0.013 | 0.606 ± 0.023 | 0.808 |
| MobileNetV3-Large | 0.605 ± 0.020 | 0.706 ± 0.022 | 0.519 ± 0.008 | 0.608 ± 0.008 | 0.797 |

**Main finding:** the lesion-only input gave a higher quadratic weighted kappa than the whole image in 19 of 20
backbones and a higher accuracy in 15 (tied in 1, lower in 4). The average gain was about +2 points accuracy and
+0.05 kappa over the 20 backbones, and about +3.5 points and +0.07 for the five models with three seeds.
The effect is small. On a test set of only 323 images, one comparison on its own is often not strong enough to be
statistically significant, so I read this as a small improvement that shows up again and again, not as a proven
large one. (`scripts/06_compare_input_modes.py` gives the bootstrap interval and McNemar p-value if you want to
check each backbone yourself.)

Full tables for all 20 backbones: [`docs/results_summary.md`](docs/results_summary.md) and
[`results/all_backbones_summary.csv`](results/all_backbones_summary.csv).

**A note on picking the best model.** EfficientNet-B0 has the highest test accuracy and kappa, but I picked it by
looking at test performance, so its numbers may be a little optimistic. ConvNeXt-Tiny has the highest validation
accuracy (0.824), and all five models are close on validation (0.795 to 0.824).
The backbones were trained in separate notebooks, each with its own U-Net, so comparing one backbone with another
is only approximate. The controlled comparison is lesion-only vs whole-image *within* one backbone.

`scripts/06_compare_input_modes.py` reports the paired difference with a 95% patient-level bootstrap confidence
interval and an exact McNemar test for each backbone.

## Setup

```bash
pip install -r requirements.txt
pip install -e .            # optional; scripts also work from the repo root
```

The datasets are **not** included. Download them yourself and point the code at them with these variables:

| Variable | Meaning |
|---|---|
| `BIRADS_BREAST_DIR` | BrEaST folder with images + masks (png) |
| `BIRADS_BREAST_XLSX` | BrEaST clinical-data spreadsheet |
| `BIRADS_BUSBRA_ROOT` | BUS-BRA folder containing `Images/`, `Masks/`, `bus_data.csv` |
| `BIRADS_WORK_DIR` | output folder (default `./outputs`) |
| `BIRADS_MEDICAL_WEIGHTS_DIR` | only for the RadImageNet backbones (see below) |

Datasets: **BUS-BRA** (Gómez-Flores et al., *Medical Physics*, 2024) and **BrEaST-Lesions_USG**
(Pawłowska et al., *Scientific Data*, 2024; hosted on The Cancer Imaging Archive). If you use them, please cite the
original papers and follow each dataset's licence.

## Quick start

**To rerun everything from start to finish with one command:**

```bash
python scripts/run_all.py --backbones vgg16 --seeds 42 43 44        # the VGG16 experiment
python scripts/run_all.py --backbones all_except_vgg16 --seeds 42    # screen all other backbones
```

This trains from scratch: the U-Net first, then both input modes for each backbone you chose. It evaluates on the
test split and writes one comparison per backbone plus `outputs/results/summary_all_backbones.md`. You can pass
`core`, `extra`, `all`, `all_except_vgg16`, or a list of names. I also made ready-to-run Kaggle notebooks:

* `notebooks/run_1_vgg16.ipynb`: VGG16 only, 3 seeds.
* `notebooks/run_2a` to `run_2e`: every other backbone, 5 at a time so each one fits in a Kaggle GPU session
  (1 seed to screen, then re-run the best ones with 3 seeds). They can reuse notebook 1's U-Net and split so
  all models are compared on the same data.
* `notebooks/run_3_merge_results.ipynb`: puts the results of all the notebooks in one table.

| Notebook | Backbones |
|---|---|
| 1 | vgg16 |
| 2a | efficientnet_b0, efficientnet_b1, efficientnet_b2, efficientnet_b3, efficientnet_b4 |
| 2b | resnet18, resnet34, resnet50, resnet101, resnext50_32x4d |
| 2c | densenet121, densenet201, convnext_tiny, efficientnet_v2_s, regnet_y_800mf |
| 2d | vgg19, vgg16_bn, vgg19_bn, mobilenet_v3_large |
| 2e | radimagenet_resnet50, radimagenet_densenet121 (medical weights) |

### Medical pretrained backbones

Group 2e starts from RadImageNet weights (pretrained on CT, MRI and ultrasound) instead of ImageNet.
The weight files are not in this repo, so you have to download them yourself: get the PyTorch `ResNet50` and
`DenseNet121` files from the RadImageNet project, save them as `ResNet50.pt` and `DenseNet121.pt`, and set
`BIRADS_MEDICAL_WEIGHTS_DIR` to that folder. If a file doesn't match the architecture the code stops with an error
instead of training from random weights. I did not include chest X-ray models (for example TorchXRayVision),
because chest X-rays are very different from breast ultrasound and those models expect a different input scaling.
Note that these two RadImageNet backbones are set up in the code, but I did not run them for the results above.

### Long runs and Kaggle's 12 hour limit

Training saves its progress as it goes, so if a session is cut off I don't have to start again:

* every finished stage keeps its checkpoint and history;
* every 5 epochs the stage in progress also writes a small resume file (`<stage>_last.pt`: model, optimizer,
  scheduler, history), so at most 5 epochs are lost if the session is killed;
* `--max-hours 10.5` makes the run stop by itself, after saving, shortly before the limit. The notebook then
  ends normally and Kaggle keeps the output.

To carry on: start a new session with the finished notebook's output as an input, copy it into the work folder
(`CONTINUE_FROM` in the notebooks) and run the same command again with `--from-step 4 --resume`.
`--resume` is what makes finished stages be skipped and the interrupted one continue.

### Reusing results from the original notebooks

* Copy your old `manifests/` (`train.csv`, `val.csv`, `test.csv`, `features_*.csv`) and
  `checkpoints/best_unet.pth` into `outputs/` to keep the identical split and skip steps 1-3.
* The model classes keep the original layer names, so old classifier checkpoints load directly:

```bash
python scripts/05_evaluate_cascade.py --backbone vgg16 --input-mode mask_only \
    --ckpt-stage1 outputs/checkpoints/vgg_cascade_stage1.pth \
    --ckpt-stage2a outputs/checkpoints/vgg_cascade_stage2a.pth \
    --ckpt-stage2b outputs/checkpoints/vgg_cascade_stage2b.pth \
    --out-dir outputs/runs/vgg16_mask_only_legacy
python scripts/06_compare_input_modes.py --backbone vgg16 \
    --mask-only-extra outputs/runs/vgg16_mask_only_legacy
```

## Repository layout

```
birads/
  config.py            all constants, hyper-parameters, paths
  data/                manifest, patient-level split, CLAHE/crop/mask helpers, transforms, datasets, mask cache
  features/            morphology features from the lesion mask
  models/              U-Net, cascade classifier (22 backbones), losses
  training/            train_unet.py, train_cascade.py
  evaluation/          metrics, cascade inference, statistical comparison
scripts/               01..07 command-line steps, plus run_all.py that runs them in order
tests/                 unit tests (pytest); torch tests skip automatically without torch
notebooks/
  run_1_vgg16.ipynb            Kaggle: VGG16 only
  run_2a ... run_2e            Kaggle: the other backbones, 5 per notebook
  run_3_merge_results.ipynb    Kaggle: one table from all notebooks
  archive/             my early exploratory notebooks (messy, kept for the record, outputs stripped)
```

## Method details

* **Split:** by patient, stratified by BI-RADS; BUS-BRA left/right images stay together.
* **Preprocessing:** CLAHE; BUS-BRA images cropped to the lesion bounding box + 25% margin
  (BrEaST has no boxes and is used whole; `--no-bbox-crop` disables cropping). The boxes come from the
  BUS-BRA annotation file, not from a detector.
* **Augmentation:** horizontal flip, ±15° rotation, elastic/grid distortion, brightness/contrast, noise.
  Never a vertical flip (skin line stays on top). BI-RADS 5 gets a heavier pipeline.
* **Features:** width/height ratio, circularity, solidity, margin roughness, compactness,
  echo mean/std, lesion area ratio, computed from the *predicted* mask and z-scored with training statistics only.
* **Training:** backbone frozen for 15 epochs; lr 1e-5 (backbone) / 1e-3 (head); Adam, cosine schedule,
  60 epochs, gradient clipping, class-balanced sampling for stages 1 and 2b; checkpoint = best validation accuracy.
* **Mask cache:** the U-Net mask is deterministic, so it is computed once per image and cached instead of
  being re-run every epoch (large speed-up, same inputs).

## Limitations

These are the things I would want a reader to know before trusting the numbers:

* Both modes get the same hand-made features, and those come from the U-Net mask. So the comparison isolates the
  *image* input, but not every use of lesion-shape information.
* The BUS-BRA crop uses the bounding boxes that come with the dataset. A real-time system would need a detector or a
  person to draw the box first. This is one of the things I still have to solve.
* The U-Net saw the training images, so the masks and features for training images are probably cleaner than
  those for validation and test images.
* The U-Net is trained on full images but, in `mask_only` mode, it is applied to the cropped images.
* The test set is small and imbalanced (only 33 images are BI-RADS 5), so single-run numbers are noisy.
  I picked the final model after seeing test results, so they are a little optimistic (see above).
* The two datasets were collected with different settings. External testing on new data is the step I am working
  on now, so the results above should be read as internal results only.
* Speed has not been measured yet, so I make no real-time claim.
* This is research code, not a medical device. It must not be used for clinical decisions.

## Privacy

No patient data, hospital images or model weights are stored in this repository, and the notebooks are saved
without outputs. If you run it on your own images, do not commit them or any notebook output that shows them.

## Author

Ibeh Pauline Chioma, final year project.

## Licence

MIT, see [`LICENSE`](LICENSE). The datasets have their own licences.

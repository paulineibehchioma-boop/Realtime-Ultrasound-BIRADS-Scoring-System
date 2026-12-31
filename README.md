# Development of a Real-Time Ultrasound Breast Imaging Reporting and Data Scoring System (BI-RADS) Using a Deep Learning Algorithm

This is our final year project in Radiography and Radiological Science, Nnamdi Azikiwe University. **It is still in progress.** The aim is a system that scores breast ultrasound lesions as **BI-RADS 2, 3, 4 or 5** in real time. What is in this repository so far is the scoring model: a U-Net (a network that outlines the lesion) finds the lesion, eight shape and texture features are computed from the mask it draws, and a three-stage cascade classifier (a CNN image embedding joined with those features) gives the BI-RADS score.

This repository holds the code, the Kaggle notebooks we used to run it, the aggregate result tables and a description of what we found so far. It does **not** contain any ultrasound images, patient data or model weights (see [Data and licences](#data-and-licences)).

> **Short version of where we are.** The lesion-finding step (U-Net) and the scoring model are done: we trained 20 backbones (the image-reading part of the classifier). On our internal test split of 323 images, the best of the five models we repeated with three seeds, EfficientNet-B0 with lesion-only input, reached test accuracy 0.627 and quadratic weighted kappa 0.716. Keeping only the lesion pixels (hiding the background) beat the whole image in 19 of 20 backbones on kappa, but the effect is small. External testing on new data is **under way**, and the real-time version is **not started yet**. We make no real-time claim, and this is **not a medical device**.

---

## Contents

1. [What we did and why](#what-we-did-and-why)
2. [Where the project is now](#where-the-project-is-now)
3. [Repository layout](#repository-layout)
4. [Data and licences](#data-and-licences)
5. [The pipeline, step by step](#the-pipeline-step-by-step)
6. [How to run it](#how-to-run-it)
7. [Results](#results)
8. [Limitations](#limitations)
9. [Reproducibility](#reproducibility)
10. [Citing, licence and contact](#citing-licence-and-contact)
11. [References](#references)

---

## What we did and why

Breast ultrasound lesions are reported with a BI-RADS category. We wanted a model that gives that category automatically, and eventually in real time. Our questions so far were:

1. Can a U-Net find the lesion well enough for its mask to be used to compute shape and texture features and to remove the background?
2. How well can a three-stage cascade (first benign versus malignant, then BI-RADS 2 versus 3 for benign and BI-RADS 4 versus 5 for malignant) score BI-RADS 2, 3, 4 and 5 on a patient-level test split?
3. Does it help to show the classifier only the lesion (the background is removed with the U-Net mask) instead of the whole cropped image?
4. Which of 20 ImageNet-pretrained backbones works best, and are the results stable across random seeds?

Metrics are 4-class accuracy and quadratic weighted kappa, which counts a BI-RADS 2 scored as 5 as a bigger mistake than a 4 scored as 5.

### Pipeline overview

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

---

## Where the project is now

| Part | Status |
|---|---|
| Lesion segmentation (U-Net) | done |
| Feature extraction and cascade classifier, 20 backbones trained | done |
| External testing on data the model has not seen | **under way** |
| Real-time version (speed measurement, live input, no hand-drawn boxes) | **not started yet**, planned after external testing |

Nothing here claims the system is real-time yet. The numbers below come from an internal test split of two public datasets.

---

## Repository layout

```
.
├── README.md
├── requirements.txt                 package list (minimum versions)
├── pyproject.toml                   lets you run "pip install -e ."
├── LICENSE
├── .gitignore                       keeps data, weights and outputs out of Git
├── birads/                          the library
│   ├── config.py                    all constants, hyper-parameters, paths
│   ├── backbones.py                 backbone groups and RadImageNet weight lookup
│   ├── pipeline.py, cli.py, deadline.py, utils.py
│   ├── data/                        manifest, patient-level split, CLAHE/crop/mask helpers, transforms, datasets, mask cache
│   ├── features/                    morphology features from the lesion mask
│   ├── models/                      U-Net, cascade classifier (22 backbones), losses
│   ├── training/                    train_unet.py, train_cascade.py
│   └── evaluation/                  metrics, cascade inference, statistical comparison
├── scripts/                         steps 01 to 07, plus run_all.py that runs them in order
├── tests/                           unit tests (pytest); torch tests skip automatically without torch
├── notebooks/
│   ├── run_1_vgg16.ipynb            Kaggle: VGG16 only
│   ├── run_2a ... run_2e            Kaggle: the other backbones, 5 per notebook
│   ├── run_3_merge_results.ipynb    Kaggle: one table from all notebooks
│   └── archive/                     our early exploratory notebooks (messy, kept for the record, outputs stripped)
├── results/
│   ├── all_backbones_summary.csv    all 20 backbones, lesion-only versus whole image
│   └── three_seed_models.csv        the five models repeated with three seeds (mean and SD)
└── docs/
    └── results_summary.md           results write-up with the full 20-backbone table
```

---

## Data and licences

We used two public breast ultrasound datasets. **No images or patient data are included in this repository.**

| Dataset | What we used it for | Where it is from |
|---|---|---|
| **BUS-BRA** (Gómez-Flores et al., *Medical Physics*, 2024) | Images, lesion masks, BI-RADS labels (`bus_data.csv`) and lesion bounding boxes | Download it yourself |
| **BrEaST-Lesions_USG** (Pawłowska et al., *Scientific Data*, 2024) | Images, lesion masks and the clinical spreadsheet with BI-RADS labels | Hosted on The Cancer Imaging Archive; download it yourself |

- If you use them, please cite the original papers (see [References](#references)). **Check each dataset's current terms** on its own page before you reuse anything; they have their own licences and we are not lawyers.
- No patient data, hospital images or model weights are stored here, and the notebooks are saved without outputs. If you run the code on your own images, do not commit them or any notebook output that shows them. The `.gitignore` already excludes `data/`, `outputs/` and weight files.
- The two RadImageNet backbones (CT, MRI and ultrasound pretraining) need weight files that you download yourself from the RadImageNet project; they are not in this repository. Check the project's current terms too.

---

## The pipeline, step by step

Each step is a script in `scripts/`, and `scripts/run_all.py` runs them in order. The code they use is in the `birads/` package.

| Step | Script | Main modules | What it does |
|---|---|---|---|
| 1 | `01_build_manifest.py` | `birads/data/manifest.py`, `birads/data/split.py` | Builds the image list of both datasets and the patient-level train/val/test split |
| 2 | `02_train_unet.py` | `birads/models/unet.py`, `birads/training/train_unet.py` | Trains the U-Net (lesion mask) and prints its Dice and IoU on the test split |
| 3 | `03_extract_features.py` | `birads/features/morphology.py`, `birads/data/mask_cache.py` | Runs the U-Net on every image, computes the 8 features from the predicted masks, fills the mask cache |
| 4 | `04_train_cascade.py` | `birads/models/cascade.py`, `birads/training/train_cascade.py` | Trains the 3-stage cascade, in `mask_only` and `full` input modes |
| 5 | `05_evaluate_cascade.py` | `birads/evaluation/cascade_eval.py`, `birads/evaluation/metrics.py` | Evaluates trained cascades on the test split |
| 6 | `06_compare_input_modes.py` | `birads/evaluation/compare.py` | Compares `mask_only` with `full` for one backbone, with statistics (McNemar test, bootstrap intervals) |
| 7 | `07_summary_all_backbones.py` | `birads/backbones.py` | One table for all backbones, with mean and SD over seeds |

### Method details

* **Split:** by patient, stratified by BI-RADS; BUS-BRA left/right images stay together.
* **Preprocessing:** CLAHE (a local contrast boost); BUS-BRA images cropped to the lesion bounding box + 25% margin (BrEaST has no boxes and is used whole; `--no-bbox-crop` disables cropping). The boxes come from the BUS-BRA annotation file, not from a detector.
* **Augmentation:** horizontal flip, ±15° rotation, elastic/grid distortion, brightness/contrast, noise. Never a vertical flip (the skin line stays on top). BI-RADS 5 gets a heavier pipeline.
* **Features:** width/height ratio, circularity, solidity, margin roughness, compactness, echo mean/std, lesion area ratio, computed from the *predicted* mask and z-scored with training statistics only.
* **Input modes:** `mask_only` (lesion pixels only, our main setting) or `full` (the whole cropped image). Everything else is identical between the two.
* **Training:** backbone frozen for 15 epochs; lr 1e-5 (backbone) / 1e-3 (head); Adam, cosine schedule, 60 epochs, gradient clipping, class-balanced sampling for stages 1 and 2b; checkpoint = best validation accuracy.
* **Mask cache:** the U-Net mask is deterministic, so it is computed once per image and cached instead of being re-run every epoch (large speed-up, same inputs).

---

## How to run it

The datasets are **not** included. Download them yourself and point the code at them with these variables:

| Variable | Meaning |
|---|---|
| `BIRADS_BREAST_DIR` | BrEaST folder with images + masks (png) |
| `BIRADS_BREAST_XLSX` | BrEaST clinical-data spreadsheet |
| `BIRADS_BUSBRA_ROOT` | BUS-BRA folder containing `Images/`, `Masks/`, `bus_data.csv` |
| `BIRADS_WORK_DIR` | output folder (default `./outputs`) |
| `BIRADS_MEDICAL_WEIGHTS_DIR` | only for the RadImageNet backbones (see below) |

### Option 1: the Kaggle notebooks (what we used)

We made ready-to-run Kaggle notebooks. Turn the GPU on, fix the dataset paths in the first cell and run all.

* `notebooks/run_1_vgg16.ipynb`: VGG16 only, 3 seeds. Run it first.
* `notebooks/run_2a` to `run_2e`: every other backbone, 5 at a time so each one fits in a Kaggle GPU session (1 seed to screen, then re-run the best ones with 3 seeds). They can reuse notebook 1's U-Net and split so all models are compared on the same data.
* `notebooks/run_3_merge_results.ipynb`: puts the results of all the notebooks in one table.

| Notebook | Backbones |
|---|---|
| 1 | vgg16 |
| 2a | efficientnet_b0, efficientnet_b1, efficientnet_b2, efficientnet_b3, efficientnet_b4 |
| 2b | resnet18, resnet34, resnet50, resnet101, resnext50_32x4d |
| 2c | densenet121, densenet201, convnext_tiny, efficientnet_v2_s, regnet_y_800mf |
| 2d | vgg19, vgg16_bn, vgg19_bn, mobilenet_v3_large |
| 2e | radimagenet_resnet50, radimagenet_densenet121 (medical weights) |

### Option 2: run it locally

```bash
pip install -r requirements.txt
pip install -e .            # optional; scripts also work from the repo root

python scripts/run_all.py --backbones vgg16 --seeds 42 43 44        # the VGG16 experiment
python scripts/run_all.py --backbones all_except_vgg16 --seeds 42    # screen all other backbones
```

`--input-mode` chooses what the CNN sees (`mask_only` or `full`); the scripts run both by default. `run_all.py` trains from scratch: the U-Net first, then both input modes for each backbone you chose. It evaluates on the test split and writes one comparison per backbone plus `outputs/results/summary_all_backbones.md`. You can pass `core`, `extra`, `all`, `all_except_vgg16`, or a list of names.

Run the tests with `python -m pytest -q`. Tests that need torch skip automatically if torch is not installed.

### Medical pretrained backbones

Group 2e starts from RadImageNet weights instead of ImageNet. Get the PyTorch `ResNet50` and `DenseNet121` files from the RadImageNet project, save them as `ResNet50.pt` and `DenseNet121.pt`, and set `BIRADS_MEDICAL_WEIGHTS_DIR` to that folder. If a file does not match the architecture the code stops with an error instead of training from random weights. We did not include chest X-ray models (for example TorchXRayVision), because chest X-rays are very different from breast ultrasound and those models expect a different input scaling. These two backbones are set up in the code, but **we did not run them** for the results below.

### Long runs and Kaggle's 12 hour limit

Training saves its progress as it goes, so if a session is cut off we do not have to start again:

* every finished stage keeps its checkpoint and history;
* every 5 epochs the stage in progress also writes a small resume file (`<stage>_last.pt`: model, optimizer, scheduler, history), so at most 5 epochs are lost if the session is killed;
* `--max-hours 10.5` makes the run stop by itself, after saving, shortly before the limit. The notebook then ends normally and Kaggle keeps the output.

To carry on, start a new session with the finished notebook's output as an input, copy it into the work folder (`CONTINUE_FROM` in the notebooks) and run the same command again with `--from-step 4 --resume`. `--resume` is what makes finished stages be skipped and the interrupted one continue.

### Reusing results from the original notebooks

Copy your old `manifests/` (`train.csv`, `val.csv`, `test.csv`, `features_*.csv`) and `checkpoints/best_unet.pth` into `outputs/` to keep the identical split and skip steps 1 to 3. The model classes keep the original layer names, so old classifier checkpoints load directly:

```bash
python scripts/05_evaluate_cascade.py --backbone vgg16 --input-mode mask_only \
    --ckpt-stage1 outputs/checkpoints/vgg_cascade_stage1.pth \
    --ckpt-stage2a outputs/checkpoints/vgg_cascade_stage2a.pth \
    --ckpt-stage2b outputs/checkpoints/vgg_cascade_stage2b.pth \
    --out-dir outputs/runs/vgg16_mask_only_legacy
python scripts/06_compare_input_modes.py --backbone vgg16 \
    --mask-only-extra outputs/runs/vgg16_mask_only_legacy   # optional side-by-side with whole-image input
```

---

## Results

These are **internal results** from one test split of 323 images, split by patient (no patient appears in two splits). The test set is small and imbalanced (only 33 images are BI-RADS 5). All numbers come from `results/three_seed_models.csv`, `results/all_backbones_summary.csv` and `docs/results_summary.md`.

### 1. The five models repeated with three seeds

We trained 20 ImageNet-pretrained backbones with one seed. Five were then repeated with three seeds (mean ± SD over seeds 42, 43, 44; Val = mean best validation accuracy of the three stages). These use the lesion-only input.

| Model | Test accuracy | Test kappa | Val |
|---|---|---|---|
| EfficientNet-B0 | 0.627 ± 0.005 | 0.716 ± 0.020 | 0.795 |
| ConvNeXt-Tiny | 0.613 ± 0.016 | 0.689 ± 0.017 | 0.824 |
| DenseNet201 | 0.610 ± 0.003 | 0.675 ± 0.022 | 0.803 |
| VGG16 | 0.606 ± 0.008 | 0.664 ± 0.024 | 0.808 |
| MobileNetV3-Large | 0.605 ± 0.020 | 0.706 ± 0.022 | 0.797 |

EfficientNet-B0 has the highest test accuracy and kappa, but it was picked by looking at test performance, so its numbers may be a little optimistic. ConvNeXt-Tiny has the highest validation accuracy (0.824). All five models are close on validation (0.795 to 0.824). The backbones were trained in separate notebooks, each with its own U-Net, so comparing one backbone with another is only approximate.

### 2. Lesion-only input versus whole image

For the same five models, with the whole cropped image instead of the lesion only (mean ± SD over three seeds):

| Model | Lesion-only accuracy | Whole-image accuracy | Lesion-only kappa | Whole-image kappa |
|---|---|---|---|---|
| EfficientNet-B0 | 0.627 ± 0.005 | 0.594 ± 0.015 | 0.716 ± 0.020 | 0.652 ± 0.009 |
| ConvNeXt-Tiny | 0.613 ± 0.016 | 0.582 ± 0.022 | 0.689 ± 0.017 | 0.636 ± 0.035 |
| DenseNet201 | 0.610 ± 0.003 | 0.583 ± 0.002 | 0.675 ± 0.022 | 0.613 ± 0.010 |
| VGG16 | 0.606 ± 0.008 | 0.568 ± 0.013 | 0.664 ± 0.024 | 0.606 ± 0.023 |
| MobileNetV3-Large | 0.605 ± 0.020 | 0.559 ± 0.008 | 0.706 ± 0.022 | 0.608 ± 0.008 |

Across all 20 backbones:

* Kappa: lesion-only is higher in 19 of 20 backbones (mean gain +0.047).
* Accuracy: lesion-only is ahead in 15, tied in 1, behind in 4 (mean gain +2.1 points).
* All five three-seed models favour lesion-only on both metrics (mean gain +3.5 points accuracy, +0.067 kappa).
* Individual differences are mostly not statistically significant (McNemar p > 0.05 in most seeds). The effect is small and consistent, clearer in kappa than in accuracy.

The results for all 20 backbones, with single-seed rows marked, are in [`docs/results_summary.md`](docs/results_summary.md) and [`results/all_backbones_summary.csv`](results/all_backbones_summary.csv). The two RadImageNet backbones were not run.

### 3. Benign versus malignant

Benign versus malignant (stage 1) works well, with AUC about 0.89 to 0.90. The weak classes are BI-RADS 3 and BI-RADS 5 (`docs/results_summary.md`).

### What we conclude so far

* Keeping only the lesion pixels gives a small but consistent gain over the whole image.
* EfficientNet-B0 is the best of the five three-seed models on the test split, but all five are close on validation, and its numbers may be a little optimistic.
* These are internal results only. External testing on new data is the step we are working on now.

---

## Limitations

These are the things we would want a reader to know before trusting the numbers:

* The BUS-BRA crop uses the bounding boxes that come with the dataset. A real-time system would need a detector or a person to draw the box first. This is one of the things we still have to solve.
* The U-Net saw the training images, so the masks and features for training images are probably cleaner than those for validation and test images.
* The U-Net is trained on full images but is applied to cropped images when it makes the lesion-only input.
* The test set is small and imbalanced (only 33 images are BI-RADS 5), so single-run numbers are noisy. We picked the best model after seeing test results, so its numbers are a little optimistic. One test set was used for all comparisons; seeds do not remove test-set luck.
* The two datasets were collected with different settings. External testing on new data is the step we are working on now, so the results above should be read as internal results only.
* The backbones were trained in separate notebooks, each with its own U-Net, so comparisons between backbones are approximate. Lesion-only versus whole image within one backbone is a fair comparison.
* The RadImageNet (medical-pretrained) backbones were not run.
* Speed has not been measured yet, so we make no real-time claim.
* **This is research code, not a medical device. It must not be used for clinical decisions.**

---

## Reproducibility

* Default random seed 42 (`birads/config.py`); the three-seed runs use seeds 42, 43 and 44.
* The split is by patient, with 15% validation and 15% test (`val_size` and `test_size` in `birads/config.py`); image size 256.
* Package requirements are in `requirements.txt` as minimum versions only (for example `torch>=2.0`). We have not recorded the exact versions or the GPU used for the reported runs in this repository [check].
* Every finished training stage keeps its checkpoint, so interrupted runs continue instead of restarting (see [Long runs](#long-runs-and-kaggles-12-hour-limit)).
* Unit tests are in `tests/`; notebook 1 runs them first. When we checked this folder without torch installed, 26 tests passed and 1 was skipped, and all Python files compiled.

---

## Citing, licence and contact

If you use this work, please cite it as:

> Ibeh Pauline Chioma, Ezenwaka Chekwube Emmanuel and Elenna Nelson Chinaemezu. [2026]. *Development of a Real-Time Ultrasound Breast Imaging Reporting and Data Scoring System (BI-RADS) Using a Deep Learning Algorithm*. [[GitHub repository URL / DOI](https://github.com/paulineibehchioma-boop/Realtime-Ultrasound-BIRADS-Scoring-System)]. Work in progress.

The code is released under the licence in [`LICENSE`](LICENSE) (MIT). That licence covers our code only. The datasets and any pretrained weights keep their own licences.

**Authors:** final year project, Department of Radiography and Radiological Science, Nnamdi Azikiwe University (College of Health Sciences, Okofia, Nnewi, Anambra State).

* Ibeh Pauline Chioma
* Ezenwaka Chekwube Emmanuel
* Elenna Nelson Chinaemezu

Supervisor: Dr. N. U. Eja-Egwu

**Contact:** [IBEH PAULINE CHIOMA, https://github.com/paulineibehchioma-boop , paulineibehchioma@gmail.com]

---

## References

- Gómez-Flores, W. et al. (2024). BUS-BRA dataset. *Medical Physics*. [full citation: check]
- Pawłowska, A. et al. (2024). BrEaST-Lesions_USG dataset. *Scientific Data*. Hosted on The Cancer Imaging Archive. [full citation: check]

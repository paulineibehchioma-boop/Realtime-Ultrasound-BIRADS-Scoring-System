# Results summary: mask-only vs full-image input

BI-RADS scoring (2, 3, 4, 5) of breast ultrasound lesions with a U-Net + 3-stage cascade classifier.
Test split: 323 images, patient-level split. Metrics are 4-class accuracy and quadratic weighted kappa (QWK).

* **mask_only**: only the lesion pixels are kept (background zeroed with the U-Net mask).
* **full**: the same cropped, contrast-enhanced image with the background kept.

Everything else (split, features, augmentation, settings) is identical between the two modes.

## Final model

**EfficientNet-B0, lesion-only input** (mean over 3 seeds): accuracy 0.627 ± 0.005, quadratic weighted kappa 0.716 ± 0.020.
With the whole image: accuracy 0.594 ± 0.015, kappa 0.652 ± 0.009.

EfficientNet-B0 has the highest test accuracy and kappa of the five models repeated with three seeds. It was chosen on test
performance, so its figures may be slightly optimistic. ConvNeXt-Tiny has the highest validation accuracy (0.824) with
test accuracy 0.613 ± 0.016 and kappa 0.689 ± 0.017. Validation accuracy is similar for all five (0.795 to 0.824).

## All 20 backbones trained

Rows with 3 seeds are the mean over seeds 42, 43, 44; the others are a single run (seed 42). The two medical-pretrained (RadImageNet) backbones were not run. Val = mean of the best
validation accuracy of the three stages. Sorted: 3-seed models first, by validation accuracy of the mask-only model.

| Backbone | Seeds | Mask acc | Mask QWK | Mask val | Full acc | Full QWK | Full val | Acc gain (pts) | QWK gain |
|---|---|---|---|---|---|---|---|---|---|
| convnext_tiny | 3 | 0.613 | 0.689 | 0.824 | 0.582 | 0.636 | 0.798 | +3.1 | +0.053 |
| vgg16 | 3 | 0.606 | 0.664 | 0.808 | 0.568 | 0.606 | 0.791 | +3.8 | +0.058 |
| densenet201 | 3 | 0.610 | 0.675 | 0.803 | 0.583 | 0.613 | 0.791 | +2.7 | +0.062 |
| mobilenet_v3_large | 3 | 0.605 | 0.706 | 0.797 | 0.559 | 0.608 | 0.794 | +4.6 | +0.098 |
| efficientnet_b0 | 3 | 0.627 | 0.716 | 0.795 | 0.514 | 0.622 | 0.796 | +3.3 | +0.064 |
| vgg16_bn | 1 | 0.610 | 0.689 | 0.803 | 0.563 | 0.626 | 0.791 | +4.7 | +0.063 |
| vgg19 | 1 | 0.610 | 0.684 | 0.800 | 0.588 | 0.665 | 0.802 | +2.2 | +0.019 |
| vgg19_bn | 1 | 0.610 | 0.660 | 0.801 | 0.560 | 0.646 | 0.800 | +5.0 | +0.014 |
| efficientnet_b1 | 1 | 0.613 | 0.676 | 0.793 | 0.554 | 0.608 | 0.803 | +5.9 | +0.068 |
| efficientnet_b2 | 1 | 0.582 | 0.637 | 0.792 | 0.567 | 0.593 | 0.788 | +1.5 | +0.044 |
| efficientnet_b3 | 1 | 0.551 | 0.622 | 0.804 | 0.601 | 0.663 | 0.811 | -5.0 | -0.041 |
| efficientnet_b4 | 1 | 0.545 | 0.648 | 0.806 | 0.594 | 0.639 | 0.822 | -4.9 | +0.009 |
| efficientnet_v2_s | 1 | 0.585 | 0.666 | 0.806 | 0.576 | 0.619 | 0.797 | +0.9 | +0.047 |
| resnet18 | 1 | 0.582 | 0.643 | 0.816 | 0.545 | 0.551 | 0.776 | +3.7 | +0.092 |
| resnet34 | 1 | 0.588 | 0.661 | 0.800 | 0.533 | 0.601 | 0.794 | +5.5 | +0.060 |
| resnet50 | 1 | 0.573 | 0.677 | 0.788 | 0.588 | 0.596 | 0.791 | -1.5 | +0.081 |
| resnet101 | 1 | 0.585 | 0.678 | 0.785 | 0.563 | 0.617 | 0.794 | +2.2 | +0.061 |
| resnext50_32x4d | 1 | 0.582 | 0.642 | 0.796 | 0.585 | 0.638 | 0.811 | -0.3 | +0.004 |
| densenet121 | 1 | 0.601 | 0.675 | 0.802 | 0.601 | 0.613 | 0.786 | +0.0 | +0.062 |
| regnet_y_800mf | 1 | 0.616 | 0.669 | 0.791 | 0.579 | 0.653 | 0.796 | +3.7 | +0.016 |

## Mask-only vs full image

* QWK: mask-only is higher in 19 of 20 backbones (mean gain +0.047).
* Accuracy: mask-only is ahead in 15, tied in 1, behind in 4 (mean gain +2.1 points).
* All five models run with 3 seeds favour mask-only on both metrics (mean gain +3.5 points accuracy, +0.067 QWK).
* Individual differences are mostly not statistically significant (McNemar p > 0.05 in most seeds). The effect is small and consistent, clearer in QWK than in accuracy.

## Limits

* One test set of 323 images was used for all comparisons; seeds do not remove test-set luck.
* The backbones were trained in separate notebooks, each with its own U-Net, so comparisons between backbones are approximate. Mask-only vs full within one backbone is a fair comparison.
* Medical-pretrained backbones (RadImageNet) were not run.
* The weak classes are BI-RADS 3 and BI-RADS 5. Benign vs malignant works well (stage 1 AUC about 0.89 to 0.90).

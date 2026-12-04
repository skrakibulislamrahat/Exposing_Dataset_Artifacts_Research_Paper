# Auditing Shortcut Learning from Dataset Artifacts in Diabetic Retinopathy Classification

Review copy for SK Rakib Ul Islam Rahat · CS 7830 Machine Learning · Fall 2026

[Project code](https://github.com/skrakibulislamrahat/Exposing_Dataset_Artifacts)

Abstract—A fundus photograph includes both the retina and the frame around it. This project asks whether reducing a classifier’s response to the frame improves detection of diabetic retinopathy on a second dataset. Two pretrained networks were fine-tuned with original or border-cropped APTOS images, then tested on the same processed Messidor-2 images. Across three seeds, cropping nearly halved EfficientNet-B0’s response to background changes, while its mean external ROC-AUC fell from 0.6118 to 0.5722. ResNet-18 showed little average change. The clearest reduction in background sensitivity therefore occurred in the model whose external ranking deteriorated.

Keywords—diabetic retinopathy, shortcut learning, fundus photography, transfer learning, external validation

## I. Introduction

Imagine two copies of a retinal photograph with identical retinal pixels. A large change in disease probability after editing the surrounding frame suggests that the classifier is using information outside the estimated retina. This is a measurable behavior. Whether correcting it helps the classifier recognize disease elsewhere is a separate question that requires an external test.

The study compares two training conditions while keeping the labels, split and model selection procedure fixed. It then asks three questions. Can the background alone predict the APTOS label? Does cropping reduce sensitivity to background changes on the same images? Does that reduction improve ranking on Messidor-2?

## II. Related Work

Gulshan et al. evaluated deep learning for referable diabetic retinopathy using fundus photographs [1]. This project uses a broader endpoint: any recorded DR grade above zero. Geirhos et al. described how a model can learn a predictive cue that fails outside its training distribution [2]. A relevant example in medical imaging is the variation in pneumonia-model performance across hospitals reported by Zech et al. [3]. Here, the image frame provides a cue that can be altered while holding the estimated retinal field fixed.

## III. Methodology

### A. Original and cropped training inputs

RAW kept the original image framing. CLEAN converted the image to 8-bit grayscale to find pixels brighter than 15, cropped the original RGB image to their bounding rectangle, then resized it. If no pixel qualified, the image was retained. Both pipelines produced 224 × 224 images with ImageNet normalization. Cropping also changes the apparent size of the retina after resizing.

### B. Transfer learning and model selection

ResNet-18 and EfficientNet-B0 started from ImageNet weights and were fine-tuned to output one DR logit. Each architecture was trained on RAW and CLEAN inputs with seeds 13, 42 and 77 (12 runs). Training used AdamW, learning rate and weight decay 0.0001, batch size 32, and binary cross-entropy with positive-class weighting from the training split. Augmentation included independent horizontal and vertical flips (each probability 0.5) and rotations up to 10°. Training ran for up to 12 epochs on a Tesla T4 with patience 3. The checkpoint with the highest APTOS validation ROC-AUC was retained.

## IV. Experimental Setup

### A. Labels and dataset roles

APTOS 2019 supplies a severity grade from 0 to 4 [4]. Grade 0 was negative and grades 1–4 positive. A stratified split with seed 2026 fixed training, validation and test membership before the model comparisons. Messidor-2 is a separate collection of fundus photographs [5]. The project joined image identifiers to the adjudicated five-point grading file described by Krause et al. [6]. All 1,748 rows and four columns matched the saved grade source. Of 1,748 entries, four were marked ungradable and lacked a DR grade. Applying the same binary mapping left 1,744 external images.

TABLE I. Images included after label mapping

| Dataset / split | No DR | DR | Total |
| --- | --- | --- | --- |
| APTOS train | 1,263 | 1,300 | 2,563 |
| APTOS validation | 271 | 278 | 549 |
| APTOS test | 271 | 279 | 550 |
| Messidor-2 test | 1,017 | 727 | 1,744 |

Both collections depict the retina, but their appearance and class balance differ. Mean saturation was 0.6803 for APTOS and 0.1165 for the processed Messidor images. No Messidor images entered training, early stopping, calibration or threshold selection. This design tests transfer to an unseen image collection.

### B. Measuring background dependence

All models received the same raw APTOS test images for the background comparison. At 224 × 224, grayscale thresholding, a 5 × 5 morphological closing and the largest filled contour estimated the retinal field. The study replaced the background with gray, added background noise, or altered a peripheral ring. Pixel checks confirmed unchanged values inside the estimated mask. At the strongest intervention level, sensitivity was the mean absolute change in predicted DR probability, averaged over images and the three interventions.

ROC-AUC measures how often a positive image ranks above a negative one, counting ties as half. For uncertainty in external CLEAN-minus-RAW AUC, each bootstrap draw resampled images within class, using the same images for each model, then resampled the three matched seed pairs. The intervals below use 10,000 draws. Average precision and Brier score were independently recomputed from saved predictions as checks on ranking and probability error.

## V. Results

TABLE II. Mean results across three training seeds

| Model / training | APTOS AUC | Messidor AUC | Sensitivity¹ |
| --- | --- | --- | --- |
| ResNet-18 RAW | 0.9969 | 0.6347 | 0.0227 |
| ResNet-18 CLEAN | 0.9976 | 0.6305 | 0.0204 |
| EffNet-B0 RAW | 0.9983 | 0.6118 | 0.1477 |
| EffNet-B0 CLEAN | 0.9984 | 0.5722 | 0.0748 |

¹ Mean absolute change in predicted probability under the strongest background edits on common raw APTOS inputs. APTOS AUC uses each model’s native test framing. All models received identical processed external images.

EfficientNet-B0’s mean response fell by 49.4%. Its external AUC also fell in every seed, with a mean change of -0.0396 (95% interval -0.0667 to -0.0083). ResNet-18 was less sensitive to begin with. Two of its three external AUCs rose, but one fell enough to give a mean change of -0.0042 (-0.0406 to 0.0254).

**External ROC-AUC for each matched training seed**

| Architecture | Seed | RAW | CLEAN |
| --- | ---: | ---: | ---: |
| ResNet-18 | 13 | 0.6399 | 0.6451 |
| ResNet-18 | 42 | 0.6642 | 0.6213 |
| ResNet-18 | 77 | 0.6000 | 0.6251 |
| EfficientNet-B0 | 13 | 0.6296 | 0.5864 |
| EfficientNet-B0 | 42 | 0.6272 | 0.5643 |
| EfficientNet-B0 | 77 | 0.5786 | 0.5658 |

### Background-only and duplicate checks

A logistic classifier trained on frozen ResNet-18 features from images with the estimated retina zeroed achieved an APTOS test AUC of 0.9705. Even after excluding 203 test images within perceptual-hash distance four of a development image, the probe reached 0.9685 on the remaining 347. The background retains field shape and can include dark tissue missed by the mask. The probe establishes that predictive information is available there; it cannot quantify how much each full-image classifier used.

## VI. Discussion

The second dataset changes the interpretation of the experiment. APTOS alone makes all four conditions look almost equivalent. On Messidor-2, EfficientNet-B0 trained with cropping ranked disease cases less reliably. Framing was only one difference between datasets. Color processing, field size, patient mix and grading practices could also matter. A classifier using low-level image features separated the two sources with out-of-fold AUC 1.000, but that cannot identify which difference caused the external performance loss.

The external test used an already processed Messidor archive. Its original enhancement pipeline could not be reconstructed. APTOS also had 69 exact cross-split duplicate pairs, and 30 test images exactly matched a development image. Patient identifiers were unavailable for a patient-level APTOS split. External intervals are conditional on images and three seeds because a verified paired-eye mapping was unavailable. Grad-CAM results also varied by seed, so lesion localization remains unverified.

## VII. Conclusion

Cropping reduced EfficientNet-B0’s measured dependence on the frame without improving transfer. A stronger follow-up would compare raw and processed versions of the same external photographs while holding each patient, label and model fixed. That would isolate a preprocessing effect that these two collections cannot resolve.

## Author Contributions

This course report analyzes saved outputs from a collaborative study. Rahat led software, analysis, validation, visualization and drafting. Sadman Haque Sakib contributed to data curation, investigation and review. Murtaza Hussain Shaikh contributed to methodology, supervision, investigation and review. The numerical verification uses saved predictions from the original runs.

## References

[1] V. Gulshan et al., “Development and validation of a deep learning algorithm for detection of diabetic retinopathy in retinal fundus photographs,” JAMA, vol. 316, pp. 2402–2410, 2016. doi:10.1001/jama.2016.17216.

[2] R. Geirhos et al., “Shortcut learning in deep neural networks,” Nature Machine Intelligence, vol. 2, pp. 665–673, 2020. doi:10.1038/s42256-020-00257-z.

[3] J. R. Zech et al., “Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs,” PLOS Medicine, vol. 15, e1002683, 2018. doi:10.1371/journal.pmed.1002683.

[4] APTOS, 2019 Blindness Detection, Kaggle, 2019. kaggle.com/c/aptos2019-blindness-detection.

[5] ADCIS, Messidor-2 dataset. adcis.net/en/third-party/messidor2/.

[6] J. Krause et al., “Grader variability and the importance of reference standards for evaluating machine learning models for diabetic retinopathy,” Ophthalmology, vol. 125, pp. 1264–1272, 2018. doi:10.1016/j.ophtha.2018.01.034.

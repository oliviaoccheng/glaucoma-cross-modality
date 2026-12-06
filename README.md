# Does a glaucoma model trained on one retinal imaging device work on another?

**A paired cross-modality evaluation of SLO to OCT en-face transfer on Harvard-FairDomain**

Olivia Cheng · Menlo School · 2026 · oliviaoc.cheng@gmail.com

## Summary

I trained three deep-learning glaucoma classifiers using only scanning laser ophthalmoscopy (SLO) retinal images: frozen DINOv2, frozen ConvNeXt, and fine-tuned ConvNeXt, all trained on the same 7,000 training patients’ SLO images. I then tested them on 2,000 held-out patients twice: once on each patient’s SLO image, and once on an OCT en-face image of the same eye, an imaging modality the models had never seen. Because the patients are identical in both tests, any change in performance comes from the imaging modality alone.

Every model performed worse on OCT than on SLO, losing 0.09 to 0.23 AUROC, in which none of these drops can be explained by chance. Out of the three trained models, the fine-tuned ConvNeXt model had the best SLO performance but the largest drop on OCT between the three models at 0.23 AUROC. On OCT, the models’ probabilities also became less trustworthy, and the fine-tuned model could no longer tell which of its own predictions were likely to be wrong.

![Held-out test AUROC on SLO vs. paired OCT](figures/auroc_slo_vs_oct.png)

*Figure 1. Held-out test AUROC on SLO (blue) and paired OCT (orange) for each model, with 95% bootstrap confidence intervals. Every model drops on OCT; the fine-tuned model drops the most.*

## Problem

Clinics often use different imaging devices. Some have SLO, some have OCT, and even devices of the same type can come from different manufactures with different settings. Training a model on one device can result in the model learning patterns specific to that device instead of patterns of the disease, resulting in strong performance in testing but then failing on another device. My research looks at whether that happens with glaucoma classifiers.

Usually, this is hard to study. Comparing modalities typically means comparing hospitals; different hospitals have different patients, with different ages, ethnicities, and disease severity. If performance drops, there is no clear way to tell whether the device or the patients caused it. By using the Harvard-FairDomain dataset, the confounding variables are gone: every patient has both an SLO and an OCT image. Therefore, we can keep the patients fixed while only changing the devices, meaning any drop in performance can be attributed to the device.

**Research question:** How well do glaucoma classifiers trained only on SLO images generalize to paired OCT en-face images from the same patients? And when they're used on OCT, what happens to their calibration, their performance across demographic groups, and their ability to flag their own uncertain predictions?

## How I designed the study

Harvard-FairDomain contains 10,000 patients: 8,000 for development and 2,000 for testing. Each patient entry contains a 224 × 224 SLO image, a 2D OCT en-face image, a glaucoma label, and demographics.

Before modeling, I checked every metadata field for target leakage. One field, the visual-field mean deviation (md), stood out. md is a summary score from a visual field test, the test where a patient responds to lights in their side vision, and it measures how much of the patient’s field of vision has been lost. Glaucoma directly causes this loss in the side vision, so a negative md can likely correspond to a positive glaucoma diagnosis, and vice versa. To test whether it would leak the answer, I used md alone as a prediction score and calculated its AUROC on the 8,000 development patients. md alone separates glaucoma from non-glaucoma perfectly (AUROC 1.000). Including md would let a model score almost perfectly without learning anything from the images; hence, I excluded it from every model.

To understand the different modalities at a pixel level, I worked with all 10,000 pairs, finding OCT en-face images were brighter than SLO in every pair, about 2.4x on average, with roughly 35% less contrast. The results gave me a concrete hypothesis for why transfer between modalities might fail; however, I never directly tested it.

I randomly split the 8,000 development patients into three groups, with no patient in more than one (seed 42). The split is stratified by race × glaucoma, so each group has the same mix as the full dataset. Combined with the original 2,000-patient test set, each group has one job:

| Partition | Patients | Use |
|---|---|---|
| train_fit | 7,000 | Updating model weights |
| val_select | 500 | Choosing the best training epoch |
| val_cal | 500 | Fitting probability calibration |
| test_set | 2,000 | One final evaluation on SLO and OCT after every model was frozen |

*The test set is the dataset’s original 2,000-patient test set, separate from the 8,000 development patients.*

I kept two distinct partitions for picking the best epoch and for calibration because reusing the same group of patients for both would make the calibration appear better than it is. Additionally, OCT images were never used before the final test; therefore, OCT is a true transfer test because none of the models were trained on it.

### Three models

With 7,000 training images, training a large vision model from scratch wasn’t realistic, so all three models start from pretrained networks in `timm`:

- **A: DINOv2 ViT-B/14, frozen.** A self-supervised vision transformer used as a fixed feature extractor with a linear classifier trained on top.
- **B0: ConvNeXt-Tiny, frozen.** A supervised CNN used as a fixed feature extractor with a linear classifier.
- **B: ConvNeXt-Tiny, fine-tuned.** The same network as B0; however, every layer is trained. The pretrained layers use a smaller learning rate (1e-5) so their features change slowly while the new classifier uses a larger rate (1e-3) because it starts from scratch.

I included B0 as a control for B. If I had compared fine-tuned ConvNeXt only with frozen DINOv2, there would be too many things that differed (the architecture, the pretraining data and whether the backbone was trained) such that a change cannot be surely attributed to one specific reason. By including B0, it provides a baseline because B and B0 are identical except that B’s backbone was allowed to learn; therefore,any difference between them is likely caused by fine-tuning. Additionally, comparing DINOv2, a very different kind of network, to ConvNeXt makes sure that the OCT drop isn’t specific to just ConvNeXt.

### Picking Checkpoints by AUROC, not loss

AUROC measures how well a model ranks glaucoma patients above healthy ones, at any decision threshold. I used it in two ways: as the main evaluation metric and to choose each model’s best epoch.

The two frozen models trained smoothly: training and validation loss fell together and then levelled off. In contrast, the fine-tuned model’s training loss fell almost to zero while its validation loss rose from 0.55 to 1.54. With all 27.8 million weights trainable and only 7,000 training images, the model overfit, meaning it memorized the training set and became overconfident. (I return to what this meant on OCT in the results.)

<p float="left">
  <img src="results/convnext_b0/convnext_b0_training_loss.png" width="49%" />
  <img src="results/convnext_b/convnext_b_training_loss.png" width="49%" />
</p>

*Figure 2. Training and validation loss for frozen ConvNeXt (B0, left) and fine-tuned ConvNeXt (B, right). B's training loss falls toward zero while its validation loss rises after epoch 3.*

However, its validation AUROC differed from the loss. It peaked at epoch 7 with a 0.801 AUROC, well after the loss minimum at epoch 3 with a 0.791 AUROC. If we just chose to evaluate loss, we would have missed the checkpoint that ranked the patients best.

<p align="center"><img src="results/convnext_b/convnext_b_validation_auc.png" width="60%" /></p>

*Figure 3. Validation AUROC of fine-tuned ConvNeXt (B) by epoch. It peaks at epoch 7 (0.801), the checkpoint I kept.*

### Calibration

My goal is for the model’s probabilities to be trustworthy, meaning they match how often the model is actually right. For example, among patients given a 70% glaucoma probability, about 70% should have glaucoma. To calibrate the probabilities, I used temperature scaling, which divides the model’s raw outputs by one fitted number, T, on the val_cal patients. It changes how confident the model is without changing how it ranks patients, meaning AUROC remains unaffected. The fitted temperatures matched the training curves: fine-tuned ConvNeXt needed T = 3.63 to soften its overconfident predictions, while both frozen models needed about 0.82 to increase their confidence.

## Results

All results are on the 2,000 held-out patients. Confidence intervals come from a paired bootstrap: 2,000 resamples, each a simulated test set drawn from the real one, using the same resampled patients for every model and modality. Because of the pairing, differences such as SLO − OCT have valid intervals of their own.

| Model | SLO AUROC | OCT AUROC | SLO − OCT [95% CI] |
|---|---|---|---|
| DINOv2 (frozen) | 0.766 | 0.674 | 0.092 [0.067, 0.116] |
| ConvNeXt-T (frozen) | 0.761 | 0.658 | 0.103 [0.079, 0.129] |
| ConvNeXt-T (fine-tuned) | 0.796 | 0.566 | 0.230 [0.201, 0.259] |

**1. Every model drops on OCT.** Each drop’s 95% confidence interval stays above zero; thus, none of the drops is likely due to chance. The Harvard team that curated the FairDomain dataset wrote a paper, which had a similar drop size (0.803 to 0.537); however, it used a different protocol, meaning the numbers aren’t directly comparable. I used AUROC as my main metric because yes/no metrics (for example, sensitivity) depend on a cutoff that can fail on a different modality; for example, at the 0.5 cutoff applied to both modalities, the frozen DINOv2 model only caught 16% of the glaucoma cases on OCT.

**2. Fine-tuning helped on SLO but hurt on OCT.** Compared with its frozen control (B0), the fine-tuned ConvNeXt gained 0.035 AUROC on SLO [0.018, 0.052] but fell 0.092 below it on OCT [−0.114, −0.069]. Since the two models only differ in fine-tuning, the results suggest that fine-tuning corresponds to both the gain and the loss. In summary, the model with the best in-domain score was the least robust to the new modality!

**3. Calibration didn’t transfer.** I applied each model’s SLO-fitted temperature to OCT unchanged, on purpose because in real use, a model moved to a new device usually can’t be recalibrated on that device’s data first. For expected calibration error (ECE), the average gap between how confident the model is and how often it is right, a lower number means the model’s confidence matches its accuracy more closely. For every model in OCT, we saw that ECE rose 2–4x.

![Calibration on SLO vs. OCT](figures/calibration_slo_vs_oct.png)

*Figure 4. Expected calibration error on SLO vs. OCT, using temperatures fitted on SLO only. Lower is better.*

**4. Confidence stopped flagging mistakes.** A useful diagnosis model should know when it’s unsure of its own prediction, getting its least-confident cases to be further reviewed by a clinician. To test this, I had each model abstain on its least-confident 20 percent of patients. To check that the drop in error can be attributed to confidence, I compared it against a setting that got rid of a random 20% of patients, repeated 1,000 times. On SLO, confidence-based abstention lowered error by about 0.04 more than random for every model. On OCT, the fine-tuned model’s advantage shrank to 0.002, which means its confidence no longer tracked whether it was right; this is likely because its sense of confidence was learned on SLO images, which might not carry over to images of another modality.

![Risk–coverage curves](figures/risk_coverage_comparison.png)

*Figure 5. Risk–coverage curves on SLO (left) and OCT (right). Solid lines: abstaining on the least-confident patients first. Dashed lines: average of 1,000 random abstentions. The dotted line marks 80% coverage.*

**5. Subgroups:** I measured AUROC for each race and gender group, reported by the dataset’s numeric group codes, and summarized it with ES-AUC (the equity metric from the FairDomain paper). Every group dropped on OCT. The differences between groups were smaller than the difference between modalities. When I was understanding the dataset, I noticed that the group sizes were uneven with three different race groups having 177, 301 and 1,522 patients. I didn’t compute confidence intervals for subgroups; thus, these results are preliminary.

Full subgroup and confidence-interval results are in `results/final/`.

## Conclusion

On the same patients, switching imaging modality cost 0.09 to 0.23 AUROC. Out of the three models, the model with the best in-domain score turned out to be the most fragile against a new modality. The fine-tuning performance on SLO vs. OCT corresponds with a pattern reported in general computer vision, where fine-tuning can distort pretrained features and hurt performance on new kinds of data (Kumar et al., 2022). My experiment shows that fine-tuning and the larger drop go together, not why. Additionally, the safety features meant to warn a doctor when the model is unreliable, its calibrated probabilities and its confidence, got worse on OCT. Therefore, a strong internal validation number is not a strong indicator of how well a model will do on a different device.

## Limitations

- One training run per model: Because of limited GPU time, the fine-tuned vs. frozen difference hasn’t been checked across random seeds.
- The fine-tuned model overfit: it was trained without data augmentation or weight decay, so part of its OCT drop may be attributed to overfitting rather than fine-tuning in general.
- One dataset with one test split and no other hospitals.
- The OCT inputs are 2D en-face projections instead of the full 3D OCT volumes.
- Subgroup results have no confidence intervals, and the group sizes are uneven.
- These are research models, not clinical tools.

## If I had more time

1. Repeat B0 and B with several random seeds. Then, we can ensure our findings on fine-tuning don't just rely on a single run.
2. Retrain B with augmentation and weight decay, allowing us to tell whether the OCT drop comes from fine-tuning itself or from overfitting.
3. Try linear-probe-then-fine-tune (LP-FT): a method designed to keep pretrained features intact while fine-tuning.
4. Normalize image intensity per image. We can then test whether the brightness difference between SLO and OCT explains part of the drop.
5. Validate on a dataset from another institution.

## Repository

| Notebook | What it does |
|---|---|
| 00_setup_and_data_audit | Dataset download, SLO vs. OCT pixel audit, md leakage check |
| 02_demographics_baseline | Patient splits; demographics-only baseline (0.656 validation AUROC) |
| 03_dinov2_frozen | Arm A: DINOv2 features, linear probe, calibration |
| 04_convnext_frozen | Arm B0: ConvNeXt features, linear probe, calibration |
| 05_convnext_finetuned | Arm B: full fine-tuning, calibration |
| 06_final_evaluation | Test evaluation on SLO and OCT; subgroup, selective prediction and bootstrap analyses |

Every notebook opens in Google Colab and downloads the data from Hugging Face. `results/` holds the training curves and the aggregate test results as CSV files. The dataset is licensed CC BY-NC-ND 4.0, and this repository contains no images, patient-level predictions or model weights.

## References

- Tian et al. FairDomain: Achieving Fairness in Cross-Domain Medical Image Segmentation and Classification. ECCV 2024.
- Kumar et al. Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution. ICLR 2022.


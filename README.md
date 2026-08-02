# 🧠 Brain Tumour Segmentation with Uncertainty Estimation

![Python](https://img.shields.io/badge/Python-3.10-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Keras](https://img.shields.io/badge/Keras-3-red)
![License](https://img.shields.io/badge/License-Research-lightgrey)

U-Net segmentation of brain tumours on **T1 contrast-enhanced MRI**, with **Monte Carlo Dropout** and **Deep Ensemble** uncertainty estimation.

The emphasis is not only on segmentation accuracy, but on **evaluation quality**:

- Leakage-controlled train/validation/test splitting
- Per-case metrics rather than aggregate Dice
- Boundary-aware evaluation (HD95, ASSD)
- Calibration analysis
- Out-of-distribution (OOD) testing
- Whether predicted uncertainty actually identifies the cases the model gets wrong

---

# 📑 Table of Contents

- [Motivation](#-motivation)
- [Dataset](#-dataset)
- [Data Audit](#-what-the-data-audit-found)
- [Preprocessing](#-preprocessing)
- [Split Strategy](#-split-strategy)
- [Model](#-model)
- [Uncertainty Estimation](#-uncertainty-estimation)
- [Results](#-results)
- [Limitations](#-limitations)
- [Reproducing](#-reproducing)
- [Takeaways](#-takeaways)
- [References](#-references)

---

# 🎯 Motivation

A segmentation model that reports a single Dice value tells a clinician nothing about **which of its contours to trust**.

In radiotherapy planning and treatment quality assurance, the contour is an input to dose calculation. A confident but incorrect boundary silently propagates into everything downstream.

Alongside a segmentation prediction, we therefore need a signal that says:

> **"This case needs human review."**

This project asks three questions:

1. **What Dice does a properly evaluated 2D U-Net achieve**, once leakage is controlled, metrics are computed per case, and labels are handled correctly?

2. **Does predicted uncertainty correlate with segmentation error** strongly enough to be useful as a triage signal?

3. **When the model encounters data outside its training distribution and produces a confident hallucination, does uncertainty flag it?**

The third question is arguably the most important for deployment.

Most published segmentation studies evaluate only on data drawn from the same distribution as training, where failures are relatively uncommon.

The interesting failures happen elsewhere.

---

# 📂 Dataset

**Brain Tumor Segmentation Dataset**

Curated by **Atika Akter**

Hosted on Kaggle:

https://www.kaggle.com/datasets/atikaakter11/brain-tumor-segmentation-dataset

The dataset contains **4237 image–mask pairs** across four classes.

| Class | Files | Source |
|:------|------:|:-------|
| No Tumor | 1595 | Br35H (mixed resolutions) |
| Glioma | 649 | Figshare (Cheng et al.) |
| Meningioma | 999 | Figshare |
| Pituitary | 994 | Figshare |

All tumour classes consist primarily of **512×512 T1 contrast-enhanced MR images**.

The dataset is a curated collection assembled from existing public datasets.

> **Note**
>
> Verify the licence on the Kaggle page before redistributing any derived data.
> This repository redistributes **no medical images**.

---

# 🔍 What the Data Audit Found

Before training, every image and mask was audited.

Several important issues were discovered.

---

## 1. Tumour-Free Class Has No Expert Annotation

All **1595** masks in the `no_tumor` class are exactly the same file:

- identical bytes
- identical 160×160 resolution
- completely blank

No tumour-free image has an expert contour.

---

## 2. Tumour-Free Images Come from a Different Population

Unlike the tumour classes, the negative images are **not** 512×512.

Observed resolutions include:

- 225×225
- 251×201
- 630×630
- 168×300
- many additional resolutions

Visual inspection also revealed

- T2-weighted scans
- FLAIR scans
- at least one stock-photo watermark

whereas tumour cases are consistently **T1 contrast-enhanced MRI**.

Resolution alone becomes an almost perfect predictor of class.

A neural network could therefore separate tumour and non-tumour images without learning anatomy.

Because of this,

> **The entire tumour-free class was excluded from training and retained only as an out-of-distribution (OOD) evaluation set.**

---

## 3. Masks Are Not Binary

Although tumour masks appear binary,

JPEG compression introduces between **50 and 90 grey levels**.

These values occur only as a thin ringing halo around boundaries.

The intermediate pixels account for at most **0.8%** of each mask.

Thresholding at **127**

```text
mask > 127
```

recovers a clean binary label.

---

## 4. Duplicate Images

MD5 hashing detected duplicated files.

| Class | Redundant Files |
|-------|----------------:|
| No Tumor | 306 |
| Pituitary | 18 |
| Meningioma | 11 |

Overall,

**189 unique duplicated images**

were removed before splitting.

---

## Final Training Population

After cleaning,

| Property | Value |
|----------|------:|
| Tumour images | **2626** |
| Resolution | **512×512** |
| Empty masks | **0** |
| Multiple connected components | **67** |

---

# ⚙️ Preprocessing

The network operates on

```text
256 × 256
```

images.

This choice was motivated by lesion geometry rather than convention.

The **5th percentile lesion equivalent diameter**

is

```text
32.8 px
```

at native resolution.

After resizing,

```text
16 px
```

remain,

which is comfortably resolvable by a U-Net.

Reducing to

```text
128×128
```

would leave lesions only

```text
8 px
```

wide,

substantially degrading boundary precision.

No masks became empty after resizing.

Native and resized tumour area fractions agreed to **five decimal places**.

---

## Processing Pipeline

Masks

```text
Read
    ↓
Threshold at 127
    ↓
Resize (Nearest Neighbour)
```

Images

```text
Read
    ↓
Resize (INTER_AREA)
    ↓
Per-image z-score normalisation
```

---

### Why Threshold Before Resizing?

Thresholding before resizing keeps labels binary.

Using bilinear interpolation directly on JPEG masks creates artificial soft labels precisely along the contour that determines Dice.

Nearest-neighbour interpolation preserves discrete labels.

---

### Intensity Normalisation

MRI intensities have no absolute physical scale.

Instead of dividing by 255,

each image is normalised independently using

- pixels inside the brain
- z-score normalisation

This produces consistent intensity distributions across scanners.

---

## Data Augmentation

Training augmentation includes

| Transformation | Range |
|---------------|------:|
| Rotation | ±20° |
| Scaling | 0.9–1.1 |
| Translation | ±10% |
| Horizontal Flip | Random |
| Brightness | Random |
| Contrast | Random |

Image and mask share the same geometric transformation.

Interpolation differs:

| Image | Bilinear |
|-------|----------|
| Mask | Nearest Neighbour |

to preserve binary labels.

---

# 🔗 Split Strategy

The dataset provides **no patient identifiers**.

Filenames such as

```text
Tr-gl_0899
```

are simply running indices within each class.

A patient-level split is therefore impossible.

---

## Attempt 1 — Image Embedding Clustering

A first attempt grouped slices by visual similarity using

- 64×64 image embeddings
- hierarchical clustering

Results were implausible.

Single linkage produced one cluster containing

```text
45%
```

of the dataset.

Complete linkage produced

```text
2000 groups
```

from only

```text
2626 slices
```

with a maximum cluster size of four.

Neither reflects realistic patient structure.

---

## Attempt 2 — Nearest-Neighbour Audit

Nearest neighbours between train and test slices were examined.

As image similarity increased,

mask overlap also increased.

For cosine similarity between

```text
0.90–0.95
```

the median mask IoU reached

```text
0.75
```

while lesion centroids differed by only

```text
1.99 pixels
```

Unrelated patients do not typically produce lesions

- two pixels apart
- with three-quarters overlap

indicating substantial slice-level leakage.

---

## Final Linkage Criterion

A stronger linkage rule combined

- image similarity
- mask similarity
- lesion location

```text
link(i, j) =
cosine(image) > 0.85
AND
IoU(mask) > 0.50
AND
centroid distance < 15 px
```

Connected components over this graph produced

| Statistic | Value |
|-----------|------:|
| Groups | **1442** |
| Largest group | **15 slices** |
| Singleton groups | **942** |

---

## Final Dataset Split

Groups—not individual slices—were stratified by tumour class.

| Split | Cases |
|------|------:|
| Train | **1847** |
| Validation | **391** |
| Test | **388** |

Class proportions remain stable across all splits.

The code additionally asserts

- zero linked train/test pairs
- zero linked train/validation pairs

before training begins.

> **Important**
>
> These linked groups are **near-duplicate slice groups**, **not true patients**.
>
> They average **1.8 slices per group**.
>
> Residual slice-level leakage cannot be completely excluded, so reported performance should be interpreted as an **upper bound** rather than a definitive patient-level estimate.

---

#  Model

The segmentation model is a standard **2D U-Net** with four encoder and decoder stages.

## Architecture

| Component | Configuration |
|-----------|---------------|
| Input Size | **256 × 256 × 1** |
| Encoder Filters | **32 → 64 → 128 → 256** |
| Bottleneck | **512 filters** |
| Decoder | Transposed convolutions + skip connections |
| Output | 1-channel sigmoid probability map |

The architecture intentionally remains conventional so that improvements in performance can be attributed to **evaluation methodology rather than architectural complexity**.

---

## Training Design

### Batch Normalisation

Batch Normalisation follows every convolution.

Because only about **1.6%** of pixels belong to tumour, optimisation can become unstable without feature normalisation.

---

### SpatialDropout2D

Spatial dropout is inserted throughout the encoder.

Dropout rate increases with depth:

| Stage | Dropout |
|--------|---------|
| Early encoder | 0.10 |
| Middle encoder | 0.20 |
| Deep encoder | 0.30 |

SpatialDropout2D removes **entire feature maps**, making it the appropriate variant for convolutional Monte Carlo Dropout.

Unlike standard dropout, this preserves spatial coherence while introducing epistemic uncertainty.

---

### Loss Function

Training uses a combination of

```text
Binary Cross Entropy + Dice Loss
```

rather than BCE alone.

The foreground occupies only **1.6%** of all pixels.

Pure BCE therefore spends many epochs predicting only background.

Empirically,

| Loss | Behaviour |
|------|-----------|
| BCE only | Remains in all-background solution for ~20 epochs |
| BCE + Dice | Reaches Dice ≈ 0.60 by Epoch 5 |

---

### Metric Computation

Metrics are computed **per image**, then averaged.

This differs from flattening an entire batch before computing Dice.

Batch-level Dice is dominated by large tumours and hides failures on smaller lesions.

---

## Training Configuration

| Parameter | Value |
|-----------|------:|
| Optimiser | Adam |
| Learning Rate | 1e-3 |
| Batch Size | 16 |
| Scheduler | ReduceLROnPlateau |
| Early Stopping | Yes |
| Restore Best Weights | ✓ |

Training stopped after

```text
76 epochs
```

Best validation Dice:

```text
0.8772
```

---

#  Uncertainty Estimation

The project compares two uncertainty estimation approaches.

1. Monte Carlo Dropout
2. Deep Ensembles

---

# 1️⃣ Monte Carlo Dropout

Monte Carlo Dropout performs multiple stochastic forward passes while dropout remains active during inference.

Each pass samples a slightly different network.

For every test image,

```text
T = 30
```

forward passes are performed.

The mean prediction becomes the final segmentation.

Variation across predictions estimates uncertainty.

---

## Predictive Entropy

Predictive entropy measures

> total predictive uncertainty.

High entropy indicates disagreement among predictions.

However,

entropy mixes together

- epistemic uncertainty
- aleatoric uncertainty

making it less specific for identifying model failures.

---

## Mutual Information

Mutual Information (MI) isolates

> epistemic uncertainty

by measuring disagreement attributable to model parameters.

This is the uncertainty expected to correlate most strongly with segmentation error.

---

## Keras 3 Implementation Issue

An implementation detail proved surprisingly important.

The intuitive implementation

```python
SpatialDropout2D(rate)(x, training=True)
```

does **not** permanently enable dropout inside the Functional API.

During inference,

```python
model.predict(...)
```

overrides the flag.

Symptoms included

- Mutual Information ≈ 1e−9
- negative MI values
- MC predictions identical to deterministic inference

The solution was a custom layer:

```python
class MCSpatialDropout2D(layers.SpatialDropout2D):

    def call(self, inputs, training=None):
        return super().call(inputs, training=True)
```

---

### Why Not Use `model(x, training=True)`?

Calling

```python
model(x, training=True)
```

also enables

**Batch Normalisation**

training behaviour.

Consequences:

- predictions depend on batch composition
- variance contains BatchNorm noise
- uncertainty is no longer attributable solely to dropout

The custom dropout layer avoids this problem.

---

# 2️⃣ Deep Ensemble

Deep Ensembles estimate uncertainty by training several independent models.

Each member has

- different random weight initialisation
- different minibatch ordering
- identical architecture
- identical dataset split

This project uses

```text
3 ensemble members
```

rather than the more common five.

---

## Ensemble Prediction

Final probability

```text
Mean(member probabilities)
```

Uncertainty

- Mutual Information
- Inter-model standard deviation

---

# 📈 Evaluation

Evaluation extends beyond Dice score.

---

## Segmentation Metrics

| Metric | Purpose |
|---------|----------|
| Dice | Region overlap |
| IoU | Region overlap |
| HD95 | Boundary robustness |
| ASSD | Average surface distance |
| Empty Predictions | Failure detection |

---

## Uncertainty Metrics

Uncertainty quality is evaluated using

- Spearman correlation
- Risk–Coverage curves
- Calibration
- OOD detection

---

### Spearman Correlation

Measures whether

higher uncertainty

corresponds to

lower segmentation accuracy.

A stronger negative correlation is better.

---

### Risk–Coverage Curves

Cases are ranked by uncertainty.

The most uncertain fraction is progressively discarded.

If uncertainty is meaningful,

Dice on the remaining cases should increase.

Random ordering serves as a baseline.

---

### Boundary Calibration

Expected Calibration Error (ECE)

is computed only along boundary pixels

where predicted probability lies between

```text
0.02–0.98
```

Whole-image ECE is dominated by confidently classified background pixels and therefore appears artificially excellent regardless of boundary quality.

---

### Out-of-Distribution Evaluation

The excluded

```text
1422 tumour-free images
```

are never used during training.

They serve purely as an out-of-distribution probe.

The key question becomes

> Can uncertainty recognise inputs the model has never been trained to interpret?

---

#  Results

Evaluation was performed on

```text
388 test cases
```

using a threshold selected on the validation set.

---

## Overall Performance

| Metric | Deterministic | MC Dropout | Ensemble (3) |
|:------------------------------|:-----------:|:-----------:|:-----------:|
| Dice | **0.8890** | 0.8738 | 0.8851 |
| Dice SD | 0.1689 | 0.2064 | 0.1792 |
| IoU | **0.8281** | 0.8153 | 0.8246 |
| HD95 Mean | 7.30 | **6.09** | 7.75 |
| HD95 Median | 2.44 | 2.36 | 2.36 |
| ASSD | 1.78 | **1.66** | 1.90 |
| Empty Predictions | 7 | 12 | 7 |
| Dice < 0.5 | 15 | 22 | 16 |
| Spearman (Uncertainty vs Dice) | — | **−0.534** | −0.517 |
| Dice @ 80% Coverage | — | 0.9090 | **0.9209** |
| OOD AUC | — | 0.806 | — |

---

## Interpretation

HD95 mean and median differ by approximately

```text
3×
```

for every model.

Typical boundary agreement is therefore around

```text
2.4 pixels
```

rather than seven.

The mean is dominated by a small number of catastrophic failures.

For this reason,

the median provides the more representative summary.

---

#  Performance by Tumour Type

| Tumour | Deterministic | MC Dropout | Ensemble | Cases |
|:-----------|:-----------:|:-----------:|:-----------:|------:|
| Glioma | 0.789 ± 0.250 | 0.754 ± 0.295 | 0.781 ± 0.266 | 99 |
| Meningioma | 0.919 ± 0.137 | 0.909 ± 0.165 | 0.914 ± 0.156 | 147 |
| Pituitary | 0.927 ± 0.079 | 0.922 ± 0.121 | 0.927 ± 0.058 | 142 |

Glioma remains the most challenging tumour type across every method.

This is consistent with clinical expectations because gliomas exhibit diffuse and infiltrative margins.

---

#  Does Uncertainty Predict Error?

Yes.

Ranking test cases by

**Mutual Information**

and removing increasingly uncertain cases produces

| Coverage | Dice |
|----------:|------:|
| 100% | 0.874 |
| 80% | 0.909 |
| 50% | 0.943 |

A random ordering remains approximately flat near

```text
0.875
```

throughout.

Referring only the most uncertain

```text
20%
```

of cases for human review improves Dice on the remaining cases by approximately

```text
3.5 percentage points.
```

---

## Mutual Information vs Predictive Entropy

| Metric | Spearman Correlation |
|---------|--------------------:|
| Mutual Information | **−0.534** |
| Predictive Entropy | −0.469 |

Mutual Information consistently outperforms entropy.

This matches theoretical expectations because MI isolates epistemic uncertainty, whereas predictive entropy also contains aleatoric uncertainty that does not necessarily predict model error.

---

#  Out-of-Distribution Probe

The

```text
1422 tumour-free images
```

held aside during training provide the OOD evaluation.

Key findings:

| Observation | Result |
|-------------|--------|
| Mean MI | **6.1× higher** than tumour cases |
| OOD Detection AUC | **0.806** |
| Predictive Entropy AUC | 0.773 |
| False Positive Contours | **906 / 1422 (64%)** |
| Large False Positives (>100 px) | 722 |
| Largest Hallucination | 7054 pixels |

Using an MI threshold corresponding to the

```text
95th percentile
```

of tumour-case uncertainty,

**73.5%**

of large false positives are successfully flagged.

However,

**26.5%**

remain undetected.

---

## Why So Many False Positives?

This behaviour is expected.

The model was trained **only on slices containing tumours**.

It therefore never learned that the correct prediction can also be

```text
No tumour.
```

The hallucinated contours are anatomically plausible rather than random noise.

Many surround

- enlarged ventricles
- bilateral grey matter
- non-contrast anatomical structures

particularly on

- T1
- T2
- FLAIR

images where the intensity distribution differs from T1 contrast-enhanced MRI.

Importantly,

the Mutual Information map consistently highlights these hallucinated regions,

demonstrating that the model can produce a convincing-looking contour while simultaneously signalling uncertainty.

---
---

#  Limitations

Although the reported results are encouraging, several important limitations should be considered when interpreting them.

## 1. Near-Duplicate Groups Are Not Patients

The dataset contains **no patient identifiers**.

Near-duplicate slices were grouped using image similarity and lesion geometry, producing groups averaging **1.8 slices** each.

While this substantially reduces train–test leakage, it is **not equivalent to a true patient-level split**.

Residual slice-level leakage therefore cannot be completely excluded.

> **Implication**
>
> Reported segmentation performance should be interpreted as an **upper bound**, rather than a definitive estimate of patient-level generalisation.

---

## 2. The OOD Probe Is Confounded

The held-out tumour-free images differ from the training distribution in several ways simultaneously:

- Tumour status
- Scanner source
- MRI sequence
- Image resolution
- Dataset provenance

Consequently, the reported OOD AUC (**0.806**) measures recognition of **unfamiliar inputs**, not solely recognition of tumour absence.

---

## 3. No Tumour-Free Images During Training

Training intentionally excluded all negative images because they lacked expert annotations and originated from a different source population.

As a result, the network never learned that

```text
"No tumour"
```

is a valid prediction.

The observed false-positive rate on the OOD dataset is therefore expected.

---

## 4. Small Ensemble Size

The deep ensemble contains

```text
3 models
```

rather than the more common five.

A larger ensemble would likely provide smoother and more stable uncertainty estimates.

---

## 5. 2D Slice-Wise Segmentation

The model operates independently on individual MRI slices.

It therefore ignores

- inter-slice anatomical continuity
- volumetric context
- three-dimensional tumour morphology

Reported metrics should not be directly compared with modern **3D segmentation benchmarks**.

---

## 6. Stochastic MC Dropout

Monte Carlo Dropout remains stochastic even with a fixed training seed.

Across repeated inference runs,

aggregate metrics vary by less than **1%**.

---

#  Notebook Structure

The accompanying notebook is organised into five sections.

| Section | Description |
|----------|-------------|
| **1. Data Audit** | Dataset sanity checks, duplicate removal, mask validation, leakage analysis |
| **2. Preprocessing** | Image resizing, thresholding, normalisation, augmentation, data loaders |
| **3. Model Training** | U-Net implementation, optimisation, callbacks, training |
| **4. Uncertainty Estimation** | MC Dropout, Deep Ensemble, uncertainty maps |
| **5. Evaluation** | Segmentation metrics, calibration, risk–coverage analysis, OOD evaluation |

---

#  Reproducing the Results

## Environment

| Component | Version |
|-----------|---------|
| Python | 3.10 |
| TensorFlow | 2.x |
| Keras | 3 |
| Platform | Kaggle Notebook |
| GPU | NVIDIA P100 |

---

## Expected Runtime

Approximate execution time on a Kaggle P100 GPU.

| Stage | Time |
|--------|------|
| Data Audit | ~4 min |
| Base Model Training | ~25 min |
| Ensemble Training | ~25 min per model |
| MC Dropout (T = 30) | ~3 min per 1400 images |

---

## Recommended Settings

```python
SEED = 42

IMG_SIZE = 256

BATCH_SIZE = 16

T = 30
```

Attach the Kaggle dataset and execute the notebook sequentially from top to bottom.

---

#  Key Takeaways

The primary contribution of this project is **not a new network architecture**, but a more rigorous evaluation methodology.

Several lessons emerged during development.

### Evaluation Matters More Than Architecture

The U-Net architecture is almost entirely conventional.

Most of the improvement in reported reliability comes from

- leakage-controlled splitting
- correct mask preprocessing
- per-case metrics
- boundary-aware evaluation

rather than architectural novelty.

---

### Proper Data Auditing Is Essential

The initial dataset contained several hidden issues:

- duplicated images
- non-binary masks
- tumour-free images from a different source population
- strong acquisition shortcuts

Ignoring these issues would likely have produced overly optimistic performance estimates.

---

### Mutual Information Is a Better Error Indicator

Among the uncertainty measures evaluated,

**Mutual Information** showed the strongest relationship with segmentation error.

It consistently outperformed predictive entropy for identifying difficult cases.

---

### MC Dropout Offers an Attractive Trade-Off

Compared with deterministic inference,

MC Dropout

- requires only a single trained model
- approaches the performance of a deep ensemble
- successfully ranks uncertain cases
- detects many out-of-distribution hallucinations

Although it sacrifices roughly **1–1.5 Dice points**, it provides a valuable indication of **when not to trust the prediction**.

For many clinical workflows, this trade-off is preferable to a highly confident but incorrect segmentation.

---


#  Dataset

**Brain Tumor Segmentation Dataset**

Akter, A.

Kaggle:

https://www.kaggle.com/datasets/atikaakter11/brain-tumor-segmentation-dataset

This repository redistributes **no medical images**.

---

# 📖 References

1. **Ronneberger O., Fischer P., Brox T.**

   *U-Net: Convolutional Networks for Biomedical Image Segmentation.*

   MICCAI 2015.

   DOI: https://doi.org/10.1007/978-3-319-24574-4_28

2. **Gal Y., Ghahramani Z.**

   *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning.*

   ICML 2016.

   https://arxiv.org/abs/1506.02142

3. **Kendall A., Gal Y.**

   *What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?*

   NeurIPS 2017.

   https://arxiv.org/abs/1703.04977

4. **Lakshminarayanan B., Pritzel A., Blundell C.**

   *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.*

   NeurIPS 2017.

   https://arxiv.org/abs/1612.01474

5. **Nair T. et al.**

   *Exploring Uncertainty Measures in Deep Networks for Multiple Sclerosis Lesion Detection and Segmentation.*

   Medical Image Analysis, 59 (2020).

   DOI: https://doi.org/10.1016/j.media.2019.101557

---


**Author:** Sajid Saleem

**Project:** Brain Tumour Segmentation with Uncertainty Estimation using U-Net, Monte Carlo Dropout, and Deep Ensembles

---

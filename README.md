# Heart–Lung Sound Separation and Wheeze Preservation

Research repository accompanying the manuscript **“Evaluating Lung-Sound Extraction Techniques for Cardiac-Interference Suppression and Wheeze Preservation.”**

This project investigates single-channel heart–lung sound separation for digital auscultation, with particular emphasis on suppressing cardiac interference while preserving clinically relevant respiratory sound characteristics. It compares classical signal processing and learning-based techniques under a common experimental framework and evaluates both source reconstruction and wheeze-related spectral concentration.

## Motivation

Heart and lung sounds overlap in both time and frequency, making cardiac-interference suppression challenging. Conventional separation metrics quantify reconstruction quality but do not directly establish whether respiratory abnormalities are preserved. This study therefore complements signal-level evaluation with a reference-relative Gini-index analysis of wheeze-related spectral concentration.

## Separation Methods

| Method | Description |
| --- | --- |
| Chebyshev band-pass filtering | Sixth-order Type-I filter with a 20–1600 Hz passband and 0.5 dB ripple. |
| EMD–FFT | Empirical mode decomposition, Hilbert–Heron heart-event localization, and FFT-based reconstruction of removed intervals. |
| Iterative wavelet-based separation | Discrete wavelet decomposition with adaptive thresholding, iterative coherent/residual component separation, and overlap–add reconstruction. |
| NMF-based deep learning | Multi-constrained non-negative matrix factorization (MCNMF), KS clustering, heart-sound classification, and class-specific embedding-space centroid networks (ECNet) with LSTM/BiLSTM branches. |

The EMD–FFT, wavelet, and NMF-based methods are implementations of previously published approaches (see References).

## Datasets and Experimental Design

The experiments use recordings from two source datasets:

- **ICBHI 2017 Respiratory Sound Database:** lung sounds with respiratory-cycle boundaries and crackle/wheeze annotations.
- **Yaseen et al. (2018) heart-sound database:** normal heart sounds, aortic stenosis (AS), mitral regurgitation (MR), mitral stenosis (MS), and mitral valve prolapse (MVP).

All selected recordings were converted to mono, resampled to 4 kHz, normalized, and trimmed or padded to 10 seconds. Synthetic additive mixtures were constructed using heart-to-lung power ratios between 0 and 5 dB. Source recordings were partitioned before mixture generation to prevent source-recording overlap across the training, validation, and test sets.

| Partition | Mixtures per heart-sound class | Total mixtures |
| --- | ---: | ---: |
| Training | 700 | 3,500 |
| Validation | 150 | 750 |
| Testing | 150 | 750 |
| **Total** | **1,000** | **5,000** |

A separate evaluation set of 320 mixtures was constructed from 64 wheeze-annotated lung recordings and five normal heart recordings. This set was used exclusively for the wheeze-preservation analysis and was not used for ECNet training or model selection.

## Evaluation Framework

### 1. Signal-level separation

All four methods were evaluated on the same held-out test mixtures and corresponding source references using:

- Absolute normalized correlation for both heart and lung signals.
- Signal-to-noise ratio (SNR) for the estimated lung signal.
- Source-to-distortion ratio (SDR), source-to-interference ratio (SIR), and source-to-artifact ratio (SAR), calculated using BSS Eval (`mir_eval`).

### 2. Wheeze-related spectral preservation

Orthogonal non-negative matrix factorization (ONMF) and Gini-index-based spectral sparsity are used to reconstruct and characterize wheeze-related spectral components. The analysis compares the spectral concentration of the mixed and separated signals relative to the clean lung reference.

The error-recovery measure is defined as:

$$
E_{\mathrm{mix}} = |G_{\mathrm{mix}} - G_{\mathrm{ref}}|, \qquad
E_{\mathrm{sep}} = |G_{\mathrm{sep}} - G_{\mathrm{ref}}|
$$

$$
R = E_{\mathrm{mix}} - E_{\mathrm{sep}}
$$

where $G_{\mathrm{ref}}$, $G_{\mathrm{mix}}$, and $G_{\mathrm{sep}}$ are the Gini indices of the reference, mixed, and separated lung signals, respectively.

- $R > 0$: the separated signal is closer to the reference Gini index.
- $R = 0$: no change in Gini-index error.
- $R < 0$: the separated signal is farther from the reference Gini index.

This measure assesses recovery of reference-like spectral concentration rather than directly verifying individual wheeze events or diagnostic performance.

## Main Findings

The NMF-based deep learning approach achieved the strongest overall lung-sound reconstruction, while iterative wavelet separation was the strongest training-free alternative. The Gini-index analysis further demonstrated the importance of considering both the proportion of recordings showing improvement and the magnitude of spectral recovery.

<!-- Optional: add quantitative results and manuscript figures here after confirming that they are cleared for public release. -->

## Repository Usage

<!-- To be completed after inspecting the implementation: repository structure, environment and dependencies, dataset preparation, training, inference, evaluation commands, and model checkpoints (if available). -->

Implementation-specific documentation will be added alongside the code.

## Limitations

- The evaluation uses controlled synthetic additive mixtures rather than naturally co-recorded heart and lung sounds.
- The mixtures do not reproduce body transmission, spatial coupling, environmental noise, or device-specific recording effects.
- Gini-index recovery is a measure of spectral concentration, not direct evidence of individual wheeze-event preservation or clinical utility.

This repository is intended for research and is not a clinically validated diagnostic tool.

## Associated Manuscript

**Evaluating Lung-Sound Extraction Techniques for Cardiac-Interference Suppression and Wheeze Preservation**

Umesha Tilakarathna, Poorna Ajendra, Theekshana Dineth, Roshan Godaliyadda, and Parakrama Ekanayake.

University of Peradeniya, Sri Lanka.

<!-- Add the publication venue, DOI, and BibTeX citation once publicly available. -->

## References

- Hadjileontiadis, L. J., & Panas, S. M. (1998). A wavelet-based reduction of heart sound noise from lung sounds. *International Journal of Medical Informatics*, 52, 183–190.
- Mondal, A., Banerjee, P., & Somkuwar, A. (2017). Enhancement of lung sounds based on empirical mode decomposition and Fourier transform algorithm. *Computer Methods and Programs in Biomedicine*, 139, 119–136. [DOI](https://doi.org/10.1016/j.cmpb.2016.10.025)
- Wang, W., et al. (2023). Heart–lung sound separation by nonnegative matrix factorization and deep learning. *Biomedical Signal Processing and Control*, 79, 104180. [DOI](https://doi.org/10.1016/j.bspc.2022.104180)
- Muñoz-Montoro, A. J., et al. (2023). An ambient denoising method based on multi-channel non-negative matrix factorization for wheezing detection. *The Journal of Supercomputing*, 79, 1571–1591. [DOI](https://doi.org/10.1007/s11227-022-04706-x)
- Yaseen, Son, G.-Y., & Kwon, S. (2018). Classification of heart sound signal using multiple features. *Applied Sciences*, 8(12), 2344. [DOI](https://doi.org/10.3390/app8122344)
- Rocha, B. M., et al. (2018). A respiratory sound database for the development of automated classification. *Precision Medicine Powered by pHealth and Connected Health*, 33–37. [DOI](https://doi.org/10.1007/978-981-10-7419-6_6)

## Data and Code Licensing

The source datasets are subject to their respective terms of use. Obtain the recordings from their original providers and verify the applicable permissions before redistributing data or trained models. See the repository's license, if provided, for the terms applicable to the code.

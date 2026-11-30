# Heart–Lung Sound Separation and Wheeze Preservation

Research repository accompanying the accepted paper **“Evaluating Lung-Sound Extraction Techniques for Cardiac-Interference Suppression and Wheeze Preservation.”**

This project investigates single-channel heart–lung sound separation for digital auscultation, with particular emphasis on suppressing cardiac interference while preserving clinically relevant respiratory sound characteristics. It compares classical signal processing and learning-based techniques under a common experimental framework and evaluates both source reconstruction and wheeze-related spectral concentration.

**Publication status:** Accepted; forthcoming (2026).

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

## Results

### Lung-sound reconstruction

All four methods were evaluated on the same 750 held-out synthetic mixtures. The NMF-based deep learning method achieved the highest lung-signal correlation, SNR, SDR and SAR within each of the five heart-sound classes. The wavelet-based method was the strongest training-free approach.

The following table reports the class-wise lung-signal results from the accepted manuscript.

| Heart class | Method | LS correlation | SNR (dB) | SDR (dB) | SIR (dB) | SAR (dB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Normal | Chebyshev | 0.31 | -3.20 | 6.48 | 16.28 | 7.16 |
| Normal | EMD–FFT | 0.61 | 0.41 | -1.73 | 7.43 | -0.01 |
| Normal | Wavelet | 0.81 | 5.23 | 4.15 | 15.28 | 4.77 |
| Normal | NMF–DL | **0.95** | **11.84** | **12.14** | **18.42** | **13.84** |
| AS | Chebyshev | 0.31 | -3.15 | 6.45 | 15.39 | 7.33 |
| AS | EMD–FFT | 0.44 | -2.54 | -5.56 | -0.12 | -0.76 |
| AS | Wavelet | 0.83 | 5.89 | 5.10 | **17.31** | 5.68 |
| AS | NMF–DL | **0.91** | **8.89** | **8.99** | 11.97 | **13.03** |
| MR | Chebyshev | 0.29 | -3.55 | 6.63 | **17.79** | 7.16 |
| MR | EMD–FFT | 0.53 | -0.74 | -3.37 | 4.25 | -0.88 |
| MR | Wavelet | 0.80 | 4.84 | 3.79 | 14.17 | 4.74 |
| MR | NMF–DL | **0.93** | **10.35** | **10.86** | 15.55 | **13.64** |
| MS | Chebyshev | 0.28 | -3.40 | 7.12 | 17.43 | 7.80 |
| MS | EMD–FFT | 0.61 | 0.23 | -1.85 | 6.85 | -0.02 |
| MS | Wavelet | 0.84 | 6.09 | 5.35 | **18.34** | 5.75 |
| MS | NMF–DL | **0.94** | **10.56** | **11.13** | 16.02 | **13.47** |
| MVP | Chebyshev | 0.30 | -3.55 | 6.60 | **20.29** | 6.90 |
| MVP | EMD–FFT | 0.56 | -0.91 | -2.97 | 3.41 | 0.34 |
| MVP | Wavelet | 0.83 | 5.98 | 5.18 | 18.36 | 5.52 |
| MVP | NMF–DL | **0.93** | **10.46** | **10.92** | 15.00 | **13.91** |

Across all five cardiac classes, NMF–DL achieved mean LS correlation of **0.934**, SNR of **10.421 dB**, SDR of **10.805 dB**, and SAR of **13.578 dB**. The wavelet method achieved mean LS correlation of 0.819 and SNR of 5.605 dB.

### Time-domain comparison

![Mixed heart–lung signal, clean references, and lung estimates from all four methods](figures/signal_plot_v3.png)

*Representative synthetic mixture: the wavelet and NMF-based estimates more closely follow the reference lung waveform than the Chebyshev and EMD–FFT outputs.*

### Power spectral density comparison

<p align="center">
  <img src="figures/psd.png" alt="Power spectral density comparison of the four lung estimates and reference sources" width="700">
</p>

*Estimated lung-signal spectra compared with the reference lung and heart spectra for the same representative mixture.*

### Heart-sound reconstruction

<p align="center">
  <img src="figures/heart_corr.jpeg" alt="Class-wise mean heart-signal correlation" width="650">
</p>

| Method | Mean heart-signal correlation |
| --- | ---: |
| NMF-based deep learning | **0.966** |
| Wavelet | 0.908 |
| EMD–FFT | 0.656 |
| Chebyshev | 0.088 |

### Wheeze-related spectral preservation

Each scatter plot compares mixing-induced Gini error (horizontal axis) with residual post-separation error (vertical axis). Points below the identity line indicate improvement; points above it indicate deterioration.

| NMF-based deep learning | Wavelet-based method |
| :---: | :---: |
| ![NMF–DL Gini error recovery](figures/nmf_deep_learning_gini.png) | ![Wavelet Gini error recovery](figures/wavelet_gini.png) |
| **EMD–FFT** | **Chebyshev filtering** |
| ![EMD–FFT Gini error recovery](figures/emd_fft_gini.png) | ![Chebyshev Gini error recovery](figures/chebyshev_gini.png) |

| Method | Recordings | Closer to reference (%) | Farther from reference (%) | Mean Gini-error recovery ± SD |
| --- | ---: | ---: | ---: | ---: |
| NMF-based deep learning | 320 | 70.9 | 29.1 | **0.0321 ± 0.0581** |
| Wavelet | 320 | 62.8 | 37.2 | 0.0238 ± 0.0630 |
| EMD–FFT | 320 | 46.6 | 53.4 | -0.0076 ± 0.0868 |
| Chebyshev | 320 | **87.5** | 12.5 | 0.0017 ± 0.0018 |

Although Chebyshev filtering moved the largest proportion of recordings closer to the reference Gini index, the magnitude of improvement was negligible. NMF–DL achieved the largest mean Gini-error recovery and the strongest overall signal reconstruction. These results motivate joint interpretation of signal-level and feature-specific metrics rather than reliance on any single measure.

*Figures and numerical results are from the accepted author manuscript.*

## Repository Usage

### Code availability

This cleaned release contains the supplied Chebyshev, EMD–FFT and final WTST-NST wavelet implementations, together with a common Gini evaluator for all four methods. **The MCNMF–KS–ECNet model, training code and checkpoints were not present in the supplied archive.** The NMF–DL results above are manuscript results, not results generated by this release. The Gini evaluator accepts precomputed NMF–DL lung estimates; NMF–DL inference is explicitly unavailable until the original implementation is added.

```text
lung_separation/
  methods/
    chebyshev.py      # Type-I Chebyshev baseline
    emd_fft.py        # Original 4-kHz Mondal filter
    wavelet.py        # Final WTST-NST core
  gini/
    gini.py           # Finite-sample Gini statistic
    gini_refined.py   # ONMF-based wheeze spectrum
    spectral.py       # Legacy mean-magnitude spectrum
    evaluation.py     # Four-signal Gini metrics and error recovery
  separation.py       # Shared denoising interface
  audio.py            # WAV loading and saving
  cli.py              # Denoising and Gini batch commands
figures/              # Accepted manuscript figures (no plotting scripts)
tests/                # Synthetic smoke tests
requirements.txt
```

### Installation

Python 3.10+ is required. From the repository root:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Denoise one WAV file

```bash
python -m lung_separation.cli denoise --method wavelet --input mixture.wav --output outputs/wavelet
```

Replace `wavelet` with `chebyshev` or `emd_fft` for the other available methods. Outputs are `heart.wav` and `lung.wav`, at 4 kHz, as floating-point WAVs. The heart estimate for Chebyshev and EMD–FFT is the mixture minus the estimated lung signal. Input WAVs are converted to mono and resampled if necessary.

### Denoise the held-out dataset

Expected dataset layout (not included):

```text
data/processed/test/
  HLS/Normal/mix_0001.wav
  HS_clean/Normal/hs_0001.wav
  LS_clean/Normal/ls_0001.wav
  ...
```

```bash
python -m lung_separation.cli batch --method wavelet --dataset data/processed --split test --output outputs/wavelet
```

The command writes estimates to `outputs/wavelet/test/HS_est/<class>/` and `LS_est/<class>/`, plus a processing CSV and JSON summary. Run separately with `chebyshev` and `emd_fft`. Use `--limit 2` for a quick check. The original signal-level evaluation helper (`codes.evaluate_error_check` / `codes.evaluate`) was not included; the batch command saves the estimates but does not claim to reproduce the manuscript correlation/SNR/BSS Eval tables.

### Gini-index wheeze preservation

Use the separate wheeze-preservation dataset, with the same `HLS`, `HS_clean` and `LS_clean` layout. Names with a final numeric index are supported. For the HLS-320 manifest schema, add `--manifest path/to/manifest.csv` (columns: `heart_class`, `pair_number`, `mixed_hls_path`, `lung_reference_path`, `heart_reference_path`).

```bash
python -m lung_separation.cli gini --method chebyshev --dataset data/wheeze320 --output outputs/gini_chebyshev
python -m lung_separation.cli gini --method emd_fft --dataset data/wheeze320 --output outputs/gini_emd_fft
python -m lung_separation.cli gini --method wavelet --dataset data/wheeze320 --output outputs/gini_wavelet
python -m lung_separation.cli gini --method nmf_dl --dataset data/wheeze320 --estimates outputs/ecnet --output outputs/gini_nmf_dl
```

For NMF–DL, put the original ECNet estimates in `outputs/ecnet/LS_est/<class>/ls_est_0001.wav`, etc. The `--estimates` option works with any method to skip denoising and evaluate existing outputs. The Gini runner saves per-recording results, including the mixture, clean lung, clean heart and estimated lung Gini values and signed error recovery, in `gini_results.csv`, and aggregate results in `gini_summary.json`. Errors are recorded in the CSV; a nonzero exit code indicates failed recordings. No figures are generated.

The default `refined` protocol follows the ONMF procedure in the accepted manuscript and the final wavelet Gini v4 code: 2048 Hz, Hamming window of 256 samples, hop 192, FFT 512, 100–1000 Hz, up to 80 bases, 120 iterations, median basis-Gini selection, and raw (not unit-rescaled) Gini. The older supplied Chebyshev Gini runner instead used a mean-magnitude spectrum; `--protocol mean` preserves that alternative, **not** the manuscript ONMF protocol. Do not mix protocol outputs in a comparison.

### Python usage

```python
from lung_separation.audio import load_audio
from lung_separation.separation import separate
from lung_separation.gini.evaluation import evaluate

mix = load_audio("mixture.wav")
heart, lung = separate(mix, "wavelet")
metrics = evaluate(mix, load_audio("clean_lung.wav"),
                   load_audio("clean_heart.wav"), lung)
print(metrics["gini_error_reduction"])
```

### Implementation provenance and reproducibility

- Wavelet: `wtst_nst_core.py`, with parameters confirmed in `run_wavelet_dataset_evaluation_direct_v3.py` and `run_wavelet_gini_dataset_evaluation_v4.py`: db4, 4096 samples, 50% overlap, maximum boundary-safe level, threshold factor 2.7, energy tolerance 1e-5, maximum 100 iterations, periodization, Hann blending, paper R0 convention. The core is unchanged.
- Chebyshev: separation functions extracted from `run_chebyshev_dataset_evaluation_direct.py`; no change to filter parameters.
- EMD–FFT: original `mondal2017_filter.py`, used by the supplied 4-kHz evaluation and HLS-320 runners. The alternative strict/reviewed 8-kHz versions were excluded. The 4-kHz implementation uses peak-centered fixed boundary extensions and PyEMD (or a SciPy fallback), whereas the manuscript describes minima-based boundaries and an NSD criterion. The source defines an NSD constant but does not explicitly configure that stopping criterion in PyEMD. Verify which implementation generated the manuscript results before claiming exact reproduction. The backend also silently falls back on some errors in the supplied code; this behavior was retained.
- Gini: original `gini.py`, `gini_refined.py`, `spectral.py`, and the metrics from final wavelet Gini v4. The supplied EMD HLS-320 runner imports a `codes/gini index` package that was absent. The shared refined evaluator is therefore a new integration of the available code, not a verified reconstruction of the missing EMD/NMF–DL-specific runners.
- New code: common CLI, dataset discovery/manifest support, WAV I/O wrapper and smoke tests. No new separation algorithm has been substituted for a missing method. No datasets or checkpoints are distributed.

Run smoke tests with `python -m unittest discover -s tests -v` after installing dependencies. Exact reproduction of the manuscript results requires the original datasets, model code and checkpoints, and confirmation of the original experimental configuration.

## Limitations

- The evaluation uses controlled synthetic additive mixtures rather than naturally co-recorded heart and lung sounds.
- The mixtures do not reproduce body transmission, spatial coupling, environmental noise, or device-specific recording effects.
- Gini-index recovery is a measure of spectral concentration, not direct evidence of individual wheeze-event preservation or clinical utility.

This repository is intended for research and is not a clinically validated diagnostic tool.

## Associated Paper

**Evaluating Lung-Sound Extraction Techniques for Cardiac-Interference Suppression and Wheeze Preservation**

Umesha Tilakarathna, Poorna Ajendra, Theekshana Dineth, Roshan Godaliyadda, and Parakrama Ekanayake.

University of Peradeniya, Sri Lanka.

**Status:** Accepted; publication forthcoming.

<!-- Add the confirmed publication venue, DOI, and BibTeX citation once available. -->

## References

- Hadjileontiadis, L. J., & Panas, S. M. (1998). A wavelet-based reduction of heart sound noise from lung sounds. *International Journal of Medical Informatics*, 52, 183–190.
- Mondal, A., Banerjee, P., & Somkuwar, A. (2017). Enhancement of lung sounds based on empirical mode decomposition and Fourier transform algorithm. *Computer Methods and Programs in Biomedicine*, 139, 119–136. [DOI](https://doi.org/10.1016/j.cmpb.2016.10.025)
- Wang, W., et al. (2023). Heart–lung sound separation by nonnegative matrix factorization and deep learning. *Biomedical Signal Processing and Control*, 79, 104180. [DOI](https://doi.org/10.1016/j.bspc.2022.104180)
- Muñoz-Montoro, A. J., et al. (2023). An ambient denoising method based on multi-channel non-negative matrix factorization for wheezing detection. *The Journal of Supercomputing*, 79, 1571–1591. [DOI](https://doi.org/10.1007/s11227-022-04706-x)
- Yaseen, Son, G.-Y., & Kwon, S. (2018). Classification of heart sound signal using multiple features. *Applied Sciences*, 8(12), 2344. [DOI](https://doi.org/10.3390/app8122344)
- Rocha, B. M., et al. (2018). A respiratory sound database for the development of automated classification. *Precision Medicine Powered by pHealth and Connected Health*, 33–37. [DOI](https://doi.org/10.1007/978-981-10-7419-6_6)

## Data and Code Licensing

The source datasets are subject to their respective terms of use. Obtain the recordings from their original providers and verify the applicable permissions before redistributing data or trained models. See the repository's license, if provided, for the terms applicable to the code. The paper figures are attributed to the accepted author manuscript and are subject to the applicable publication agreement; a code license does not automatically license the figures or datasets.

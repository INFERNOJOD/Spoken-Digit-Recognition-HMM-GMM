# Spoken Digit Recognition using GMM and HMM

A speaker-independent spoken digit recognition system built from scratch using **Gaussian Mixture Models (GMMs)** and **Hidden Markov Models (HMMs)**. The project classifies spoken digits (0–9) by extracting acoustic features from audio recordings and modeling speech using probabilistic machine learning techniques.

The system was trained on recordings from multiple speakers and evaluated on an entirely unseen speaker to measure real-world generalization performance.

---

## Overview

This project implements a complete speech recognition pipeline from scratch, including:

- Audio preprocessing and feature extraction
- MFCC, Delta and Delta-Delta feature generation
- Gaussian Mixture Models using Expectation-Maximization (EM)
- Hidden Markov Models using Baum-Welch training
- K-Means based vector quantization
- Speaker-independent evaluation
- Confusion matrix analysis and performance benchmarking

The objective was to compare the effectiveness of GMMs and HMMs for isolated spoken digit recognition while understanding the underlying algorithms without relying on machine learning libraries.

---

## Dataset

The dataset contains approximately **3000 spoken digit recordings** across multiple speakers.

### Training Set

- Speakers 1–5
- Used for model training and validation

### Test Set

- Speaker 6
- Completely unseen during training
- Used for final evaluation

This setup evaluates how well the models generalize to new speakers.

---

## Feature Extraction Pipeline

Each audio recording undergoes the following processing steps:

### 1. Pre-Emphasis Filtering

A pre-emphasis filter is applied to amplify high-frequency speech components.

### 2. MFCC Extraction

13 Mel-Frequency Cepstral Coefficients (MFCCs) are extracted from each frame.

### 3. Temporal Features

To capture speech dynamics:

- 13 Delta coefficients
- 13 Delta-Delta coefficients

are computed.

### 4. Feature Normalization

Cepstral Mean and Variance Normalization (CMVN) is applied to improve robustness against speaker and recording variations.

### Final Feature Representation

```text
13 MFCCs
13 Delta Features
13 Delta-Delta Features
------------------------
39-Dimensional Feature Vector
```

---

## Gaussian Mixture Model (GMM)

The GMM implementation models the acoustic feature distribution of each digit.

### Key Features

- Implemented completely from scratch
- Diagonal covariance matrices
- 16 Gaussian components per digit
- Expectation-Maximization (EM) training
- Variance flooring for numerical stability
- Log-domain probability computations

### Training Procedure

1. Initialize mixture means, variances and weights
2. Perform E-Step to compute responsibilities
3. Perform M-Step to update parameters
4. Repeat until convergence

---

## Hidden Markov Model (HMM)

A discrete left-to-right HMM was implemented to model temporal speech structure.

### Key Features

- Implemented completely from scratch
- 8 hidden states
- Left-to-right topology
- Baum-Welch training
- Forward-Backward algorithm
- Log-domain computation
- Laplace smoothing

### State Transitions

```text
State 1 → State 2 → State 3 → ... → State 8
```

with self-loops allowed.

---

## Vector Quantization

Since the HMM uses discrete emissions, continuous speech features must first be converted into symbols.

### K-Means Clustering

A custom K-Means implementation is used to create:

```text
64 Acoustic Symbols
```

Each speech frame is mapped to its nearest centroid before HMM training.

---

## Results

### Validation Performance

| Model | Validation Accuracy |
|---------|---------|
| GMM | 97.11% |
| HMM | 87.63% |

### Test Performance (Unseen Speaker)

| Model | Test Accuracy |
|---------|---------|
| GMM | 85.80% |
| HMM | 80.80% |

### Correct Predictions

| Model | Correct / Total |
|---------|---------|
| GMM | 429 / 500 |
| HMM | 404 / 500 |

The GMM achieved the highest overall accuracy on the unseen speaker test set.

---

## Model Comparison

### GMM Strengths

- Continuous feature modeling
- Faster training
- Better generalization to unseen speakers
- Higher overall accuracy

### HMM Strengths

- Explicit temporal modeling
- Captures speech progression over time
- More principled sequence modeling approach

### Observations

Although HMMs theoretically model speech sequences better, the discretization step introduced information loss. As a result, the continuous-feature GMM achieved higher recognition accuracy on this dataset.

---

## Repository Structure

```text
.
├── main.py
├── gmm.py
├── hmm.py
├── data_loading.py
├── report.pdf
├── gmms.pkl
├── hmms.pkl
├── gmm_cm.png
├── hmm_cm.png
└── recordings/
```

---

## How to Run

### Install Dependencies

```bash
pip install numpy librosa matplotlib
```

### Train and Evaluate Models

```bash
python3 main.py
```

The script will:

- Load audio recordings
- Extract features
- Train GMM models
- Train HMM models
- Evaluate both systems
- Generate confusion matrices
- Save trained models

---

## Sample Output

```text
GMM Validation Accuracy: 97.11%
GMM Test Accuracy: 85.80%

HMM Validation Accuracy: 87.63%
HMM Test Accuracy: 80.80%
```

---

## Technologies Used

- Python
- NumPy
- Librosa
- Matplotlib

---

## Key Learning Outcomes

- Speech Signal Processing
- MFCC Feature Extraction
- Probabilistic Machine Learning
- Expectation-Maximization (EM)
- Hidden Markov Models
- Baum-Welch Training
- Forward-Backward Algorithm
- Vector Quantization
- Speaker-Independent Evaluation

---

## Author

**Krish Yadav**  DA24B043
Indian Institute of Technology Madras

This project was developed as part of coursework in machine learning and speech processing, with all core algorithms implemented from scratch for educational and analytical purposes.

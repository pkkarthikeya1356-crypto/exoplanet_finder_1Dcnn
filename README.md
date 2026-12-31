# Exoplanet Finder: 1D CNN Classification

A deep learning project that uses **1D Convolutional Neural Networks (CNNs)** to distinguish between Kepler exoplanet candidates and false positives using phase-folded light curves and additional astrophysical features.

## Project Overview

Identifying genuine exoplanet candidates from astronomical observations is a challenging classification problem. Transit-like signals can arise from both genuine planetary transits and false-positive events.

This project builds a binary classification pipeline using data from the **NASA Kepler Objects of Interest (KOI) catalogue**.

The objective is to classify eligible Kepler observations into:

- **False Positive (0)**
- **Candidate (1)**

Confirmed exoplanets are excluded from the binary classification task.

## Model Architecture

The proposed model combines two sources of information:

1. **Light-curve branch:** A 1D CNN extracts temporal patterns from phase-folded light curves containing 101 data points.
2. **Feature branch:** Additional tabular features are processed through a separate input branch.

The learned representations are concatenated and passed through fully connected layers for binary classification.

### Architecture Diagram

![1D CNN Architecture](assets/exoplanet_1dcnn_architecture.png)

### Key Components

- Three Conv1D blocks with 32, 64 and 64 filters.
- Batch Normalization and ReLU activation.
- MaxPooling1D for dimensionality reduction.
- Spatial Dropout for regularization.
- Feature concatenation between CNN and tabular branches.
- Dense classification head with a sigmoid output.

## Data Processing Pipeline

The project follows a structured preprocessing workflow:

1. Load the Kepler Objects of Interest catalogue.
2. Filter out confirmed exoplanets.
3. Retrieve and process Kepler light-curve observations.
4. Apply quality filtering and normalization.
5. Phase-fold light curves using orbital period and epoch information.
6. Resample light curves into fixed-length sequences of 101 points.
7. Prepare additional tabular features.
8. Split the dataset while grouping observations by host star to prevent the same host from appearing across different data splits.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- TensorFlow / Keras
- Google Colab
- NASA Kepler Mission Data

## Repository Structure

```text
exoplanet-finder-1d-cnn/
│
├── assets/
│   └── exoplanet_1dcnn_architecture.png
│
├── exoplanet_finder_1d_cnn.ipynb
├── README.md
└── requirements.txt
```

## Running the Project

The notebook was developed in Google Colab.

1. Clone this repository.
2. Open the notebook in Google Colab or Jupyter Notebook.
3. Obtain the required Kepler catalogue and light-curve data.
4. Update the data paths to point to your local or Google Drive dataset.
5. Install the required dependencies.
6. Execute the notebook cells in order.

**Note:** The original astronomical data files are not included in this repository. They should be obtained separately from the relevant NASA data sources.

## Evaluation

The project explores the performance of the 1D CNN against a Random Forest baseline.

Evaluation focuses on:

- Accuracy
- Precision
- Recall
- F1-score
- Precision-Recall AUC
- ROC-AUC

Threshold selection and model evaluation should be performed using the appropriate validation and held-out datasets.

## Key Learning Outcomes

- Working with astronomical time-series data.
- Light-curve preprocessing and phase folding.
- Designing 1D CNN architectures for sequential data.
- Combining deep learning representations with tabular features.
- Preventing host-level data leakage through group-aware splitting.
- Comparing deep learning models with traditional machine learning baselines.

## Acknowledgements

Data used in this project originates from the NASA Kepler Mission and its publicly available astronomical catalogues.

---

**Project:** Exoplanet Finder using 1D CNNs  
**Domain:** Deep Learning | Time-Series Classification | Astronomy

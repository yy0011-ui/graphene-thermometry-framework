# Respiratory Pattern Classification and Few-Shot Transfer Learning

This repository provides the code for two neural network-based models applied to physiological signal analysis: **(1) 1D-CNN & SVM for respiratory pattern classification** and **(2) few-shot transfer learning with frozen MLP backbone for temperature prediction**.

## Repository Structure

```
.
├── breath_class.ipynb    # Respiratory pattern classification (1D-CNN + SVM)
├── few-shot.ipynb        # Few-shot transfer learning (frozen MLP backbone + Ridge head)
├── motion_transformer.csv # Dataset for breath classification (not included)
├── R1-R8_2.csv            # Dataset for transfer learning (not included)
└── README.md
```

## 1. Breath Classification (`breath_class.ipynb`)

Classifies respiratory motion signals into five patterns using a 1D convolutional neural network (1D-CNN) and a support vector machine (SVM).

### Classes
- **NRM** — Normal breathing
- **AP** — Apnea
- **HV** — Hyperventilation
- **BR** — Bradypnea
- **KS** — Kussmaul breathing

### Pipeline
1. **Sliding window segmentation** (window size = 70, step size = 10) on time-series data from `motion_transformer.csv`.
2. **Feature extraction** — Peak, frequency, period, rate, skewness, and kurtosis are computed per window.
3. **1D-CNN model** — Two convolutional layers (32 and 64 filters, kernel size 5) with max-pooling and dropout, followed by a dense classifier with softmax output. Z-score normalization is applied per window.
4. **SVM baseline** — Poly-kernel SVM trained on the statistical features for comparison.
5. **Evaluation** — Confusion matrices, multi-class ROC curves (macro-average), training accuracy/loss curves.

### Key Hyperparameters
| Parameter | Value |
|-----------|-------|
| Window size | 70 |
| Step size | 10 |
| Conv1D filters | 32 → 64 |
| Kernel size | 5 |
| Dropout rate | 0.3 |
| Optimizer | Adam |
| Epochs | 50 |
| Batch size | 32 |
| Train/test split | 60/40 (stratified) |

## 2. Few-Shot Transfer Learning (`few-shot.ipynb`)

Predicts temperature from sparse sensor data using a transfer learning approach with a frozen MLP backbone and Ridge regression head.

### Pipeline
1. **Source domain pre-training** — An MLP regressor (128→64→32) is trained on features R1–R4 from `R1-R8_2.csv` to predict temperature T.
2. **Few-shot target sampling** — From features R5–R8, samples are drawn every 10 °C (max 10 per temperature bin, T ≤ 100 °C).
3. **Frozen backbone transfer** — The last hidden layer of the source MLP extracts features for the target domain. A Ridge regression head (RidgeCV) is trained on these frozen features.
4. **Evaluation** — RMSE, R², scatter plots with KDE marginal distributions, and bar charts comparing RMSE across four feature groups (A/B/C/D).

### Key Hyperparameters
| Parameter | Value |
|-----------|-------|
| MLP hidden layers | 128 → 64 → 32 |
| Activation | ReLU |
| Alpha (regularization) | 1e-4 |
| Learning rate | 0.001 |
| Max iterations | 1000 |
| Ridge alphas | [1e-4, 1e-3, 0.01, 0.1, 1.0] |
| Few-shot samples per bin | ≤ 10 |

## Dependencies

```
numpy
pandas
matplotlib
seaborn
scipy
scikit-learn
tensorflow>=2.0
```

Install with:

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn tensorflow
```

## Data Format

### `motion_transformer.csv`
A CSV file where each column corresponds to a respiratory class (NRM, AP, HV, BR, KS). Each column contains a time series of motion sensor readings.

### `R1-R8_2.csv`
A CSV file with columns R1–R8 (sensor response features) and T (temperature target).

> **Note:** The datasets are not included in this repository. Please contact the corresponding author for access.

## Usage

1. Place the data files (`motion_transformer.csv` and `R1-R8_2.csv`) in the same directory as the notebooks.
2. Run the notebooks sequentially:
   - `breath_class.ipynb` — for respiratory pattern classification
   - `few-shot.ipynb` — for few-shot transfer learning on temperature prediction

## Citation

If you use this code in your research, please cite the corresponding paper.


# Robust Machine Learning for Semiconductor Wafer Defect Pattern Classification

## Research Report

[Read the Full Technical Report (PDF)](docs/WaferSense-ML_Independent_Technical_Report_Final.pdf)

## Project Overview

This independent research project investigates how machine learning can classify semiconductor wafer defect patterns and how classification performance changes under simulated inspection noise.

Using the WM-811K wafer map dataset, I developed four mathematical features to describe the spatial distribution of defective dies and trained a Random Forest classifier to recognize different defect patterns.

## Dataset

- Dataset: WM-811K
- Original dataset: 811,457 wafer maps
- Selected dataset: 15,722 wafer maps
- Training samples: 12,638
- Testing samples: 3,084

Four defect patterns were selected:

| Defect Type | Samples |
|---|---:|
| Center | 4,294 |
| Donut | 555 |
| Edge-Ring | 9,680 |
| Scratch | 1,193 |

Dataset source: [WM-811K on Kaggle](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)

## Feature Engineering

Four handcrafted features were developed:

- **Defect Rate:** Percentage of defective dies.
- **Normalized Distance:** Average defect distance from the wafer center, normalized by the wafer radius.
- **Standard Deviation:** Variation in normalized defect distances.
- **Defect Linearity:** Degree to which defects follow a linear spatial pattern, calculated using covariance matrix eigenvalues.

## Methodology

1. Load and clean the wafer map dataset.
2. Extract four numerical features from each wafer.
3. Split the dataset by production lot to prevent lot-level overlap between training and testing sets.
4. Train a majority-class baseline and a Random Forest classifier.
5. Evaluate classification performance.
6. Simulate inspection noise and conduct repeated robustness experiments.

The Random Forest model uses 100 decision trees and balanced class weights.

## Model Performance

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Majority-Class Baseline | 62.81% | 0.1929 |
| Random Forest | 95.46% | 0.8860 |

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

### Feature Importance

![Feature Importance](results/feature_importance.png)

Normalized defect distance and the standard deviation of defect distances received the highest feature importance scores in the trained model.

## Robustness Analysis

Inspection noise was simulated by randomly flipping valid die states between normal and defective while preserving the wafer background.

Experiments were conducted using three random seeds: 42, 43, and 44.

| Noise Level | Mean Accuracy | Mean Macro F1 |
|---|---:|---:|
| 0% | 95.46% | 0.8860 |
| 1% | 95.49% | 0.8876 |
| 5% | 90.95% | 0.8254 |
| 10% | 89.00% | 0.7600 |
| 15% | 83.57% | 0.6567 |

![Robustness Analysis](results/robustness_errorbar.png)

The results demonstrate an overall decline in classification performance as the simulated inspection noise increases.

Error bars represent the standard deviation across the three noise simulation runs.

## Project Structure

| File | Description |
|---|---|
| docs/ | Full independent technical research report |
| features.py | Mathematical feature extraction |
| loader.py | Dataset loading and preprocessing |
| train.py | Data splitting and model training |
| evaluate.py | Model evaluation and visualization |
| robustness.py | Noise simulation and robustness analysis |
| main.py | Complete experimental pipeline |
| test/ | Automated unit tests |
| results/ | Experimental summaries and visualizations |
| requirements.txt | Python package dependencies |

## Installation and Usage

Python version used: 3.12.10

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the automated tests:

```bash
python -m pytest test -v
```

Run the complete research pipeline:

```bash
python main.py
```

The dataset is downloaded automatically through KaggleHub. Experimental outputs are saved in the results directory.

## Reproducibility

All 19 automated unit tests passed.

The experimental results were reproduced across Google Colab and a local Windows development environment after aligning the major library versions:

- NumPy 2.4.6
- Pandas 2.2.3
- scikit-learn 1.6.1

## Limitations and Future Work

- Only four defect pattern classes were investigated.
- Evaluation was based on a single lot-based train-test split.
- Simulated random noise may not fully represent real industrial inspection errors.
- Future work could explore additional defect classes, spatial features, group-based cross-validation, and deep learning approaches.

## Technologies

Python, NumPy, Pandas, scikit-learn, Matplotlib, KaggleHub, Pytest, Google Colab, and PyCharm.

## References

Wu, M.-J., Jang, J.-S. R., & Chen, J.-L. (2015).
Wafer Map Failure Pattern Recognition and Similarity Ranking
for Large-Scale Data Sets.
IEEE Transactions on Semiconductor Manufacturing, 28(1), 1–12.

https://doi.org/10.1109/TSM.2014.2364237


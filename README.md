# ML-4: Model Evaluation and Performance Analysis

## Project Overview
This project evaluates and compares two machine learning classification models using a real-world imbalanced credit card default dataset. It demonstrates why accuracy alone is not sufficient for evaluating classification performance.

The project includes:
- Stratified train-test splitting
- 5-fold stratified cross-validation
- Confusion matrix analysis
- ROC curve and ROC-AUC
- Precision-Recall curve and Average Precision
- Comparison of Logistic Regression and Random Forest
- Deployment considerations for imbalanced classification

## Dataset
**Default of Credit Card Clients Dataset** — UCI Machine Learning Repository.

- Total records: 30,000
- Total columns: 25
- Input features used: 23
- Missing values: 0
- Target: `default payment next month`

### Class Distribution

| Class | Meaning | Records | Percentage |
|---|---|---:|---:|
| 0 | No default | 23,364 | 77.88% |
| 1 | Default | 6,636 | 22.12% |

The dataset is imbalanced, making precision, recall, F1-score, ROC-AUC, and Average Precision important evaluation metrics.

## Models Evaluated

1. **Logistic Regression** — used as a baseline classification model with feature scaling.
2. **Random Forest Classifier** — an ensemble model that combines multiple decision trees.

Both models use `class_weight="balanced"` to account for class imbalance.

## Evaluation Methodology

- 80:20 stratified train-test split.
- 5-fold Stratified Cross-Validation.
- Cross-validation metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC, and Average Precision.
- Confusion matrices to analyze true and false predictions.
- ROC and Precision-Recall curves to compare classification performance.

## Key Results

### Cross-Validation Results

Refer to [model_comparison.md](model_comparison.md) for the complete comparison table and detailed analysis.

### Holdout Test Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| ROC-AUC | 0.708 | 0.759 |
| Average Precision | 0.490 | 0.529 |

### Confusion Matrix Results

| Model | True Negatives | False Positives | False Negatives | True Positives |
|---|---:|---:|---:|---:|
| Logistic Regression | 3255 | 1418 | 504 | 823 |
| Random Forest | 4153 | 520 | 679 | 648 |

Random Forest produces fewer false positives and achieves stronger ROC-AUC and Average Precision. Logistic Regression identifies more actual defaulters, giving it higher recall.

## Why Accuracy Alone Is Misleading

The majority class represents 77.88% of the dataset. A model that predicts every customer as non-default would achieve 77.88% accuracy while detecting none of the actual defaulters.

Therefore, accuracy alone cannot establish whether a model is useful for this problem.

## Precision-Recall vs ROC

The Precision-Recall curve focuses on positive-class precision and recall. It is particularly informative when the positive class is relatively rare or when identifying positive cases is the main objective.

ROC-AUC provides a broader view of the trade-off between true positive rate and false positive rate.

## Deployment Decision

Random Forest is the stronger overall candidate based on its ROC-AUC, Average Precision, precision, and F1-score. However, Logistic Regression has higher recall and identifies more actual defaulters.

Before deployment, the classification threshold should be tuned using validation data according to the business cost of false negatives and false positives. Model performance should also be monitored after deployment.

## Project Structure

```text
ML-4-Model-Evaluation/
│
├── dataset/
│   └── default of credit card clients.xls
│
├── outputs/
│   ├── confusion_matrices.png
│   ├── precision_recall_curve.png
│   └── roc_curve.png
│
├── inspect_data.py
├── preprocessing.py
├── model_evaluation.py
├── evaluation_plots.py
├── model_comparison.md
├── requirements.txt
└── README.md
```

## How to Run

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Place the dataset file inside the `dataset/` folder.
5. Run the scripts:

```bash
python inspect_data.py
python preprocessing.py
python model_evaluation.py
python evaluation_plots.py
```

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

## Conclusion

This project demonstrates a practical model evaluation workflow for imbalanced classification. It highlights the importance of using multiple evaluation metrics, cross-validation, confusion matrices, ROC curves, and Precision-Recall analysis instead of relying only on accuracy.
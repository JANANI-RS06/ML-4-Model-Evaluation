# Model Evaluation and Comparison Report

## 1. Project Overview

This project evaluates machine learning classification models for predicting credit card payment defaults using the Default of Credit Card Clients dataset.

The main objective is to compare Logistic Regression and Random Forest using multiple evaluation metrics and identify a suitable model for credit-risk prediction.

## 2. Dataset Description

- Total records: 30,000
- Total columns: 25
- Input features used: 23
- Missing values: 0
- Training records: 24,000 (80%)
- Testing records: 6,000 (20%)

### Class Distribution

- Non-default (0): 23,364 (77.88%)
- Default (1): 6,636 (22.12%)

The dataset is imbalanced, so accuracy alone is insufficient for evaluating model performance.

## 3. Models Evaluated

### Logistic Regression

A linear classification algorithm used as a baseline model. StandardScaler was applied through a pipeline, and class weighting was used to account for class imbalance.

### Random Forest

An ensemble learning algorithm that combines multiple decision trees to improve classification performance. Class weighting was used to account for class imbalance.

## 4. Cross-Validation Results

Stratified 5-fold cross-validation was performed using only the training dataset (80%). The test dataset (20%) was kept separate for final model evaluation.

The results below show the mean and standard deviation across five folds.

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.6916 ± 0.0105 | 0.8022 ± 0.0033 |
| Precision | 0.3833 ± 0.0119 | 0.5600 ± 0.0085 |
| Recall | 0.6457 ± 0.0160 | 0.4952 ± 0.0090 |
| F1-score | 0.4809 ± 0.0124 | 0.5256 ± 0.0083 |
| ROC-AUC | 0.7265 ± 0.0108 | 0.7695 ± 0.0062 |
| Average Precision | 0.5039 ± 0.0121 | 0.5329 ± 0.0109 |

### Cross-Validation Analysis

Random Forest achieved better accuracy, precision, F1-score, ROC-AUC and Average Precision.

Logistic Regression achieved higher recall, indicating that it identified a greater proportion of actual defaulters.

Random Forest also showed lower standard deviation in accuracy across the five folds, indicating more consistent accuracy performance.

## 5. Confusion Matrix Analysis

The following confusion matrices were obtained using the separate 20% test dataset.

### Logistic Regression

- True Negatives: 3,255
- False Positives: 1,418
- False Negatives: 504
- True Positives: 823

### Random Forest

- True Negatives: 4,153
- False Positives: 520
- False Negatives: 679
- True Positives: 648

### Interpretation

Logistic Regression identified more actual defaulters, resulting in fewer false negatives.

Random Forest produced fewer false positives, meaning fewer non-default customers were incorrectly classified as defaulters.

## 6. ROC Curve Analysis

The test-set ROC-AUC scores were:

- Logistic Regression: 0.708
- Random Forest: 0.759

Random Forest demonstrated better discrimination between default and non-default customers.

A higher ROC-AUC indicates better ability to distinguish between the two classes across different classification thresholds.

## 7. Precision-Recall Curve Analysis

The test-set Average Precision scores were:

- Logistic Regression: 0.490
- Random Forest: 0.529

Random Forest achieved better Average Precision.

Precision-Recall analysis is particularly useful for imbalanced datasets because it focuses on the positive class. It helps evaluate the trade-off between identifying actual defaulters and avoiding false alarms.

The positive-class baseline precision is approximately 22.12%, corresponding to the proportion of defaulters in the dataset.

## 8. Why Accuracy Alone Is Misleading

The dataset contains 77.88% non-default customers and only 22.12% default customers.

A classifier predicting every customer as a non-defaulter could achieve 77.88% accuracy while failing to identify any actual defaulters.

Therefore, accuracy alone does not provide a complete picture of model performance.

Precision, recall, F1-score, ROC-AUC and Average Precision provide additional information about classification performance.

## 9. Model Comparison and Deployment Decision

Random Forest is the stronger overall candidate based on its cross-validation results and test-set ROC-AUC and Average Precision scores.

However, Logistic Regression achieved higher recall and identified more actual defaulters in the test set.

For credit-risk applications, missing an actual defaulter may have a significant financial cost. Therefore, the final deployment decision should consider the relative costs of false negatives and false positives.

Before deployment, probability thresholds should be tuned using validation data. The selected model should also undergo further testing and performance monitoring.

## 10. Conclusion

This project demonstrated the importance of evaluating classification models using multiple metrics, particularly when working with imbalanced datasets.

Random Forest achieved stronger overall performance across most evaluation metrics, while Logistic Regression provided higher recall.

The project highlights why model selection should consider application requirements, classification errors and business objectives rather than relying on accuracy alone.

## 11. Tools and Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Stratified K-Fold Cross-Validation

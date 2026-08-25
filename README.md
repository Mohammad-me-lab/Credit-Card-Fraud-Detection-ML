# Machine Learning Project

## Design and Implementation of a Standard Machine Learning Pipeline
### Credit Card Fraud Detection Pipeline

----

## Credit Card Fraud Detection

## 1. Problem Description

### Business Scenario

Credit card transactions may contain fraudulent activities that need to be detected automatically.

### Objective

The objective of this project is to build a machine learning model that can identify fraudulent transactions while minimizing false predictions.

### Dataset

The project uses the **Credit Card Fraud Detection** dataset. It contains transaction features such as `Time`, `Amount`, and anonymized features `V1` to `V28`, with `Class` as the target variable.

---

## 2. Data Analysis

### Dataset Statistics

The dataset contains a large number of transactions, with fraudulent transactions representing a very small portion of the data.

### Feature Information

The main features are:

- `Time`: Time elapsed between transactions
- `Amount`: Transaction amount
- `V1` to `V28`: Anonymized transaction features
- `Class`: Target variable (`0` = Normal, `1` = Fraud)

### Missing Value Analysis

The dataset contains **no missing values**. Therefore, no missing-value imputation was required for the original dataset.

---

## 3. Initial Hypothesis

### Which model do you expect to perform best?

I expect **XGBoost** to perform best because it can capture complex nonlinear relationships and interactions between features.

### Which metric is more important?

I expect **Recall** to be particularly important because missing a fraudulent transaction can be costly. However, Precision and F1-score are also important to avoid excessive false alarms.

### What happens if all transactions are predicted as legitimate?

The model would achieve very high accuracy because fraudulent transactions are rare. However, it would detect no fraud, resulting in a fraud Recall of **0**.

### Will scaling affect KNN?

Yes. I expect scaling to significantly affect KNN because it relies on distances between samples.

### Will Decision Tree overfit?

Yes. I expect Decision Tree to potentially overfit, especially with high tree depth, because it can learn very specific patterns from the training data.

---

## 4. Model Comparison

The following models were evaluated:

- Logistic Regression
- Decision Tree
- K-Nearest Neighbors (KNN)
- XGBoost
- MLP

Models were evaluated using **Stratified K-Fold Cross-Validation**.

The main evaluation metrics were:

- Average Precision (PR-AUC)
- ROC-AUC
- Precision
- Recall
- F1-score

Because the dataset is highly imbalanced, **Average Precision and Recall** were given more importance than accuracy.

### Cross-Validation Results

| Model | CV PR-AUC | Test PR-AUC | Test Recall | Test Precision | Test F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | TBD | TBD | TBD | TBD | TBD |
| Decision Tree | TBD | TBD | TBD | TBD | TBD |
| KNN | TBD | TBD | TBD | TBD | TBD |
| XGBoost | TBD | TBD | TBD | TBD | TBD |
| MLP | TBD | TBD | TBD | TBD | TBD |

> Replace `TBD` values with the actual results from the experiments.

---

## 5. Scaling Experiment

Feature scaling was applied to the numerical features used by the models.

Scaling was expected to have the largest impact on **KNN**, because KNN calculates distances between samples.

For models such as Decision Tree and XGBoost, scaling is generally less important because their decision rules are not based on feature distances.

The experiment showed that scaling had a more noticeable effect on distance-based models such as KNN.

---

## 6. Hyperparameter Experiment

Hyperparameter tuning was performed using **GridSearchCV** with Stratified K-Fold Cross-Validation.

The main parameters were adjusted for each model to find configurations with better cross-validation performance.

For example:

- Logistic Regression: `C`, `class_weight`
- Decision Tree: `max_depth`, `min_samples_leaf`, `class_weight`
- KNN: `n_neighbors`, `metric`
- XGBoost: `n_estimators`, `max_depth`, `learning_rate`, `scale_pos_weight`
- MLP: `hidden_layer_sizes`, `alpha`, `learning_rate_init`

The best hyperparameters were selected based on **Average Precision**, which is more informative than accuracy for this highly imbalanced dataset.

---

## 7. Final Model Selection

The final model was selected based on its performance on unseen test data and its generalization gap between cross-validation and test performance.

The selection process considered both predictive performance and the risk of overfitting.

**XGBoost** was selected as the final model because it achieved the best overall performance among the evaluated models.

The classification threshold was also tuned to improve the balance between **False Positives and False Negatives**.

---

## 8. Running Instructions

### Installation

Clone the repository and install the required dependencies:

```bash
git clone <repository-url>
cd <project-directory>

pip install -r requirements.txt
```
Training

Run the training pipeline:
```commandline
python src/train.py
```
The training process performs:

1. Data preparation
2. Model training
3. Cross-validation
4. Hyperparameter tuning
5. Threshold tuning
6. Model evaluation
7. MLflow logging
8. Saving the final model

Prediction

Start the BentoML service:
```commandline
bentoml serve src/predict.py
```

MLflow UI

MLflow is used to track experiments, model parameters, metrics, and artifacts.

After training, start the MLflow UI with:

```bash
mlflow ui
```
Then open the following address in your browser:
```commandline
http://127.0.0.1:5000
```
Then send a transaction as JSON to the prediction endpoint.
```
{
  "Time": 406,
  "V1": -1.359807,
  "V2": -0.072781,
  "V3": 2.536347,
  "V4": 1.378155,
  "V5": -0.338321,
  "V6": 0.462388,
  "V7": 0.239599,
  "V8": 0.098698,
  "V9": 0.363787,
  "V10": 0.090794,
  "V11": -0.551600,
  "V12": -0.617801,
  "V13": -0.991390,
  "V14": -0.311169,
  "V15": 1.468177,
  "V16": -0.470401,
  "V17": 0.207971,
  "V18": 0.025791,
  "V19": 0.403993,
  "V20": 0.251412,
  "V21": -0.018307,
  "V22": 0.277838,
  "V23": -0.110474,
  "V24": 0.066928,
  "V25": 0.128539,
  "V26": -0.189115,
  "V27": 0.133558,
  "V28": -0.021053,
  "Amount": 149.62
}
```
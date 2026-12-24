# Credit Default Risk Modeling

## Project Overview

This project develops and evaluates machine learning models to predict credit card default payments. The objective is to identify customers who are likely to default on their next month's payment based on demographic information, credit limits, repayment history, bill statements, and previous payment amounts.

The project follows an end-to-end machine learning workflow, including exploratory data analysis, data preparation, model training, hyperparameter tuning, model evaluation, and model interpretation.

## Dataset

The project uses the [Default of Credit Card Clients dataset](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) from the UC Irvine Machine Learning Repository.

The dataset contains 30,000 customer records and 25 columns, including the customer identifier and target variable. After removing the identifier and target, 23 predictive features remain.

The dataset includes:
- **Demographic information:** age, education, sex, and marital status.
- **Credit information:** credit limit.
- **Repayment history:** monthly payment status variables (`PAY_0` to `PAY_6`).
- **Bill statements:** monthly bill amounts (`BILL_AMT1` to `BILL_AMT6`).
- **Previous payments:** monthly payment amounts (`PAY_AMT1` to `PAY_AMT6`).

The target variable is `default payment next month`, indicating whether the customer defaulted on the following month's payment.

The target distribution is imbalanced:
- 77.88% non-default customers.
- 22.12% default customers.

The original dataset is not included in this repository. See the [Data Setup](#data-setup) section for instructions.

## Project Workflow

The project is organized into five Jupyter notebooks:

| Notebook | Description |
|---|---|
| `01_exploratory_data_analysis.ipynb` | Data inspection, exploratory analysis, visualizations, and identification of relevant patterns. |
| `02_data_preparation.ipynb` | Data cleaning, stratified train/validation/test split, and preprocessing pipeline. |
| `03_model_training.ipynb` | Training and evaluation of baseline classification models. |
| `04_hyperparameter_tuning.ipynb` | Hyperparameter optimization using GridSearchCV and cross-validation. |
| `05_model_evaluation_selection.ipynb` | Model comparison, final model selection, test evaluation, and model interpretation. |

### Data Preparation

The dataset is divided into three subsets using stratified sampling:

- Training: 70%
- Validation: 20%
- Test: 10%

The preprocessing pipeline is fitted using the training data and subsequently applied to the other subsets.

### Model Training

Four classification algorithms are trained:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting

Baseline models are trained using the preprocessed training data.

### Hyperparameter Tuning

GridSearchCV with 5-fold StratifiedKFold cross-validation is used to optimize the hyperparameters of each classifier.

PR-AUC is used as the optimization metric due to the imbalance in the target variable.

Both baseline and tuned models are retained for subsequent comparison.

### Model Evaluation and Selection

The eight models (four baseline and four tuned) are compared using the validation set.

The following metrics are considered:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC

#### Validation Results

| Model | Version | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | Baseline | 0.8163 | 0.6600 | 0.3497 | 0.4571 | 0.7827 | **0.5556** |
| Gradient Boosting | Tuned | 0.8165 | 0.6587 | 0.3534 | 0.4600 | 0.7823 | 0.5553 |
| Random Forest | Tuned | 0.8162 | 0.6687 | 0.3346 | 0.4460 | 0.7742 | 0.5497 |
| Logistic Regression | Baseline | 0.8185 | 0.6735 | 0.3482 | 0.4590 | 0.7653 | 0.5274 |
| Logistic Regression | Tuned | 0.8185 | 0.6735 | 0.3482 | 0.4590 | 0.7653 | 0.5274 |
| Random Forest | Baseline | 0.8150 | 0.6426 | 0.3685 | **0.4684** | 0.7601 | 0.5240 |
| Decision Tree | Tuned | 0.8153 | 0.6603 | 0.3399 | 0.4488 | 0.7283 | 0.5164 |
| Decision Tree | Baseline | 0.7227 | 0.3790 | 0.3979 | 0.3882 | 0.6067 | 0.4549 |

#### Model Selection

The Gradient Boosting Baseline achieved the highest PR-AUC (0.5556) among the eight evaluated models on the validation set. Therefore, it was selected as the final model.

Although Random Forest Baseline achieved the highest F1-score (0.4684), Gradient Boosting Baseline provided the best overall ranking performance according to PR-AUC, which was the metric used for hyperparameter optimization.

#### Final Test Performance

After model selection, the Gradient Boosting Baseline was evaluated on the test set to assess its performance on unseen data.

| Metric | Score |
|---|---:|
| Accuracy | 0.8140 |
| Precision | 0.6489 |
| Recall | 0.3479 |
| F1-score | 0.4529 |
| ROC-AUC | 0.7769 |
| PR-AUC | 0.5552 |

All eight models were also evaluated on the test set for supplementary comparison. However, these results were not used to change the model selection, which was based exclusively on validation performance.

### Model Interpretation

Three approaches are used to interpret the selected Gradient Boosting model:

- **Feature Importance:** evaluates the importance assigned internally by the Gradient Boosting model.
- **Permutation Importance:** measures the decrease in PR-AUC when individual features are randomly permuted.
- **SHAP:** analyzes the contribution of individual features to the model's predictions.

All three approaches identify the one-hot encoded `PAY_0` category 2 feature as particularly influential in the model's predictions.

## Results and Visualizations

### Exploratory Data Analysis

**Correlation Matrix**

![Correlation Matrix](reports/figures/correlation_matrix.png)

### Model Interpretation

**Feature Importance**

![Feature Importance](reports/figures/top_15_feature_importances_gradient_boosting_baseline.png)

**Permutation Feature Importance**

![Permutation Feature Importance](reports/figures/permutation_importance_gradient_boosting_baseline.png)

**SHAP Summary Plot**

![SHAP Summary Plot](reports/figures/shap_summary_gradient_boosting_baseline.png)

## Repository Structure

```text
credit-default-risk-modeling/
│
├── data/
│   ├── raw/                 # Original dataset (not tracked)
│   └── processed/           # Preprocessing artifacts (not tracked)
│
├── models/
│   ├── baseline/            # Baseline models (not tracked)
│   └── tuned/               # Tuned models (not tracked)
│
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_hyperparameter_tuning.ipynb
│   └── 05_model_evaluation_selection.ipynb
│
├── reports/
│   └── figures/             # Generated figures and visualizations
│
├── src/
│   └── evaluation.py        # Model evaluation functions
│
├── .gitignore
├── main.py
├── requirements.txt
└── README.md
```

## Getting Started

### Requirements

- Python
- pip
- Jupyter Notebook or JupyterLab

### Installation

1. Clone the repository:

```bash
git clone https://github.com/JorgeGarzaAbdala/credit-default-risk-modeling.git
cd credit-default-risk-modeling
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

3. Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

4. Launch JupyterLab:

```bash
jupyter lab
```

## Data Setup

The original dataset must be downloaded separately from the [UC Irvine Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients).

Place the Excel file in the following location:

```text
data/
└── raw/
    └── default of credit card clients.xls
```

The `data/processed/` and `models/` directories contain generated artifacts and are excluded from version control. These artifacts must be generated by executing the corresponding notebooks.

## Reproducibility

The notebooks use a fixed random seed (`42`) for data splitting and model training where applicable.

For the complete workflow, execute the notebooks in numerical order, from exploratory data analysis through model evaluation and selection.

## Acknowledgments

Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H.

## AI Usage Disclosure

AI tools were used exclusively to assist with the writing and editing of this project's documentation. All other aspects of the project, including data preparation, exploratory data analysis, implementation, model development, experimentation, evaluation, and interpretation of results, were carried out by the author without AI-generated contributions.


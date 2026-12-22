# Credit Card Behaviour Score Prediction Using Classification and Risk-Based Techniques

<p align="center">
  <b>Machine Learning | Credit Risk Analytics | Classification | Explainable AI</b>
</p>

## 1. Project Overview

Credit card defaults represent a significant financial risk for lending institutions. Identifying customers who are likely to default before the actual event can help financial institutions make more informed credit-risk decisions.

This project focuses on predicting whether a credit card customer will default on their payment in the following month using historical financial information, repayment patterns and behavioural indicators.

I developed a binary classification pipeline, experimented with different techniques to handle class imbalance, engineered financial behaviour features, compared multiple classification algorithms and used SHAP to interpret model predictions.

A key focus was optimizing the classification threshold using the **F2-score**, prioritizing the identification of potential defaulters over overall accuracy.

**Key Highlights**

- Approximately 19% default rate in the training dataset.
- 5 classification algorithms evaluated.
- Random undersampling explored for handling class imbalance.
- XGBoost selected with an F2-score of 0.6534 in the final model comparison.
- ROC-AUC of 0.7584 at the default classification threshold.
- F2-score improved to 0.8359 at the exploratory optimized threshold of 0.192.

---

## 2. Problem Statement

Traditional credit assessment may not fully capture changes in a customer's financial behaviour.

The objective was to build a classification model that predicts `next_month_default` based on:

- Customer demographics.
- Credit limit.
- Historical payment status.
- Monthly bill amounts.
- Monthly repayment amounts.
- Derived financial behaviour indicators.

The problem was approached as a binary classification task:

| Target | Description |
|---|---|
| 0 | No default next month |
| 1 | Default next month |

### Business Objective

Identify potentially high-risk customers early enough to support proactive risk management, targeted repayment reminders and appropriate credit-control decisions.

---

## 3. Dataset Description

The project uses two datasets:

| Dataset | Records | Columns | Purpose |
|---|---:|---:|---|
| Training Dataset | 25,247 | 27 | Model development and evaluation |
| Validation Dataset | 5,016 | 26 | Generating default-risk predictions |

The training dataset contained 126 missing values in the `age` column. These records were removed, leaving 25,121 observations for subsequent analysis.

### Feature Categories

**Demographic Information**
- Age
- Sex
- Education
- Marital status

**Credit Information**
- Credit limit (`LIMIT_BAL`)

**Payment History**
- Monthly payment status (`pay_0`, `pay_2` to `pay_6`)

**Billing Information**
- Monthly bill amounts (`Bill_amt1` to `Bill_amt6`)

**Repayment Information**
- Monthly payment amounts (`pay_amt1` to `pay_amt6`)

**Target Variable**
- `next_month_default`

### Class Distribution

The training dataset exhibited class imbalance:

- Non-defaulters: approximately 81%
- Defaulters: approximately 19%

This imbalance made accuracy alone an insufficient evaluation metric.

---

## 4. Exploratory Data Analysis (EDA)

Exploratory analysis was performed to identify financial and behavioural patterns associated with credit default.

### Key Findings

**1. Payment Delinquency**

Customers who defaulted tended to exhibit higher payment-status values, indicating more frequent or severe payment delays.

Recent payment status (`pay_0`) showed the strongest correlation with the default target, approximately 0.32.

**2. Credit Utilization**

Defaulters exhibited higher median credit utilization.

High utilization can indicate greater dependence on available credit and potential financial stress.

**3. Delinquency Streaks**

Customers who eventually defaulted generally showed longer consecutive delinquency streaks.

The median delinquency streak among defaulters was approximately three months, compared with zero to one month for non-defaulters.

**4. Repayment Consistency**

Defaulters generally showed higher variability in repayment ratios.

This suggests that inconsistent repayment behaviour may provide additional insight into financial instability.

**5. Bill Amount Distribution**

Bill amounts were highly right-skewed, with a relatively small proportion of customers carrying large outstanding balances.

**6. Correlation Analysis**

Payment-delay indicators demonstrated stronger positive relationships with default than payment amounts alone.

### Financial Insight

Default risk is not determined by a single late payment or demographic characteristic. It is more meaningfully captured through patterns of delayed payments, credit utilization and repayment behaviour.

---

## 5. Feature Engineering

Feature engineering was an important part of the modelling pipeline.

Instead of relying exclusively on raw financial attributes, additional indicators were created to capture customer repayment behaviour.

| Engineered Feature | Description |
|---|---|
| `avg_bill` | Average monthly bill amount |
| `avg_payment` | Average monthly payment amount |
| `pay_to_bill_ratio` | Average repayment-to-bill ratio |
| `max_delay` | Maximum observed payment delay status |
| `num_late_months` | Number of months with delayed payments |
| `num_no_credit_months` | Number of months with zero bill amounts |
| `payment_trend` | Trend in monthly repayment amounts |
| `log_avg_bill` | Log-transformed average bill |
| `log_avg_payment` | Log-transformed average payment |
| `bill_limit_ratio` | Average bill relative to credit limit |
| `log_bill_limit_ratio` | Log-transformed bill-to-limit ratio |
| `delinquency_streak` | Maximum consecutive delinquency streak |
| `repayment_consistency` | Variability in monthly repayment ratios |

These features were designed to capture repayment consistency, credit stress and recurring delinquency patterns.

---

## 6. Handling Class Imbalance

Several approaches were investigated to address the minority-class distribution.

A Random Forest classifier was initially used to compare different imbalance-handling techniques.

### Experimental Comparison

| Approach | F2 Score |
|---|---:|
| Baseline (No Handling) | 0.3521 |
| Class Weight Balancing | 0.3303 |
| SMOTE Oversampling | 0.4563 |
| Random Undersampling | 0.5651 |

Random undersampling provided the strongest F2-score in this preliminary experiment.

It reduced the dominance of the majority class and improved the model's ability to identify minority-class observations.

---

## 7. Model Development and Selection

Five classification algorithms were trained and evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. XGBoost
5. LightGBM

GridSearchCV with five-fold cross-validation was used for hyperparameter exploration in the tree-based models.

The models were compared using precision, recall, F1-score and F2-score.

### Model Comparison — Random Undersampling Experiment

| Model | F2 Score |
|---|---:|
| Logistic Regression | 0.6423 |
| Decision Tree | 0.6252 |
| Random Forest | 0.6436 |
| XGBoost | **0.6534** |
| LightGBM | 0.6473 |

XGBoost achieved the highest F2-score in this comparison and was selected for further evaluation.

### Model Observations

- **Logistic Regression:** Provided an interpretable baseline but had limitations in capturing complex non-linear relationships.
- **Decision Tree:** Offered intuitive decision rules but did not achieve the strongest generalization performance.
- **Random Forest:** Provided stable predictions and captured non-linear relationships.
- **XGBoost:** Achieved the strongest F2-score in the selected comparison.
- **LightGBM:** Delivered competitive results with a slightly lower F2-score than XGBoost.

---

## 8. Model Evaluation

The final XGBoost model was evaluated using multiple classification metrics.

### Evaluation Metrics at Threshold = 0.5

| Metric | Score |
|---|---:|
| Accuracy | 69.37% |
| Precision | 71.70% |
| Recall | 63.92% |
| F1-Score | 0.6759 |
| F2-Score | 0.6534 |
| ROC-AUC | 0.7584 |

### Confusion Matrix

| | Predicted: No Default | Predicted: Default |
|---|---:|---:|
| Actual: No Default | 573 | 193 |
| Actual: Default | 276 | 489 |

**Interpretation**

- 489 potential defaulters were correctly identified.
- 276 actual defaults were missed.
- 193 non-defaulters were incorrectly flagged as high-risk.
- 573 non-defaulters were correctly classified.

### Why F2-Score?

In credit-risk applications, missing a potential defaulter can have a higher financial cost than incorrectly flagging a reliable customer.

The F2-score gives greater importance to recall than precision:

\[
F_2 = 5 \times \frac{Precision \times Recall}{4 \times Precision + Recall}
\]

Therefore, it was used as an important metric when evaluating the classification threshold.

### ROC-AUC

The ROC-AUC score of 0.7584 indicates that the model has meaningful discriminatory ability in distinguishing between defaulters and non-defaulters.

---

## 9. Classification Threshold Optimization

A default classification threshold of 0.5 is not necessarily optimal for every business problem.

A lower threshold can increase the number of potential defaulters identified, although this generally comes with more false positives.

To explore this trade-off, precision and recall were evaluated across different probability thresholds, and the threshold maximizing F2-score was identified.

### Threshold Comparison

| Metric | Threshold 0.5 | Threshold 0.192 |
|---|---:|---:|
| Accuracy | 69.37% | ~55% |
| Precision | 71.70% | ~52% |
| Recall | 63.92% | ~98% |
| F2-Score | 0.6534 | 0.8359 |

### Key Observation

At the optimized threshold of 0.192:

- Recall increased substantially.
- More potential defaulters were identified.
- Precision decreased because more non-defaulters were flagged.
- The F2-score improved from 0.6534 to 0.8359.

This demonstrates the importance of selecting classification thresholds according to business objectives rather than relying on the default 0.5 cutoff.

---

## 10. Explainable AI — SHAP Analysis

SHAP (SHapley Additive exPlanations) was used to understand the contribution of individual features to model predictions.

A TreeExplainer was applied to the selected XGBoost estimator.

### Important Predictive Features

| Feature | Interpretation |
|---|---|
| `max_delay` | Captures the maximum repayment delay |
| `pay_0` | Represents the most recent payment status |
| `LIMIT_BAL` | Represents the available credit limit |
| `Bill_amt1` | Captures recent outstanding bill amount |
| `avg_payment` | Measures overall repayment behaviour |
| `delinquency_streak` | Captures consecutive delayed-payment patterns |
| `repayment_consistency` | Measures variability in repayment ratios |

### Key Insight

The model relied substantially on payment history and repayment behaviour rather than only demographic attributes.

SHAP provided a useful way to interpret model predictions and communicate the influence of financial indicators to potential business stakeholders.

Feature importance indicates predictive contribution, not necessarily causation.

---

## 11. Business Implications

The model demonstrates how behavioural analytics can support proactive credit-risk management.

Potential applications include:

**Early Risk Identification**

Identify customers exhibiting recurring payment delays, high credit utilization or inconsistent repayment behaviour.

**Credit Limit Review**

Use risk indicators to support periodic reviews of customer credit exposure.

**Targeted Engagement**

Prioritize payment reminders and appropriate customer-support interventions for potentially high-risk customers.

**Portfolio Risk Monitoring**

Use aggregated behavioural indicators to identify emerging risk patterns across a customer portfolio.

**Better Risk Decisions**

Combine predictive scores with business policies and human review rather than treating model predictions as automatic lending decisions.

---

## 12. Technologies Used

| Category | Tools and Libraries |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Gradient Boosting | XGBoost, LightGBM |
| Imbalance Handling | Imbalanced-learn |
| Explainable AI | SHAP |
| Development | Jupyter Notebook |

---

## 13. Project Structure

```text
credit-card-default-risk-prediction/
│
├── README.md
│
├── notebooks/
│   └── credit_card_default_prediction.ipynb
│
├── dataset/
│   ├── train_dataset_final1.csv
│   └── validate_dataset_final.csv
│
├── reports/
│   └── Manan_Loomba_Project_Report.pdf
│
└── requirements.txt
```

---

## 14. How to Run the Project

### Clone the Repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd credit-card-default-risk-prediction
```

### Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost lightgbm shap joblib jupyter
```

### Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the notebook under `notebooks/` and execute the cells sequentially.

Ensure the dataset paths in the notebook point to the `dataset/` directory.

---

## 15. Limitations and Future Improvements

Although the project demonstrates the potential of behavioural credit-risk modelling, several improvements can make the evaluation more robust.

- **Independent threshold validation:** Optimize the classification threshold on a separate validation set and evaluate the selected threshold on an untouched test set.
- **More robust evaluation:** Preserve the original class distribution in the final test set instead of evaluating only on an undersampled holdout.
- **Cost-sensitive optimization:** Incorporate the financial costs of false positives and false negatives into threshold selection.
- **Model calibration:** Evaluate probability calibration before interpreting predicted probabilities as customer default likelihoods.
- **Fairness and explainability:** Investigate feature sensitivity, potential demographic bias and model stability.
- **Further model development:** Explore additional algorithms, feature selection and cross-validation strategies.

---

## 16. Key Learnings

This project reinforced several important lessons:

1. Behavioural feature engineering can reveal useful financial risk indicators that are not immediately apparent from raw data.
2. Class imbalance requires careful consideration, especially when the minority class carries a higher business cost.
3. Accuracy alone can be misleading in risk-based classification.
4. Threshold optimization can substantially alter the trade-off between precision and recall.
5. Explainable AI provides additional transparency when communicating model predictions.
6. Effective credit-risk modelling requires combining predictive performance with business context.

---

## Author

**Manan Loomba**

B.Tech, Chemical Engineering | IIT Roorkee

[Portfolio](https://manan-loomba.vercel.app/) · [GitHub](https://github.com/iitMaan) · [LinkedIn](https://www.linkedin.com/in/mananloomba/)

---

*This is an academic and portfolio-oriented machine learning project. The reported experimental metrics should not be interpreted as evidence of production-level performance or realized financial impact.*
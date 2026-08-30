# Lending Club Credit Risk Analysis

## Overview

This project analyzes **Lending Club loan data** to identify factors associated with credit risk and build a machine learning model for bad-loan classification.

The analysis combines **PySpark, Spark SQL, and Logistic Regression** to move from large-scale data preparation to risk segmentation, model evaluation, and business insights.

The project focuses on a practical credit-risk question:

> **Which borrower and loan characteristics are associated with higher observed bad-loan rates, and how effectively can a classification model identify higher-risk loans?**

---

## Dataset

The analysis uses the Lending Club accepted-loan dataset covering loans issued between **2007 and 2018 Q4**.

* **2,260,701 total loan records**
* Loan performance information from Lending Club
* Borrower financial and credit-history attributes
* Loan characteristics including interest rate, amount, grade, and installment
* Credit indicators including FICO score, DTI, revolving utilization, and account history

For modeling, the dataset was cleaned and reduced to **1,346,671 usable observations**.

---

## Technologies

* **PySpark** — large-scale data processing and transformation
* **Spark SQL** — risk segmentation and aggregation
* **Python** — analysis and visualization
* **Logistic Regression** — binary credit-risk classification
* **Matplotlib** — visualization
* **Databricks** — development and execution environment
* **GitHub** — project versioning and portfolio presentation

---

## Project Workflow

### 1. Data Loading & Exploration

The Lending Club dataset was loaded into Spark and its structure and loan-status distribution were examined.

The original dataset contained more than **2.26 million records**, providing a realistic large-scale financial dataset for the analysis.

### 2. Target Definition & Data Preparation

Loan performance was transformed into a binary classification target:

* `0` — good loan
* `1` — bad loan

After cleaning and filtering the relevant variables:

* **1,346,671 observations** were retained for modeling
* **1,077,626** observations were used for training
* **268,948** observations were used for testing

The modeling dataset contained financial and credit-risk features such as:

* Loan amount
* Interest rate
* Installment
* Credit grade
* Annual income
* Debt-to-income ratio
* FICO score
* Open accounts
* Revolving balance
* Revolving utilization
* Total accounts

---

## Credit Risk Analysis

### Credit Grade

Observed bad-loan rates increased substantially across credit grades:

| Grade | Bad-loan rate |
| ----- | ------------: |
| A     |         6.04% |
| B     |        13.40% |
| C     |        22.44% |
| D     |        30.38% |
| E     |        38.43% |
| F     |        45.15% |
| G     |        49.67% |

This shows a strong association between credit grade and observed loan performance.

### Interest Rate

Higher interest-rate bands were associated with higher observed bad-loan rates:

| Interest rate | Bad-loan rate |
| ------------- | ------------: |
| Below 8%      |         5.83% |
| 8–12%         |        13.35% |
| 12–16%        |        21.59% |
| 16–20%        |        31.23% |
| 20%+          |        40.64% |

### Debt-to-Income Ratio

Bad-loan rates also increased with higher DTI:

| DTI       | Bad-loan rate |
| --------- | ------------: |
| Below 10% |        14.93% |
| 10–20%    |        17.86% |
| 20–30%    |        23.05% |
| 30–40%    |        29.09% |
| 40%+      |        30.55% |

### FICO Score

Higher FICO scores were associated with lower observed bad-loan rates:

| FICO band | Bad-loan rate |
| --------- | ------------: |
| Below 660 |        29.37% |
| 660–679   |        25.30% |
| 680–719   |        19.77% |
| 720+      |        11.65% |

---

## Machine Learning

A Logistic Regression model was developed to classify loans as good or bad.

### Baseline Model

The baseline Logistic Regression model achieved:

**ROC-AUC: 0.6966**

Classification results at the default decision threshold:

* Precision: **51.86%**
* Recall: **4.74%**
* F1 Score: **8.69%**

The low recall highlighted the challenge of identifying the minority bad-loan class.

### Weighted Logistic Regression

To address class imbalance, class weights were introduced to give greater importance to bad loans.

The weighted model achieved:

**ROC-AUC: 0.6972**

Classification metrics:

| Metric    | Weighted Logistic Regression |
| --------- | ---------------------------: |
| Precision |                       31.02% |
| Recall    |                       63.60% |
| F1 Score  |                       41.70% |

The weighted model produced only a small improvement in ROC-AUC, but substantially improved **recall**, increasing the proportion of bad loans identified by the classifier.

This illustrates an important credit-risk modeling trade-off: improving detection of potentially risky loans can increase false positives and reduce precision.

---

## Model Interpretation

The Logistic Regression coefficients were examined to understand how the selected features contributed to the model's predictions.

Key coefficients from the weighted model included:

| Feature               | Coefficient |
| --------------------- | ----------: |
| Interest rate         |    0.114333 |
| DTI                   |    0.015155 |
| Open accounts         |    0.020412 |
| FICO range low        |   -0.006621 |
| Total accounts        |   -0.009977 |
| Grade index           |   -0.018277 |
| Revolving utilization |   -0.001849 |

The coefficient analysis provides an additional layer of interpretability alongside the aggregate risk analysis.

---

## Key Business Insights

1. **Credit grade is strongly associated with observed credit risk.**
   Bad-loan rates increase from 6.04% for Grade A to 49.67% for Grade G.

2. **Higher interest-rate bands show substantially higher observed bad-loan rates.**
   The rate increases from 5.83% below 8% to 40.64% at 20%+.

3. **Higher DTI is associated with increased observed credit risk.**
   Bad-loan rates increase from 14.93% below 10% DTI to 30.55% at 40%+.

4. **Higher FICO scores are associated with lower observed credit risk.**
   Bad-loan rates decrease from 29.37% below 660 to 11.65% at 720+.

5. **Class weighting improved bad-loan detection.**
   Recall increased to 63.60%, although precision decreased to 31.02%.

6. **Credit risk assessment benefits from combining multiple indicators.**
   Credit quality, debt burden, loan pricing, and credit history provide complementary signals for risk analysis.

---

## Business Implications

The analysis demonstrates how large-scale financial data can be transformed into actionable credit-risk insights.

Potential applications include:

* Risk-based loan screening
* Portfolio segmentation
* Identification of higher-risk borrower groups
* Credit policy analysis
* Monitoring changes in observed default/bad-loan rates
* Supporting risk teams with interpretable analytical indicators

The results should be interpreted as **associations observed in the historical dataset**, rather than causal relationships.

---

## Visualization

The project includes a visualization of **bad-loan rates by credit grade**, highlighting the relationship between credit grade and observed loan risk.

---

## Conclusion

This project demonstrates an end-to-end credit-risk analytics workflow using **PySpark, Spark SQL, and Logistic Regression** on a dataset containing more than **2.2 million loan records**.

The analysis combines:

**Large-scale data processing → data preparation → SQL risk analysis → machine learning → model evaluation → feature interpretation → business insights**

The final weighted Logistic Regression model achieved a **ROC-AUC of 0.6972** and **63.60% recall**, demonstrating the impact of class weighting on identifying bad loans in an imbalanced classification problem.

---

## Project Structure

```text
lending-club-credit-risk-analysis/
│
├── LendingClub_Credit_Risk_Analysis.ipynb
└── README.md
```

## Author

**Jeren Nurnazarova**

Finance & Banking student focused on **Financial Data Analytics, Risk Analytics, and FinTech**.

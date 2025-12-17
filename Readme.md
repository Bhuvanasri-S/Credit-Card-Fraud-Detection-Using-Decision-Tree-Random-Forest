# Credit Card Fraud Detection using Decision Tree & Random Forest

## Project Overview
This project focuses on detecting fraudulent credit card transactions using machine learning models. The dataset is highly imbalanced, with the majority of transactions being legitimate. The goal is to accurately detect fraud while minimizing false positives.

- **Problem Type:** Classification  
- **Algorithms Used:** Decision Tree, Random Forest  
- **Evaluation Metrics:** Precision, Recall, F1-Score, Confusion Matrix  

---

## Dataset
- **Source:** [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)  
- **Total Transactions:** 284,807  
- **Fraudulent Transactions:** 492 (~0.172%)  
- **Features:** 30 numerical features (V1 – V28, Time, Amount)  
- **Target:** `Class` (0 = Non-Fraud, 1 = Fraud)

> **Note:** The dataset is highly imbalanced, requiring careful model handling.

---

## Data Preprocessing
1. **Train-Test Split:**  
   - `X_train.shape = (279110, 30)`  
   - `X_test.shape = (5697, 30)`  

2. **Scaling:**  
   - Features `V1` to `V28` are already scaled  
   - No additional scaling applied  

3. **Class Imbalance Handling:**  
   - Used `class_weight='balanced'` in models to give more importance to fraud class  

---

## Models and Results

### 1️⃣ Decision Tree

| Model Type | Precision (Fraud) | Recall (Fraud) | F1-Score | Accuracy |
|---|---|---|---|---|
| Basic DT | 0.75 | 0.74 | 0.75 | ~1.00 |
| Balanced DT | 0.05 | 0.88 | 0.11 | 0.97 |
| Tuned DT | 0.06 | 0.86 | 0.11 | 0.98 |

**Observation:**  
- High recall but very low precision due to extreme imbalance  
- Tuning improved recall slightly  

---

### 2️⃣ Random Forest

| Model Type | Precision (Fraud) | Recall (Fraud) | F1-Score | Accuracy |
|---|---|---|---|---|
| Base RF | 0.96 | 0.74 | 0.84 | 1.00 |
| Tuned RF | 0.63 | 0.89 | 0.74 | 1.00 |

**Observation:**  
- Tuned Random Forest achieved the **best trade-off** between precision and recall  
- Significantly reduced false positives while maintaining high fraud detection

---

## Feature Importance

The Random Forest model identified the most important features for detecting fraud:

**Top Features:** `V14, V4, V10, V12, V17, V3`  

```python
import matplotlib.pyplot as plt
import pandas as pd

# Assuming feat_imp DataFrame contains 'Feature' and 'Importance' columns
plt.figure(figsize=(12,6))
plt.bar(feat_imp['Feature'], feat_imp['Importance'], color='skyblue')
plt.xticks(rotation=90)
plt.title("Feature Importance - Random Forest (Credit Card Fraud)")
plt.show()

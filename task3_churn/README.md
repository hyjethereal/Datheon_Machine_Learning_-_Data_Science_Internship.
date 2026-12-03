
# Task 4: Customer Churn Prediction with Random Forest and XGBoost

## Objective
Predict which telecom customers will churn (cancel their subscription). The data is preprocessed with `OneHotEncoder`, the class imbalance is handled with SMOTE and with class weighting, Random Forest and XGBoost classifiers are trained, and the models are evaluated with ROC-AUC against the target of above 0.80.

## Dataset
Telco Customer Churn: 7,043 customers, 21 columns.
Source: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

- **Target:** `Churn` (1,869 churned = 26.5%, 5,174 stayed = 73.5%), so the classes are imbalanced
- **Features:** 15 categorical columns (such as contract type, internet service, payment method) and 4 numeric columns (`tenure`, `MonthlyCharges`, `TotalCharges`, `SeniorCitizen`)
- **Data issue:** `TotalCharges` is stored as text because 11 rows contain blank strings. All 11 belong to customers with `tenure = 0` (new customers who have not been billed yet)

## Method
1. **Cleaning:** converted `TotalCharges` to numeric with `pd.to_numeric(errors="coerce")`, filled the 11 nulls with 0 (tenure 0 means nothing billed yet), dropped `customerID`, and encoded `Churn` as 1/0
2. **Exploration:** class balance and churn rate by contract type
3. **Split** 80/20 with `random_state=42` and `stratify=y`: 5,634 training and 1,409 test customers, with a churn rate of 0.265 in both sets
4. **Preprocessing:** `OneHotEncoder` for the 15 categorical columns and `StandardScaler` for the 4 numeric columns (SMOTE measures distances between customers, so features should be on similar scales), giving **45 features**
5. **Class balancing**, with two methods compared for each model:
   - **SMOTE:** creates synthetic churners in the training data. It sits inside an `imblearn` Pipeline, so it only touches training data and never the test data or the validation folds
   - **Class weighting:** `class_weight="balanced"` for Random Forest and `scale_pos_weight` (stayed-to-churned ratio of 2.77) for XGBoost
6. **Models:** `RandomForestClassifier` (300 trees, `max_depth=10`, `min_samples_leaf=5`) and `XGBClassifier` (300 trees, `learning_rate=0.05`, `max_depth=4`, `subsample=0.8`, `colsample_bytree=0.8`), giving four model variants
7. **5-fold stratified cross-validation** on the training set, scored by ROC-AUC
8. **Test evaluation:** accuracy, precision, recall, F1 and ROC-AUC (decision threshold 0.5), ROC curves, confusion matrices, and the top 10 feature importances

## Results

### Class balance (training set)
| | Customers |
|---|---|
| Stayed | 4,139 |
| Churned | 1,495 |
| Ratio | 2.77 : 1 |

### 5-fold cross-validation (ROC-AUC, training set)
| Model | Mean AUC | Std | Min | Max |
|---|---|---|---|---|
| Random Forest + SMOTE | 0.843 | 0.009 | 0.833 | 0.854 |
| XGBoost + SMOTE | 0.843 | 0.009 | 0.831 | 0.855 |
| Random Forest + class weight | 0.846 | 0.009 | 0.833 | 0.858 |
| XGBoost + scale_pos_weight | 0.844 | 0.010 | 0.829 | 0.858 |

### Test set performance (1,409 customers, 374 of them churners)
Precision, recall and F1 are for the churn class.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | AUC > 0.80 |
|---|---|---|---|---|---|---|
| Random Forest + SMOTE | 0.769 | 0.552 | 0.695 | 0.615 | **0.838** | Yes |
| XGBoost + SMOTE | 0.780 | 0.580 | 0.623 | 0.601 | **0.837** | Yes |
| Random Forest + class weight | 0.759 | 0.530 | 0.791 | 0.635 | **0.843** | Yes |
| XGBoost + scale_pos_weight | 0.759 | 0.532 | 0.775 | 0.631 | **0.842** | Yes |

**In words:** all four models reached the required ROC-AUC of above 0.80, scoring between 0.837 and 0.843 on the test set. The ROC curves for the four models almost overlap.

### Confusion matrices (test set)
| Model | Stayers correct | Stayers wrongly flagged | Churners missed | Churners caught |
|---|---|---|---|---|
| Random Forest + SMOTE | 824 | 211 | 114 | 260 |
| XGBoost + SMOTE | 866 | 169 | 141 | 233 |
| Random Forest + class weight | 773 | 262 | 78 | 296 |
| XGBoost + scale_pos_weight | 780 | 255 | 84 | 290 |

The test set holds 1,035 customers who stayed and 374 who churned.

### Churn by contract type and tenure
| Contract | Churn rate |
|---|---|
| Two year | 2.8% |
| One year | 11.3% |
| Month-to-month | 42.7% |

Average tenure was **37.6 months** for customers who stayed and **18.0 months** for those who churned.

### Top 10 most influential features
| Rank | Random Forest + SMOTE | Importance | XGBoost + SMOTE | Importance |
|---|---|---|---|---|
| 1 | Contract: month-to-month | 0.147 | Contract: month-to-month | 0.254 |
| 2 | tenure | 0.091 | OnlineSecurity: No | 0.130 |
| 3 | OnlineSecurity: No | 0.084 | InternetService: fiber optic | 0.065 |
| 4 | PaymentMethod: electronic check | 0.068 | TechSupport: No | 0.051 |
| 5 | Contract: two year | 0.061 | PaymentMethod: electronic check | 0.041 |
| 6 | TechSupport: No | 0.060 | Contract: two year | 0.030 |
| 7 | TotalCharges | 0.059 | Contract: one year | 0.026 |
| 8 | InternetService: fiber optic | 0.045 | Dependents: No | 0.022 |
| 9 | MonthlyCharges | 0.040 | PaperlessBilling: No | 0.021 |
| 10 | Contract: one year | 0.026 | PaperlessBilling: Yes | 0.021 |

## Conclusions

1. **The ROC-AUC target was met by every model.** Test AUC ranged from 0.837 to 0.843, and cross-validated AUC from 0.843 to 0.846, with no single fold below 0.829.
2. **The four models cannot be ranked on ROC-AUC.** The gap between the best (0.843) and worst (0.837) test AUC is 0.006, which is smaller than the cross-validation spread of about 0.009. Random Forest and XGBoost perform equally well on this dataset.
3. **Class weighting and SMOTE trade precision for recall differently.** Class weighting caught more churners (290 to 296 of 374, recall 0.775 to 0.791) than SMOTE (233 to 260, recall 0.623 to 0.695), but it also wrongly flagged more loyal customers (255 to 262 vs 169 to 211). Which is better depends on the business cost: a retention offer sent to a customer who was not leaving is cheap, while a lost customer is expensive.
4. **Accuracy is a weak measure on this data.** A model that always predicts "stays" would score 73.5% accuracy. The models reached 75.9% to 78.0%, only a few points higher, so recall, precision and ROC-AUC are more informative.
5. **Contract type is the strongest signal.** Month-to-month customers churn at 42.7%, against 11.3% for one-year and 2.8% for two-year contracts, and month-to-month is the top feature in both models.
6. **New customers and customers with fewer services churn more.** Churners averaged 18.0 months of tenure against 37.6 for stayers, and both models rank missing online security, missing tech support, fiber optic internet and electronic check payment among their top features.
7. **The two models weigh features differently.** XGBoost concentrates more on the top feature (0.254 for month-to-month vs 0.147 for Random Forest), while the Random Forest spreads importance more widely, and `tenure` is in the Random Forest's top 10 but not in XGBoost's.
8. **No data leakage.** The split was done first, and the preprocessing and SMOTE were fitted inside the pipeline on training data only, so SMOTE never saw the test customers or the validation folds.

## Limitations
- Predictions use the default 0.5 probability threshold. A lower threshold would catch more churners but flag more loyal customers, and the best value depends on business costs.
- The models were not extensively tuned. Hyperparameters were set once and the same settings were used for the SMOTE and class weighting variants.
- Results come from a single 80/20 split with `random_state=42`, so another split would give slightly different numbers.
- Feature importance shows which features the models use, not what causes churn. A one-hot encoded category is also split across several columns (for example `PaperlessBilling_Yes` and `PaperlessBilling_No` both appear), which divides its importance.
- SMOTE creates synthetic customers, which may not match real customer behavior exactly.

## Future work
- Choose the decision threshold using the cost of losing a customer versus the cost of a retention offer
- Tune hyperparameters with `GridSearchCV` or `RandomizedSearchCV`
- Add a Logistic Regression baseline to check how much the ensemble models improve on a simple model
- Use SHAP values for a clearer explanation of individual predictions

## How to run
Open `task3.ipynb` in Google Colab or Jupyter and run all cells. The dataset loads from the URL above, so no extra files are needed. Colab normally has `xgboost` and `imbalanced-learn` installed. If either is missing, run `!pip install -q imbalanced-learn xgboost` first.

**Libraries:** pandas, numpy, scikit-learn, imbalanced-learn, xgboost, seaborn, matplotlib

## Files
- `churn.ipynb`: the full notebook with outputs and plots
- `README.md`: this file

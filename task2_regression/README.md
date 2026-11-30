# Task 2: California House Price Prediction (OLS vs Ridge vs Lasso)

## Objective
Predict the median house value of California districts and compare three linear regression models: Ordinary Least Squares (OLS), Ridge (L2) and Lasso (L1), using RMSE, MAE and R².

## Dataset
California Housing (1990 census data): 20,640 districts, 10 columns.
Source: https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv

- **Target:** `median_house_value` (mean $206,856, median $179,700, range $14,999 to $500,001)
- **Missing values:** 207 in `total_bedrooms` (1%)
- **Categorical feature:** `ocean_proximity` with 5 categories (`<1H OCEAN` 9,136, `INLAND` 6,551, `NEAR OCEAN` 2,658, `NEAR BAY` 2,290, `ISLAND` 5)
- **Capped target:** 965 rows have a value of exactly $500,001 (the dataset's upper limit)

## Method
1. **Feature engineering:** added `rooms_per_household`, `bedrooms_per_room`, `population_per_household`, and the interaction `income_x_rooms` (median income × rooms per household)
2. **Correlation heatmap** of all numeric features
3. **Train/test split** 80/20 (16,512 train, 4,128 test), done before any preprocessing to avoid data leakage
4. **Preprocessing** (fitted on training data only):
   - median imputation for missing values
   - `StandardScaler` on numeric features
   - one-hot encoding for `ocean_proximity`
   - result: 17 features
5. **Multicollinearity check** with Variance Inflation Factor (VIF)
6. **Models:** OLS, Ridge and Lasso. Ridge and Lasso were tuned with `GridSearchCV` (5-fold, scored by RMSE) over 13 and 11 alpha values respectively
7. **Evaluation** on the test set with RMSE, MAE and R², plus predicted vs actual and residual plots

## Results

### Best hyperparameters
| Model | Best alpha | Cross-validation RMSE |
|---|---|---|
| Ridge | 1.0 | $67,759 |
| Lasso | 3.16 | $67,760 |

### Test set performance (4,128 districts)
| Model | RMSE ($) | MAE ($) | R² |
|---|---|---|---|
| OLS | 68,917 | 49,710 | 0.638 |
| Ridge | 68,926 | 49,716 | 0.637 |
| Lasso | 68,922 | 49,712 | 0.638 |

**In words:** all three models performed almost identically. The RMSE differs by only about $9 across them. A typical prediction is off by about $69,000, which is roughly one third of the average house value, and the models explain about 64% of the variation in prices.

### Correlation with house value
| Feature | Correlation |
|---|---|
| `median_income` | +0.688 |
| `income_x_rooms` | +0.555 |
| `bedrooms_per_room` | -0.256 |
| `latitude` | -0.144 |

### Multicollinearity (VIF above 10 is a warning sign)
| Feature | VIF |
|---|---|
| `total_bedrooms` | 49.9 |
| `households` | 47.0 |
| `total_rooms` | 18.8 |
| `income_x_rooms` | 17.8 |
| `median_income` | 13.7 |

### Residuals
For all three models the residuals (actual minus predicted) have a mean of about $900 and a standard deviation of about $68,900, with a long right tail.

## Conclusions

1. **The three models perform the same.** RMSE of about $68,900, MAE of about $49,700 and R² of about 0.64 for OLS, Ridge and Lasso. Regularization did not improve accuracy on this dataset.
2. **Why regularization added little.** With 16,512 training rows and only 17 features, OLS has little room to overfit. Cross-validation also chose small penalties (Ridge alpha 1.0, Lasso alpha 3.16), so Ridge and Lasso behave almost like OLS.
3. **No sign of overfitting.** Cross-validation RMSE ($67,759 for Ridge) is close to the test RMSE ($68,926), a gap of about 1.7%, so the test score is consistent with the training-time estimate.
4. **Multicollinearity is present but did not hurt predictions.** Several features overlap strongly (`total_bedrooms` VIF 49.9, `households` VIF 47.0). This mainly makes individual coefficients unstable, not the predictions. The interaction feature `income_x_rooms` added to the problem, raising the VIF of `median_income` to 13.7.
5. **Median income is the strongest driver.** It has the highest correlation with price (0.688) and a coefficient of about +92,000 in all three models.
6. **Lasso removed one feature.** It set 1 of 17 coefficients to exactly zero (the `<1H OCEAN` dummy). The five location columns always add up to 1, so one of them is redundant.
7. **The `ISLAND` coefficient is unreliable.** It is based on only 5 rows and varies a lot between models (OLS 111,503, Ridge 92,904, Lasso 117,397), so it should not be interpreted.
8. **Models are unbiased overall but under-predict expensive districts.** The residual mean is near zero (about $900), but the residuals have a long right tail, and predictions fall below actual values above roughly $300,000.
9. **The price cap affects results.** 965 districts (179 of the 4,128 test rows) have a value capped at $500,001. The models cannot predict that a price was cut off, which adds error at the high end.

## Limitations
- Linear models cannot capture non-linear patterns, such as location effects that are not a straight line in latitude and longitude. An R² of 0.64 means about 36% of the variation is unexplained.
- Results come from a single 80/20 split with `random_state=42`, so a different split would give slightly different numbers.
- The data is from the 1990 census, so the values are not current prices.
- The target is capped at $500,001, which distorts the highest values.

## Future work
- Try non-linear models such as Random Forest or Gradient Boosting, which usually handle this dataset better
- Apply a log transform to the target, or remove capped rows, to reduce the high-end error
- Use polynomial or location-based features (for example, distance to the coast or major cities)
- Compare models with cross-validation on the full pipeline instead of a single test split

## How to run
Open `task2.ipynb` in Google Colab or Jupyter and run all cells. The dataset loads from the URL above, so no extra files are needed.

**Libraries:** pandas, numpy, scikit-learn, seaborn, matplotlib

## Files
- `regression.ipynb`: the full notebook with outputs and plots
- `README.md`: this file

# Task 1: Iris Classification

Predicts the species of an iris flower (setosa, versicolor, virginica) from its 4 measurements, using Logistic Regression and a Decision Tree.

## What I did
- Loaded the Iris dataset (150 rows) with Pandas
- Made a pairplot to explore the data
- Split the data 80/20 (120 train, 30 test)
- Scaled the features with `StandardScaler`
- Trained Logistic Regression and Decision Tree models
- Measured accuracy, precision, recall and F1
- Plotted confusion matrices and decision boundaries

## Results

### Data and split
| | Rows | Setosa | Versicolor | Virginica |
|---|---|---|---|---|
| Full dataset | 150 | 50 | 50 | 50 |
| Training set (80%) | 120 | 40 | 40 | 40 |
| Test set (20%) | 30 | 10 | 10 | 10 |

The dataset has 4 features (sepal length, sepal width, petal length, petal width) and no missing values. `stratify=y` keeps the three species balanced in both sets. After `StandardScaler`, the training features have a mean of 0 and a standard deviation of 1.

### Overall performance (30 test flowers)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.933 | 0.933 | 0.933 | 0.933 |
| Decision Tree | 0.933 | 0.933 | 0.933 | 0.933 |

Precision, recall and F1 are weighted averages across the three species.

**In words:** Both models classified 28 out of 30 test flowers correctly, which is 93.3% accuracy. Setosa was identified perfectly (10 out of 10). Versicolor and virginica got 9 out of 10 each. The only two mistakes were one versicolor predicted as virginica and one virginica predicted as versicolor.

### Per-class scores (identical for both models)
| Species | Precision | Recall | F1 | Correct out of 10 |
|---|---|---|---|---|
| setosa | 1.00 | 1.00 | 1.00 | 10 |
| versicolor | 0.90 | 0.90 | 0.90 | 9 |
| virginica | 0.90 | 0.90 | 0.90 | 9 |

### Confusion matrix (rows = actual, columns = predicted; same for both models)
| | Predicted setosa | Predicted versicolor | Predicted virginica |
|---|---|---|---|
| **Actual setosa** | 10 | 0 | 0 |
| **Actual versicolor** | 0 | 9 | 1 |
| **Actual virginica** | 0 | 1 | 9 |

The diagonal (10 + 9 + 9 = 28) holds the correct predictions, and the two off-diagonal 1s are the only mistakes. Every row adds up to 10, the number of test flowers per species.

### How the numbers are calculated
| Metric | Calculation from the confusion matrix | Value |
|---|---|---|
| Accuracy | (10 + 9 + 9) ÷ 30 | 0.933 |
| Versicolor precision | 9 correct ÷ 10 predicted as versicolor | 0.90 |
| Versicolor recall | 9 found ÷ 10 actual versicolor | 0.90 |
| Virginica precision | 9 correct ÷ 10 predicted as virginica | 0.90 |
| Virginica recall | 9 found ÷ 10 actual virginica | 0.90 |
| Weighted average F1 | (1.00 + 0.90 + 0.90) ÷ 3 | 0.933 |

### Decision boundaries (petal length and petal width only)
A boundary can only be drawn in two dimensions, so both models were retrained on the two petal features.

| Model | Boundary shape | Test accuracy (2 features) |
|---|---|---|
| Logistic Regression | straight lines | 0.933 |
| Decision Tree | rectangular blocks | 0.933 |

Using only the two petal features gives the same accuracy as using all four features.

### What the scores mean
- **28 of 30 correct** is far above the 33% that random guessing would give among 3 balanced classes.
- With only 30 test flowers, **one prediction is worth 3.3 percentage points**, so a single extra mistake would drop accuracy from 93.3% to 90.0%.
- Precision, recall and F1 all equal 0.933 because the classes are balanced and both models made one error in each direction.

## Conclusion
Both models performed equally well, each classifying 28 of 30 test flowers correctly (93.3% accuracy). Setosa is easy to separate because its petals are much smaller than the other two species. Versicolor and virginica have overlapping sizes, which is why all the errors happened between them.

- **Scaling:** the features were on different scales (petal length std 1.77 vs sepal width std 0.44), so `StandardScaler` was applied. It helps Logistic Regression, but a Decision Tree does not need it.
- **Decision boundaries:** Logistic Regression separates the classes with straight lines, while the Decision Tree uses rectangular blocks. Petal length and petal width separate the species best.
- **Limitations:** the test set has only 30 flowers, so one wrong prediction changes accuracy by 3.3%, and the two models cannot be reliably ranked. The results also come from a single train/test split, and Iris is a small, easy dataset, so these scores may not hold on harder data.
- **Future work:** use cross-validation for a more reliable comparison, tune the models (for example, limit the tree depth), and try other datasets such as Wine.

## How to run
Open `task1.ipynb` in Google Colab or Jupyter and run all cells.

**Libraries:** pandas, numpy, scikit-learn, seaborn, matplotlib

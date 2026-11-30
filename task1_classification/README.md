# Task 1: Iris Classification

## Objective
Predict the species of an iris flower (setosa, versicolor, virginica) from four measurements, using Logistic Regression and a Decision Tree, and benchmark both with accuracy, precision, recall and F1.

## Dataset
Iris dataset: 150 flowers, 4 numeric features, 3 balanced classes (50 each), no missing values.
Source: https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv

**Features:** sepal length, sepal width, petal length, petal width (all in cm)

| Species | Petal length (cm) | Petal width (cm) | Mean petal length | Mean petal width |
|---|---|---|---|---|
| setosa | 1.0 to 1.9 | 0.1 to 0.6 | 1.46 | 0.25 |
| versicolor | 3.0 to 5.1 | 1.0 to 1.8 | 4.26 | 1.33 |
| virginica | 4.5 to 6.9 | 1.4 to 2.5 | 5.55 | 2.03 |

Setosa is clearly separate, while versicolor and virginica overlap (petal length 4.5 to 5.1 cm).

## Method
1. Loaded the data with Pandas and explored it with a Seaborn pairplot
2. Encoded the species labels with `LabelEncoder`
3. Split the data 80/20 with `random_state=42` and `stratify=y`: 120 training and 30 test flowers (10 of each species in the test set)
4. Scaled the features with `StandardScaler`, fitted on the training set only to avoid data leakage
5. Trained `LogisticRegression` and `DecisionTreeClassifier`
6. Evaluated accuracy, precision, recall and F1, and plotted confusion matrix heatmaps
7. Plotted 2D decision boundaries for both models using petal length and petal width
8. Recomputed the metrics by hand from the confusion matrix to cross-check sklearn's report
9. Ran 5-fold cross-validation and checked training vs test accuracy and feature importances

## Results

### Test set performance (30 flowers)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.933 | 0.933 | 0.933 | 0.933 |
| Decision Tree | 0.933 | 0.933 | 0.933 | 0.933 |

Precision, recall and F1 are weighted averages across the three classes. Both models classified 28 of 30 flowers correctly.

### Per-class scores (identical for both models)
| Species | Precision | Recall | F1 | Correct out of 10 |
|---|---|---|---|---|
| setosa | 1.00 | 1.00 | 1.00 | 10 |
| versicolor | 0.90 | 0.90 | 0.90 | 9 |
| virginica | 0.90 | 0.90 | 0.90 | 9 |

### Confusion matrix (rows = actual, columns = predicted; same for both models)
| | setosa | versicolor | virginica |
|---|---|---|---|
| **setosa** | 10 | 0 | 0 |
| **versicolor** | 0 | 9 | 1 |
| **virginica** | 0 | 1 | 9 |

The only two errors are one versicolor predicted as virginica and one virginica predicted as versicolor.

### Training vs test accuracy
| Model | Train accuracy | Test accuracy |
|---|---|---|
| Logistic Regression | 0.958 | 0.933 |
| Decision Tree | 1.000 | 0.933 |

The Decision Tree has depth 5 and 8 leaves.

### 5-fold cross-validation
| Model | Fold scores | Mean accuracy |
|---|---|---|
| Logistic Regression | 1.000, 0.967, 0.900, 1.000, 0.900 | 0.953 |
| Decision Tree | 1.000, 0.967, 0.933, 0.967, 0.900 | 0.953 |

### Decision Tree feature importance
| Feature | Importance |
|---|---|
| petal_length | 0.559 |
| petal_width | 0.406 |
| sepal_width | 0.029 |
| sepal_length | 0.006 |

## Conclusions

1. **Both models performed equally well.** Each classified 28 of 30 test flowers correctly (93.3% accuracy). With the same confusion matrix, neither model is better on this test set.
2. **Setosa is easy, versicolor and virginica are not.** Setosa scored 1.00 on every metric because its petals are much smaller (petal length 1.0 to 1.9 cm vs 3.0 cm or more for the other species). All errors happened between versicolor and virginica, which overlap in petal size.
3. **Petal features carry almost all the signal.** The Decision Tree gives petal_length and petal_width about 96.5% of its importance, and the 2D models trained on only these two features also reached 0.933 test accuracy, the same as with all four features. The sepal features add nothing here.
4. **The Decision Tree memorized the training data.** It scored 1.000 on training data but 0.933 on test data. Logistic Regression went from 0.958 to 0.933, so it generalized more steadily.
5. **The score is a reasonable estimate, not an exact value.** 5-fold cross-validation gave a mean of 0.953 for both models, with folds ranging from 0.90 to 1.00. The 93.3% test score falls within that range.
6. **Far above chance.** Guessing among 3 balanced classes would score about 33%, so the models learned real patterns.
7. **Scaling helps Logistic Regression only.** The features have different spreads (petal length std 1.77, sepal width std 0.44). `StandardScaler` was applied as required, but a Decision Tree gives the same splits with or without scaling.
8. **The two models draw different boundaries.** Logistic Regression separates the classes with straight lines, while the Decision Tree uses rectangular blocks.
9. **Verification.** Recomputing precision, recall, F1 and accuracy by hand from the confusion matrix matched sklearn's classification report for both models.

## Limitations
- The test set has only 30 flowers, so one wrong prediction changes accuracy by 3.3 percentage points, and the two models cannot be reliably ranked.
- The headline result comes from a single 80/20 split with `random_state=42`, so another split could give a different score.
- Iris is a small, easy dataset, so these scores may not hold on harder problems.
- The decision boundary plots use only two features, so they show a simplified version of the models.

## Future work
- Tune the models, for example by limiting the Decision Tree depth to reduce overfitting
- Compare more models, such as k-nearest neighbors or a Random Forest
- Repeat the experiment on the Wine dataset
- Use cross-validation as the main comparison instead of a single split

## How to run
Open `task1.ipynb` in Google Colab or Jupyter and run all cells (Runtime → Run all). The dataset loads from the URL above, so no extra files are needed.

**Libraries:** pandas, numpy, scikit-learn, seaborn, matplotlib

## Files
- `classification.ipynb`: the full notebook with outputs and plots
- `README.md`: this file

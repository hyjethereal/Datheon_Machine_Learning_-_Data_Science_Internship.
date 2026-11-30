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

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.933 | 0.933 | 0.933 | 0.933 |
| Decision Tree | 0.933 | 0.933 | 0.933 | 0.933 |

**In words:** Both models classified 28 out of 30 test flowers correctly, which is 93.3% accuracy. Setosa was identified perfectly (10 out of 10). Versicolor and virginica got 9 out of 10 each. The only two mistakes were one versicolor predicted as virginica and one virginica predicted as versicolor.

## Conclusion
Both models performed equally well, each classifying 28 of 30 test flowers correctly (93.3% accuracy). Setosa is easy to separate because its petals are much smaller than the other two species. Versicolor and virginica have overlapping sizes, which is why all the errors happened between them.

- **Scaling:** the features were on different scales (petal length std 1.77 vs sepal width std 0.44), so `StandardScaler` was applied. It helps Logistic Regression, but a Decision Tree does not need it.
- **Decision boundaries:** Logistic Regression separates the classes with straight lines, while the Decision Tree uses rectangular blocks. Petal length and petal width separate the species best.
- **Limitations:** the test set has only 30 flowers, so one wrong prediction changes accuracy by 3.3%, and the two models cannot be reliably ranked. The results also come from a single train/test split, and Iris is a small, easy dataset, so these scores may not hold on harder data.
- **Future work:** use cross-validation for a more reliable comparison, tune the models (for example, limit the tree depth), and try other datasets such as Wine.

## How to run
Open `task1.ipynb` in Google Colab or Jupyter and run all cells.

**Libraries:** pandas, numpy, scikit-learn, seaborn, matplotlib
